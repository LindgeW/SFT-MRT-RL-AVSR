# from __future__ import annotations

# from typing import Any

# import torch
# import torch.nn.functional as F
# from torch import Tensor
# from torch.nn.utils.rnn import pad_sequence


# def tile(x: Tensor | tuple[Tensor, ...], count: int, dim: int = 0) -> Tensor | tuple[Tensor, ...]:
#     """
#     Repeat a tensor along one dimension for beam expansion.

#     This is equivalent to duplicating each item ``count`` times along ``dim``.
#     """
#     if isinstance(x, tuple):
#         return tuple(tile(item, count, dim) for item in x)
#     return x.repeat_interleave(count, dim=dim).contiguous()


# def _length_penalty(length: int, alpha: float) -> float:
#     if alpha < 0:
#         return 1.0
#     return ((5.0 + float(length)) / 6.0) ** alpha


# def _trim_to_eos(sequence: Tensor, eos_index: int) -> Tensor:
#     eos_positions = torch.nonzero(sequence == eos_index, as_tuple=False)
#     if eos_positions.numel() == 0:
#         return sequence
#     first_eos = int(eos_positions[0].item())
#     return sequence[: first_eos + 1]


# def _build_group_slices(beam_size: int, num_groups: int) -> list[slice]:
#     base_group_size = beam_size // num_groups
#     remainder = beam_size % num_groups

#     slices: list[slice] = []
#     start = 0
#     for group_idx in range(num_groups):
#         current_size = base_group_size + (1 if group_idx < remainder else 0)
#         end = start + current_size
#         slices.append(slice(start, end))
#         start = end

#     return slices


# def _extract_step_logits(logits: Tensor, batch_beam_size: int) -> Tensor:
#     """
#     Return logits for the newest decoding step.

#     The expected decoder output is ``[batch_beam, time, vocab]``. For minimum
#     compatibility, ``[batch_beam, vocab]`` is also accepted.
#     """
#     if logits.dim() == 2:
#         return logits
#     if logits.dim() < 2:
#         raise ValueError(f"Decoder logits must have at least 2 dimensions, got {tuple(logits.shape)}.")

#     if logits.size(0) != batch_beam_size:
#         logits = logits.reshape(batch_beam_size, -1, logits.size(-1))
#     elif logits.dim() != 3:
#         logits = logits.reshape(batch_beam_size, -1, logits.size(-1))

#     return logits[:, -1, :]


# def beam_decode(
#     decoder: Any,
#     encoder_output: Tensor,
#     src_lens: Tensor,
#     bos_index: int,
#     eos_index: int,
#     beam_size: int = 5,
#     max_output_length: int = 100,
#     alpha: float = 0.6,
#     n_best: int = 1,
# ):
#     """
#     Beam search for a Transformer decoder.

#     Compatibility notes:
#     - Keeps the current decoder call pattern:
#       ``decoder(decoder_input, encoder_output, tgt_lens=..., src_lens=...)``
#     - Keeps the legacy return style:
#       ``n_best == 1`` -> padded Tensor ``[batch, dec_len]``
#       ``n_best > 1`` -> ``(predictions, scores)``

#     Search notes:
#     - Finished hypotheses are never expanded again.
#     - Length penalty is used only for ranking, while cumulative raw log-prob is
#       preserved internally.
#     """
#     assert beam_size > 0, "Beam size must be > 0."
#     assert max_output_length > 0, "max_output_length must be > 0."
#     assert n_best > 0, "n_best must be > 0."
#     assert n_best <= beam_size, f"Can only return up to {beam_size} best hypotheses."

#     device = encoder_output.device
#     batch_size = int(src_lens.size(0))

#     encoder_output = tile(encoder_output.contiguous(), beam_size, dim=0)
#     src_lens = tile(src_lens.contiguous(), beam_size, dim=0)

#     alive_seq = torch.full(
#         (batch_size * beam_size, 1),
#         bos_index,
#         dtype=torch.long,
#         device=device,
#     )

#     alive_log_probs = torch.full(
#         (batch_size, beam_size),
#         float("-inf"),
#         dtype=encoder_output.dtype,
#         device=device,
#     )
#     alive_log_probs[:, 0] = 0.0

#     active_batch_ids = torch.arange(batch_size, dtype=torch.long, device=device)
#     finished: list[list[tuple[float, Tensor]]] = [[] for _ in range(batch_size)]

#     for step in range(max_output_length):
#         active_batch_size = int(active_batch_ids.size(0))
#         if active_batch_size == 0:
#             break

#         decoder_input = alive_seq
#         tgt_lens = torch.full(
#             (decoder_input.size(0),),
#             decoder_input.size(1),
#             dtype=torch.long,
#             device=device,
#         )

#         step_logits = _extract_step_logits(
#             decoder(decoder_input, encoder_output, tgt_lens=tgt_lens, src_lens=src_lens),
#             decoder_input.size(0),
#         )

#         log_probs = F.log_softmax(step_logits, dim=-1)
#         vocab_size = int(log_probs.size(-1))

#         raw_candidate_log_probs = log_probs.view(active_batch_size, beam_size, vocab_size)
#         raw_candidate_log_probs = raw_candidate_log_probs + alive_log_probs.unsqueeze(-1)

#         next_length = decoder_input.size(1)
#         penalty = _length_penalty(next_length, alpha)
#         ranked_candidate_scores = raw_candidate_log_probs / penalty

#         flat_ranked_scores = ranked_candidate_scores.reshape(active_batch_size, beam_size * vocab_size)
#         flat_raw_log_probs = raw_candidate_log_probs.reshape(active_batch_size, beam_size * vocab_size)
#         beam_offsets = torch.arange(0, active_batch_size * beam_size, step=beam_size, device=device)

#         sample_done = torch.zeros(active_batch_size, dtype=torch.bool, device=device)
#         next_alive_seq: list[Tensor] = []
#         next_alive_log_probs: list[Tensor] = []
#         next_encoder_indices: list[Tensor] = []
#         next_batch_ids: list[int] = []

#         if step + 1 == max_output_length:
#             final_scores, final_flat_ids = flat_ranked_scores.topk(beam_size, dim=-1)
#             final_parent = torch.div(final_flat_ids, vocab_size, rounding_mode="floor")
#             final_tokens = final_flat_ids.fmod(vocab_size)
#             final_parent_indices = final_parent + beam_offsets.unsqueeze(1)

#             final_prefixes = alive_seq.index_select(0, final_parent_indices.reshape(-1))
#             final_prefixes = final_prefixes.view(active_batch_size, beam_size, -1)
#             final_sequences = torch.cat([final_prefixes, final_tokens.unsqueeze(-1)], dim=-1)

#             for i in range(active_batch_size):
#                 batch_id = int(active_batch_ids[i].item())
#                 for j in range(beam_size):
#                     score = float(final_scores[i, j].item())
#                     prediction = _trim_to_eos(final_sequences[i, j, 1:], eos_index).detach().clone()
#                     finished[batch_id].append((score, prediction))
#                 sample_done[i] = True
#         else:
#             eos_scores = ranked_candidate_scores[:, :, eos_index]
#             top_finished_scores, top_finished_parents = eos_scores.topk(beam_size, dim=-1)
#             top_finished_raw_log_probs = raw_candidate_log_probs[:, :, eos_index].gather(1, top_finished_parents)
#             top_finished_parent_indices = top_finished_parents + beam_offsets.unsqueeze(1)

#             top_finished_prefixes = alive_seq.index_select(0, top_finished_parent_indices.reshape(-1))
#             top_finished_prefixes = top_finished_prefixes.view(active_batch_size, beam_size, -1)
#             eos_column = torch.full(
#                 (active_batch_size, beam_size, 1),
#                 eos_index,
#                 dtype=torch.long,
#                 device=device,
#             )
#             top_finished_sequences = torch.cat([top_finished_prefixes, eos_column], dim=-1)

#             non_eos_scores = ranked_candidate_scores.clone()
#             non_eos_scores[:, :, eos_index] = float("-inf")
#             flat_non_eos_scores = non_eos_scores.reshape(active_batch_size, beam_size * vocab_size)

#             top_alive_scores, top_alive_flat_ids = flat_non_eos_scores.topk(beam_size, dim=-1)
#             top_alive_raw_log_probs = flat_raw_log_probs.gather(1, top_alive_flat_ids)
#             top_alive_parents = torch.div(top_alive_flat_ids, vocab_size, rounding_mode="floor")
#             top_alive_tokens = top_alive_flat_ids.fmod(vocab_size)
#             top_alive_parent_indices = top_alive_parents + beam_offsets.unsqueeze(1)

#             top_alive_prefixes = alive_seq.index_select(0, top_alive_parent_indices.reshape(-1))
#             top_alive_prefixes = top_alive_prefixes.view(active_batch_size, beam_size, -1)
#             top_alive_sequences = torch.cat([top_alive_prefixes, top_alive_tokens.unsqueeze(-1)], dim=-1)

#             for i in range(active_batch_size):
#                 batch_id = int(active_batch_ids[i].item())

#                 for j in range(beam_size):
#                     raw_finished = top_finished_raw_log_probs[i, j]
#                     if torch.isfinite(raw_finished):
#                         score = float(top_finished_scores[i, j].item())
#                         prediction = top_finished_sequences[i, j, 1:].detach().clone()
#                         finished[batch_id].append((score, prediction))

#                 finished[batch_id].sort(key=lambda item: item[0], reverse=True)

#                 valid_alive_mask = torch.isfinite(top_alive_scores[i])
#                 sample_alive_scores = top_alive_scores[i][valid_alive_mask]
#                 sample_alive_log_probs = top_alive_raw_log_probs[i][valid_alive_mask]
#                 sample_alive_sequences = top_alive_sequences[i][valid_alive_mask]
#                 sample_alive_parents = top_alive_parent_indices[i][valid_alive_mask]

#                 if len(finished[batch_id]) >= n_best:
#                     nth_finished_score = finished[batch_id][n_best - 1][0]
#                     if sample_alive_scores.numel() == 0 or float(sample_alive_scores[0].item()) <= nth_finished_score:
#                         sample_done[i] = True
#                         continue

#                 if sample_alive_scores.numel() == 0:
#                     sample_done[i] = True
#                     continue

#                 next_alive_seq.append(sample_alive_sequences)
#                 next_alive_log_probs.append(sample_alive_log_probs)
#                 next_encoder_indices.append(sample_alive_parents)
#                 next_batch_ids.append(batch_id)

#         if bool(sample_done.all()):
#             break

#         alive_seq = torch.cat(next_alive_seq, dim=0)
#         alive_log_probs = torch.stack(next_alive_log_probs, dim=0)
#         select_indices = torch.cat(next_encoder_indices, dim=0)
#         encoder_output = encoder_output.index_select(0, select_indices)
#         src_lens = src_lens.index_select(0, select_indices)
#         active_batch_ids = torch.tensor(next_batch_ids, dtype=torch.long, device=device)

#     for batch_id in range(batch_size):
#         finished[batch_id].sort(key=lambda item: item[0], reverse=True)
#         if not finished[batch_id]:
#             fallback = torch.full((1,), eos_index, dtype=torch.long, device=device)
#             finished[batch_id].append((float("-inf"), fallback))

#     if n_best == 1:
#         best_predictions = [batch_finished[0][1] for batch_finished in finished]
#         return pad_sequence(best_predictions, batch_first=True, padding_value=eos_index)

#     final_outputs: list[list[Tensor]] = []
#     final_scores: list[list[float]] = []
#     for batch_finished in finished:
#         chosen = batch_finished[:n_best]
#         final_outputs.append([prediction.detach().cpu() for _, prediction in chosen])
#         final_scores.append([score for score, _ in chosen])

#     return final_outputs, final_scores


# def diverse_beam_decode(
#     decoder: Any,
#     encoder_output: Tensor,
#     src_lens: Tensor,
#     bos_index: int,
#     eos_index: int,
#     beam_size: int = 5,
#     max_output_length: int = 100,
#     alpha: float = 0.6,
#     n_best: int = 1,
#     num_groups: int = 2,
#     diversity_strength: float = 0.5,
# ):
#     """
#     Diverse beam search with group-based hamming diversity.

#     Compatibility notes:
#     - Keeps the same decoder call pattern as ``beam_decode``.
#     - Keeps the same core inputs and return style as ``beam_decode``.

#     Search notes:
#     - The beam is partitioned into ``num_groups`` groups.
#     - Later groups are penalized when selecting tokens already chosen by
#       earlier groups at the same decoding step.
#     - Returned scores for ``n_best > 1`` follow the diversity-adjusted search
#       objective so they match the ranking used during decoding.
#     """
#     assert beam_size > 0, "Beam size must be > 0."
#     assert max_output_length > 0, "max_output_length must be > 0."
#     assert n_best > 0, "n_best must be > 0."
#     assert n_best <= beam_size, f"Can only return up to {beam_size} best hypotheses."
#     assert num_groups > 0, "num_groups must be > 0."
#     assert num_groups <= beam_size, "num_groups must be <= beam_size."

#     if num_groups == 1 or diversity_strength <= 0:
#         return beam_decode(
#             decoder=decoder,
#             encoder_output=encoder_output,
#             src_lens=src_lens,
#             bos_index=bos_index,
#             eos_index=eos_index,
#             beam_size=beam_size,
#             max_output_length=max_output_length,
#             alpha=alpha,
#             n_best=n_best,
#         )

#     device = encoder_output.device
#     batch_size = int(src_lens.size(0))
#     group_slices = _build_group_slices(beam_size, num_groups)

#     encoder_output = tile(encoder_output.contiguous(), beam_size, dim=0)
#     src_lens = tile(src_lens.contiguous(), beam_size, dim=0)

#     alive_seq = torch.full(
#         (batch_size * beam_size, 1),
#         bos_index,
#         dtype=torch.long,
#         device=device,
#     )

#     alive_log_probs = torch.full(
#         (batch_size, beam_size),
#         float("-inf"),
#         dtype=encoder_output.dtype,
#         device=device,
#     )
#     alive_log_probs[:, 0] = 0.0

#     active_batch_ids = torch.arange(batch_size, dtype=torch.long, device=device)
#     finished: list[list[tuple[float, Tensor]]] = [[] for _ in range(batch_size)]

#     for step in range(max_output_length):
#         active_batch_size = int(active_batch_ids.size(0))
#         if active_batch_size == 0:
#             break

#         decoder_input = alive_seq
#         tgt_lens = torch.full(
#             (decoder_input.size(0),),
#             decoder_input.size(1),
#             dtype=torch.long,
#             device=device,
#         )

#         step_logits = _extract_step_logits(
#             decoder(decoder_input, encoder_output, tgt_lens=tgt_lens, src_lens=src_lens),
#             decoder_input.size(0),
#         )

#         log_probs = F.log_softmax(step_logits, dim=-1)
#         vocab_size = int(log_probs.size(-1))

#         raw_candidate_log_probs = log_probs.view(active_batch_size, beam_size, vocab_size)
#         raw_candidate_log_probs = raw_candidate_log_probs + alive_log_probs.unsqueeze(-1)

#         next_length = decoder_input.size(1)
#         penalty = _length_penalty(next_length, alpha)
#         base_ranked_scores = raw_candidate_log_probs / penalty

#         beam_offsets = torch.arange(0, active_batch_size * beam_size, step=beam_size, device=device)
#         token_counts = torch.zeros(
#             (active_batch_size, vocab_size),
#             dtype=base_ranked_scores.dtype,
#             device=device,
#         )

#         sample_done = torch.zeros(active_batch_size, dtype=torch.bool, device=device)

#         if step + 1 == max_output_length:
#             for group_slice in group_slices:
#                 group_width = group_slice.stop - group_slice.start
#                 group_base_scores = base_ranked_scores[:, group_slice, :]
#                 group_adjusted_scores = group_base_scores - diversity_strength * token_counts.unsqueeze(1)
#                 flat_group_scores = group_adjusted_scores.reshape(active_batch_size, group_width * vocab_size)

#                 group_top_scores, group_top_ids = flat_group_scores.topk(group_width, dim=-1)
#                 group_top_parents = torch.div(group_top_ids, vocab_size, rounding_mode="floor")
#                 group_top_tokens = group_top_ids.fmod(vocab_size)
#                 group_parent_indices = group_top_parents + (beam_offsets + group_slice.start).unsqueeze(1)

#                 group_prefixes = alive_seq.index_select(0, group_parent_indices.reshape(-1))
#                 group_prefixes = group_prefixes.view(active_batch_size, group_width, -1)
#                 group_sequences = torch.cat([group_prefixes, group_top_tokens.unsqueeze(-1)], dim=-1)

#                 valid_group_mask = torch.isfinite(group_top_scores)
#                 valid_token_increments = valid_group_mask.to(token_counts.dtype)
#                 token_counts.scatter_add_(1, group_top_tokens, valid_token_increments)

#                 for i in range(active_batch_size):
#                     batch_id = int(active_batch_ids[i].item())
#                     for j in range(group_width):
#                         if not bool(valid_group_mask[i, j].item()):
#                             continue
#                         score = float(group_top_scores[i, j].item())
#                         prediction = _trim_to_eos(group_sequences[i, j, 1:], eos_index).detach().clone()
#                         finished[batch_id].append((score, prediction))

#                     sample_done[i] = True
#         else:
#             group_alive_sequences: list[Tensor] = []
#             group_alive_log_probs: list[Tensor] = []
#             group_alive_parent_indices: list[Tensor] = []
#             group_alive_scores: list[Tensor] = []

#             for group_slice in group_slices:
#                 group_width = group_slice.stop - group_slice.start
#                 group_base_scores = base_ranked_scores[:, group_slice, :]
#                 group_raw_log_probs = raw_candidate_log_probs[:, group_slice, :]
#                 group_adjusted_scores = group_base_scores - diversity_strength * token_counts.unsqueeze(1)

#                 eos_scores = group_adjusted_scores[:, :, eos_index]
#                 top_finished_scores, top_finished_parents = eos_scores.topk(group_width, dim=-1)
#                 top_finished_raw_log_probs = group_raw_log_probs[:, :, eos_index].gather(1, top_finished_parents)
#                 top_finished_parent_indices = top_finished_parents + (beam_offsets + group_slice.start).unsqueeze(1)

#                 top_finished_prefixes = alive_seq.index_select(0, top_finished_parent_indices.reshape(-1))
#                 top_finished_prefixes = top_finished_prefixes.view(active_batch_size, group_width, -1)
#                 eos_column = torch.full(
#                     (active_batch_size, group_width, 1),
#                     eos_index,
#                     dtype=torch.long,
#                     device=device,
#                 )
#                 top_finished_sequences = torch.cat([top_finished_prefixes, eos_column], dim=-1)

#                 non_eos_scores = group_adjusted_scores.clone()
#                 non_eos_scores[:, :, eos_index] = float("-inf")
#                 flat_non_eos_scores = non_eos_scores.reshape(active_batch_size, group_width * vocab_size)

#                 top_alive_scores, top_alive_flat_ids = flat_non_eos_scores.topk(group_width, dim=-1)
#                 flat_group_raw_log_probs = group_raw_log_probs.reshape(active_batch_size, group_width * vocab_size)
#                 top_alive_raw_log_probs = flat_group_raw_log_probs.gather(1, top_alive_flat_ids)
#                 top_alive_parents = torch.div(top_alive_flat_ids, vocab_size, rounding_mode="floor")
#                 top_alive_tokens = top_alive_flat_ids.fmod(vocab_size)
#                 top_alive_parent_indices = top_alive_parents + (beam_offsets + group_slice.start).unsqueeze(1)

#                 top_alive_prefixes = alive_seq.index_select(0, top_alive_parent_indices.reshape(-1))
#                 top_alive_prefixes = top_alive_prefixes.view(active_batch_size, group_width, -1)
#                 top_alive_sequences = torch.cat([top_alive_prefixes, top_alive_tokens.unsqueeze(-1)], dim=-1)

#                 valid_alive_mask = torch.isfinite(top_alive_scores)
#                 alive_token_increments = valid_alive_mask.to(token_counts.dtype)
#                 token_counts.scatter_add_(1, top_alive_tokens, alive_token_increments)

#                 group_alive_sequences.append(top_alive_sequences)
#                 group_alive_log_probs.append(top_alive_raw_log_probs)
#                 group_alive_parent_indices.append(top_alive_parent_indices)
#                 group_alive_scores.append(top_alive_scores)

#                 for i in range(active_batch_size):
#                     batch_id = int(active_batch_ids[i].item())
#                     for j in range(group_width):
#                         if not bool(torch.isfinite(top_finished_raw_log_probs[i, j]).item()):
#                             continue
#                         score = float(top_finished_scores[i, j].item())
#                         prediction = top_finished_sequences[i, j, 1:].detach().clone()
#                         finished[batch_id].append((score, prediction))

#             next_alive_seq = torch.cat(group_alive_sequences, dim=1)
#             next_alive_log_probs = torch.cat(group_alive_log_probs, dim=1)
#             next_parent_indices = torch.cat(group_alive_parent_indices, dim=1)
#             next_alive_scores = torch.cat(group_alive_scores, dim=1)

#             next_batch_ids: list[int] = []
#             kept_alive_seq: list[Tensor] = []
#             kept_alive_log_probs: list[Tensor] = []
#             kept_parent_indices: list[Tensor] = []

#             for i in range(active_batch_size):
#                 batch_id = int(active_batch_ids[i].item())
#                 finished[batch_id].sort(key=lambda item: item[0], reverse=True)

#                 sample_alive_scores = next_alive_scores[i]
#                 finite_alive_scores = sample_alive_scores[torch.isfinite(sample_alive_scores)]

#                 if len(finished[batch_id]) >= n_best:
#                     nth_finished_score = finished[batch_id][n_best - 1][0]
#                     if finite_alive_scores.numel() == 0 or float(finite_alive_scores.max().item()) <= nth_finished_score:
#                         sample_done[i] = True
#                         continue

#                 if finite_alive_scores.numel() == 0:
#                     sample_done[i] = True
#                     continue

#                 kept_alive_seq.append(next_alive_seq[i])
#                 kept_alive_log_probs.append(next_alive_log_probs[i])
#                 kept_parent_indices.append(next_parent_indices[i])
#                 next_batch_ids.append(batch_id)

#         if bool(sample_done.all()):
#             break

#         alive_seq = torch.cat(kept_alive_seq, dim=0)
#         alive_log_probs = torch.stack(kept_alive_log_probs, dim=0)
#         select_indices = torch.cat(kept_parent_indices, dim=0)
#         encoder_output = encoder_output.index_select(0, select_indices)
#         src_lens = src_lens.index_select(0, select_indices)
#         active_batch_ids = torch.tensor(next_batch_ids, dtype=torch.long, device=device)

#     for batch_id in range(batch_size):
#         finished[batch_id].sort(key=lambda item: item[0], reverse=True)
#         if not finished[batch_id]:
#             fallback = torch.full((1,), eos_index, dtype=torch.long, device=device)
#             finished[batch_id].append((float("-inf"), fallback))

#     if n_best == 1:
#         best_predictions = [batch_finished[0][1] for batch_finished in finished]
#         return pad_sequence(best_predictions, batch_first=True, padding_value=eos_index)

#     final_outputs: list[list[Tensor]] = []
#     final_scores: list[list[float]] = []
#     for batch_finished in finished:
#         chosen = batch_finished[:n_best]
#         final_outputs.append([prediction.detach().cpu() for _, prediction in chosen])
#         final_scores.append([score for score, _ in chosen])

#     return final_outputs, final_scores


# beam_decode_diverse = diverse_beam_decode



# 上述注释部分的实现也是正确的，下面的实现做了小的优化调整
from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.nn.utils.rnn import pad_sequence


def tile(x: Tensor | tuple[Tensor, ...], count: int, dim: int = 0) -> Tensor | tuple[Tensor, ...]:
    """
    Repeat a tensor along one dimension for beam expansion.

    This is equivalent to duplicating each item ``count`` times along ``dim``.
    """
    if isinstance(x, tuple):
        return tuple(tile(item, count, dim) for item in x)
    return x.repeat_interleave(count, dim=dim).contiguous()


def _length_penalty(length: int, alpha: float) -> float:
    if alpha < 0:
        return 1.0
    return ((5.0 + float(length)) / 6.0) ** alpha


def _trim_to_eos(sequence: Tensor, eos_index: int) -> Tensor:
    eos_positions = torch.nonzero(sequence == eos_index, as_tuple=False)
    if eos_positions.numel() == 0:
        return sequence
    first_eos = int(eos_positions[0].item())
    return sequence[: first_eos + 1]


def _build_group_slices(beam_size: int, num_groups: int) -> list[slice]:
    base_group_size = beam_size // num_groups
    remainder = beam_size % num_groups

    slices: list[slice] = []
    start = 0
    for group_idx in range(num_groups):
        current_size = base_group_size + (1 if group_idx < remainder else 0)
        end = start + current_size
        slices.append(slice(start, end))
        start = end

    return slices


def _take_n_best(batch_finished, n_best: int, eos_index: int):
    """Return exactly n_best entries, explicitly duplicating the best if needed."""
    batch_finished.sort(key=lambda item: item[0], reverse=True)
    if not batch_finished:
        batch_finished.append((float("-inf"), torch.tensor([eos_index], dtype=torch.long)))
    chosen = batch_finished[:n_best]
    while len(chosen) < n_best:
        score, prediction = chosen[0]
        chosen.append((score, prediction.clone()))
    return chosen


def _extract_step_logits(logits: Tensor, batch_beam_size: int) -> Tensor:
    """
    Return logits for the newest decoding step.

    The expected decoder output is ``[batch_beam, time, vocab]``. For minimum
    compatibility, ``[batch_beam, vocab]`` is also accepted.
    """
    if logits.dim() == 2:
        return logits
    if logits.dim() < 2:
        raise ValueError(f"Decoder logits must have at least 2 dimensions, got {tuple(logits.shape)}.")

    if logits.size(0) != batch_beam_size:
        logits = logits.reshape(batch_beam_size, -1, logits.size(-1))
    elif logits.dim() != 3:
        logits = logits.reshape(batch_beam_size, -1, logits.size(-1))

    return logits[:, -1, :]


def beam_decode(
    decoder: Any,
    encoder_output: Tensor,
    src_lens: Tensor,
    bos_index: int,
    eos_index: int,
    beam_size: int = 5,
    max_output_length: int = 100,
    alpha: float = 0.6,
    n_best: int = 1,
):
    """
    Beam search for a Transformer decoder.

    Compatibility notes:
    - Keeps the current decoder call pattern:
      ``decoder(decoder_input, encoder_output, tgt_lens=..., src_lens=...)``
    - Keeps the legacy return style:
      ``n_best == 1`` -> padded Tensor ``[batch, dec_len]``
      ``n_best > 1`` -> ``(predictions, scores)``

    Search notes:
    - Finished hypotheses are never expanded again.
    - Length penalty is used only for ranking, while cumulative raw log-prob is
      preserved internally.
    """
    assert beam_size > 0, "Beam size must be > 0."
    assert max_output_length > 0, "max_output_length must be > 0."
    assert n_best > 0, "n_best must be > 0."
    assert n_best <= beam_size, f"Can only return up to {beam_size} best hypotheses."

    device = encoder_output.device
    batch_size = int(src_lens.size(0))

    encoder_output = tile(encoder_output.contiguous(), beam_size, dim=0)
    src_lens = tile(src_lens.contiguous(), beam_size, dim=0)

    alive_seq = torch.full(
        (batch_size * beam_size, 1),
        bos_index,
        dtype=torch.long,
        device=device,
    )

    alive_log_probs = torch.full(
        (batch_size, beam_size),
        float("-inf"),
        dtype=encoder_output.dtype,
        device=device,
    )
    alive_log_probs[:, 0] = 0.0

    active_batch_ids = torch.arange(batch_size, dtype=torch.long, device=device)
    finished: list[list[tuple[float, Tensor]]] = [[] for _ in range(batch_size)]

    for step in range(max_output_length):
        active_batch_size = int(active_batch_ids.size(0))
        if active_batch_size == 0:
            break

        decoder_input = alive_seq
        tgt_lens = torch.full(
            (decoder_input.size(0),),
            decoder_input.size(1),
            dtype=torch.long,
            device=device,
        )

        step_logits = _extract_step_logits(
            decoder(decoder_input, encoder_output, tgt_lens=tgt_lens, src_lens=src_lens),
            decoder_input.size(0),
        )

        log_probs = F.log_softmax(step_logits, dim=-1)
        log_probs[:, bos_index] = float("-inf")
        log_probs[:, 0] = float("-inf")  # This project's PAD id is 0.
        vocab_size = int(log_probs.size(-1))

        raw_candidate_log_probs = log_probs.view(active_batch_size, beam_size, vocab_size)
        raw_candidate_log_probs = raw_candidate_log_probs + alive_log_probs.unsqueeze(-1)

        next_length = step + 1  # Candidate token count, excluding BOS.
        penalty = _length_penalty(next_length, alpha)
        ranked_candidate_scores = raw_candidate_log_probs / penalty

        flat_ranked_scores = ranked_candidate_scores.reshape(active_batch_size, beam_size * vocab_size)
        flat_raw_log_probs = raw_candidate_log_probs.reshape(active_batch_size, beam_size * vocab_size)
        beam_offsets = torch.arange(0, active_batch_size * beam_size, step=beam_size, device=device)

        sample_done = torch.zeros(active_batch_size, dtype=torch.bool, device=device)
        next_alive_seq: list[Tensor] = []
        next_alive_log_probs: list[Tensor] = []
        next_encoder_indices: list[Tensor] = []
        next_batch_ids: list[int] = []

        if step + 1 == max_output_length:
            final_scores, final_flat_ids = flat_ranked_scores.topk(beam_size, dim=-1)
            final_parent = torch.div(final_flat_ids, vocab_size, rounding_mode="floor")
            final_tokens = final_flat_ids.fmod(vocab_size)
            final_parent_indices = final_parent + beam_offsets.unsqueeze(1)

            final_prefixes = alive_seq.index_select(0, final_parent_indices.reshape(-1))
            final_prefixes = final_prefixes.view(active_batch_size, beam_size, -1)
            final_sequences = torch.cat([final_prefixes, final_tokens.unsqueeze(-1)], dim=-1)

            for i in range(active_batch_size):
                batch_id = int(active_batch_ids[i].item())
                for j in range(beam_size):
                    score = float(final_scores[i, j].item())
                    prediction = _trim_to_eos(final_sequences[i, j, 1:], eos_index).detach().clone()
                    finished[batch_id].append((score, prediction))
                sample_done[i] = True
        else:
            eos_scores = ranked_candidate_scores[:, :, eos_index]
            top_finished_scores, top_finished_parents = eos_scores.topk(beam_size, dim=-1)
            top_finished_raw_log_probs = raw_candidate_log_probs[:, :, eos_index].gather(1, top_finished_parents)
            top_finished_parent_indices = top_finished_parents + beam_offsets.unsqueeze(1)

            top_finished_prefixes = alive_seq.index_select(0, top_finished_parent_indices.reshape(-1))
            top_finished_prefixes = top_finished_prefixes.view(active_batch_size, beam_size, -1)
            eos_column = torch.full(
                (active_batch_size, beam_size, 1),
                eos_index,
                dtype=torch.long,
                device=device,
            )
            top_finished_sequences = torch.cat([top_finished_prefixes, eos_column], dim=-1)

            non_eos_scores = ranked_candidate_scores.clone()
            non_eos_scores[:, :, eos_index] = float("-inf")
            flat_non_eos_scores = non_eos_scores.reshape(active_batch_size, beam_size * vocab_size)

            top_alive_scores, top_alive_flat_ids = flat_non_eos_scores.topk(beam_size, dim=-1)
            top_alive_raw_log_probs = flat_raw_log_probs.gather(1, top_alive_flat_ids)
            top_alive_parents = torch.div(top_alive_flat_ids, vocab_size, rounding_mode="floor")
            top_alive_tokens = top_alive_flat_ids.fmod(vocab_size)
            top_alive_parent_indices = top_alive_parents + beam_offsets.unsqueeze(1)

            top_alive_prefixes = alive_seq.index_select(0, top_alive_parent_indices.reshape(-1))
            top_alive_prefixes = top_alive_prefixes.view(active_batch_size, beam_size, -1)
            top_alive_sequences = torch.cat([top_alive_prefixes, top_alive_tokens.unsqueeze(-1)], dim=-1)

            for i in range(active_batch_size):
                batch_id = int(active_batch_ids[i].item())

                for j in range(beam_size):
                    raw_finished = top_finished_raw_log_probs[i, j]
                    if torch.isfinite(raw_finished):
                        score = float(top_finished_scores[i, j].item())
                        prediction = top_finished_sequences[i, j, 1:].detach().clone()
                        finished[batch_id].append((score, prediction))

                finished[batch_id].sort(key=lambda item: item[0], reverse=True)

                valid_alive_mask = torch.isfinite(top_alive_scores[i])
                sample_alive_scores = top_alive_scores[i][valid_alive_mask]
                sample_alive_log_probs = top_alive_raw_log_probs[i][valid_alive_mask]
                sample_alive_sequences = top_alive_sequences[i][valid_alive_mask]
                sample_alive_parents = top_alive_parent_indices[i][valid_alive_mask]

                # With nonzero length penalty, alive scores are not an upper bound
                # on future finished scores; score-based pruning is only safe at alpha=0.
                if alpha == 0 and len(finished[batch_id]) >= n_best:
                    nth_finished_score = finished[batch_id][n_best - 1][0]
                    if sample_alive_scores.numel() == 0 or float(sample_alive_scores[0].item()) <= nth_finished_score:
                        sample_done[i] = True
                        continue

                if sample_alive_scores.numel() == 0:
                    sample_done[i] = True
                    continue

                next_alive_seq.append(sample_alive_sequences)
                next_alive_log_probs.append(sample_alive_log_probs)
                next_encoder_indices.append(sample_alive_parents)
                next_batch_ids.append(batch_id)

        if bool(sample_done.all()):
            break

        alive_seq = torch.cat(next_alive_seq, dim=0)
        alive_log_probs = torch.stack(next_alive_log_probs, dim=0)
        select_indices = torch.cat(next_encoder_indices, dim=0)
        encoder_output = encoder_output.index_select(0, select_indices)
        src_lens = src_lens.index_select(0, select_indices)
        active_batch_ids = torch.tensor(next_batch_ids, dtype=torch.long, device=device)

    for batch_id in range(batch_size):
        if not finished[batch_id]:
            fallback = torch.full((1,), eos_index, dtype=torch.long, device=device)
            finished[batch_id].append((float("-inf"), fallback))
        finished[batch_id] = _take_n_best(finished[batch_id], n_best, eos_index)

    if n_best == 1:
        best_predictions = [batch_finished[0][1] for batch_finished in finished]
        return pad_sequence(best_predictions, batch_first=True, padding_value=eos_index)

    final_outputs: list[list[Tensor]] = []
    final_scores: list[list[float]] = []
    for batch_finished in finished:
        chosen = batch_finished[:n_best]
        final_outputs.append([prediction.detach().cpu() for _, prediction in chosen])
        final_scores.append([score for score, _ in chosen])

    return final_outputs, final_scores


def diverse_beam_decode(
    decoder: Any,
    encoder_output: Tensor,
    src_lens: Tensor,
    bos_index: int,
    eos_index: int,
    beam_size: int = 5,
    max_output_length: int = 100,
    alpha: float = 0.6,
    n_best: int = 1,
    num_groups: int = 2,
    diversity_strength: float = 0.5,
):
    """
    Diverse beam search with group-based hamming diversity.

    Compatibility notes:
    - Keeps the same decoder call pattern as ``beam_decode``.
    - Keeps the same core inputs and return style as ``beam_decode``.

    Search notes:
    - The beam is partitioned into ``num_groups`` groups.
    - Later groups are penalized when selecting tokens already chosen by
      earlier groups at the same decoding step.
    - Returned scores for ``n_best > 1`` follow the diversity-adjusted search
      objective so they match the ranking used during decoding.
    """
    assert beam_size > 0, "Beam size must be > 0."
    assert max_output_length > 0, "max_output_length must be > 0."
    assert n_best > 0, "n_best must be > 0."
    assert n_best <= beam_size, f"Can only return up to {beam_size} best hypotheses."
    assert num_groups > 0, "num_groups must be > 0."
    assert num_groups <= beam_size, "num_groups must be <= beam_size."

    if num_groups == 1 or diversity_strength <= 0:
        return beam_decode(
            decoder=decoder,
            encoder_output=encoder_output,
            src_lens=src_lens,
            bos_index=bos_index,
            eos_index=eos_index,
            beam_size=beam_size,
            max_output_length=max_output_length,
            alpha=alpha,
            n_best=n_best,
        )

    device = encoder_output.device
    batch_size = int(src_lens.size(0))
    group_slices = _build_group_slices(beam_size, num_groups)

    encoder_output = tile(encoder_output.contiguous(), beam_size, dim=0)
    src_lens = tile(src_lens.contiguous(), beam_size, dim=0)

    alive_seq = torch.full(
        (batch_size * beam_size, 1),
        bos_index,
        dtype=torch.long,
        device=device,
    )

    alive_log_probs = torch.full(
        (batch_size, beam_size),
        float("-inf"),
        dtype=encoder_output.dtype,
        device=device,
    )
    alive_log_probs[:, 0] = 0.0

    active_batch_ids = torch.arange(batch_size, dtype=torch.long, device=device)
    finished: list[list[tuple[float, Tensor]]] = [[] for _ in range(batch_size)]

    for step in range(max_output_length):
        active_batch_size = int(active_batch_ids.size(0))
        if active_batch_size == 0:
            break

        decoder_input = alive_seq
        tgt_lens = torch.full(
            (decoder_input.size(0),),
            decoder_input.size(1),
            dtype=torch.long,
            device=device,
        )

        step_logits = _extract_step_logits(
            decoder(decoder_input, encoder_output, tgt_lens=tgt_lens, src_lens=src_lens),
            decoder_input.size(0),
        )

        log_probs = F.log_softmax(step_logits, dim=-1)
        log_probs[:, bos_index] = float("-inf")
        log_probs[:, 0] = float("-inf")  # This project's PAD id is 0.
        vocab_size = int(log_probs.size(-1))

        raw_candidate_log_probs = log_probs.view(active_batch_size, beam_size, vocab_size)
        raw_candidate_log_probs = raw_candidate_log_probs + alive_log_probs.unsqueeze(-1)

        next_length = step + 1  # Candidate token count, excluding BOS.
        penalty = _length_penalty(next_length, alpha)
        base_ranked_scores = raw_candidate_log_probs / penalty

        beam_offsets = torch.arange(0, active_batch_size * beam_size, step=beam_size, device=device)
        token_counts = torch.zeros(
            (active_batch_size, vocab_size),
            dtype=base_ranked_scores.dtype,
            device=device,
        )

        sample_done = torch.zeros(active_batch_size, dtype=torch.bool, device=device)

        if step + 1 == max_output_length:
            for group_slice in group_slices:
                group_width = group_slice.stop - group_slice.start
                group_base_scores = base_ranked_scores[:, group_slice, :]
                group_adjusted_scores = group_base_scores - diversity_strength * token_counts.unsqueeze(1)
                flat_group_scores = group_adjusted_scores.reshape(active_batch_size, group_width * vocab_size)

                group_top_scores, group_top_ids = flat_group_scores.topk(group_width, dim=-1)
                group_top_parents = torch.div(group_top_ids, vocab_size, rounding_mode="floor")
                group_top_tokens = group_top_ids.fmod(vocab_size)
                group_parent_indices = group_top_parents + (beam_offsets + group_slice.start).unsqueeze(1)

                group_prefixes = alive_seq.index_select(0, group_parent_indices.reshape(-1))
                group_prefixes = group_prefixes.view(active_batch_size, group_width, -1)
                group_sequences = torch.cat([group_prefixes, group_top_tokens.unsqueeze(-1)], dim=-1)

                valid_group_mask = torch.isfinite(group_top_scores)
                valid_token_increments = valid_group_mask.to(token_counts.dtype)
                token_counts.scatter_add_(1, group_top_tokens, valid_token_increments)

                for i in range(active_batch_size):
                    batch_id = int(active_batch_ids[i].item())
                    for j in range(group_width):
                        if not bool(valid_group_mask[i, j].item()):
                            continue
                        score = float(group_top_scores[i, j].item())
                        prediction = _trim_to_eos(group_sequences[i, j, 1:], eos_index).detach().clone()
                        finished[batch_id].append((score, prediction))

                    sample_done[i] = True
        else:
            group_alive_sequences: list[Tensor] = []
            group_alive_log_probs: list[Tensor] = []
            group_alive_parent_indices: list[Tensor] = []
            group_alive_scores: list[Tensor] = []

            for group_slice in group_slices:
                group_width = group_slice.stop - group_slice.start
                group_base_scores = base_ranked_scores[:, group_slice, :]
                group_raw_log_probs = raw_candidate_log_probs[:, group_slice, :]
                group_adjusted_scores = group_base_scores - diversity_strength * token_counts.unsqueeze(1)

                eos_scores = group_adjusted_scores[:, :, eos_index]
                top_finished_scores, top_finished_parents = eos_scores.topk(group_width, dim=-1)
                top_finished_raw_log_probs = group_raw_log_probs[:, :, eos_index].gather(1, top_finished_parents)
                top_finished_parent_indices = top_finished_parents + (beam_offsets + group_slice.start).unsqueeze(1)

                top_finished_prefixes = alive_seq.index_select(0, top_finished_parent_indices.reshape(-1))
                top_finished_prefixes = top_finished_prefixes.view(active_batch_size, group_width, -1)
                eos_column = torch.full(
                    (active_batch_size, group_width, 1),
                    eos_index,
                    dtype=torch.long,
                    device=device,
                )
                top_finished_sequences = torch.cat([top_finished_prefixes, eos_column], dim=-1)

                non_eos_scores = group_adjusted_scores.clone()
                non_eos_scores[:, :, eos_index] = float("-inf")
                flat_non_eos_scores = non_eos_scores.reshape(active_batch_size, group_width * vocab_size)

                top_alive_scores, top_alive_flat_ids = flat_non_eos_scores.topk(group_width, dim=-1)
                flat_group_raw_log_probs = group_raw_log_probs.reshape(active_batch_size, group_width * vocab_size)
                top_alive_raw_log_probs = flat_group_raw_log_probs.gather(1, top_alive_flat_ids)
                top_alive_parents = torch.div(top_alive_flat_ids, vocab_size, rounding_mode="floor")
                top_alive_tokens = top_alive_flat_ids.fmod(vocab_size)
                top_alive_parent_indices = top_alive_parents + (beam_offsets + group_slice.start).unsqueeze(1)

                top_alive_prefixes = alive_seq.index_select(0, top_alive_parent_indices.reshape(-1))
                top_alive_prefixes = top_alive_prefixes.view(active_batch_size, group_width, -1)
                top_alive_sequences = torch.cat([top_alive_prefixes, top_alive_tokens.unsqueeze(-1)], dim=-1)

                valid_alive_mask = torch.isfinite(top_alive_scores)
                alive_token_increments = valid_alive_mask.to(token_counts.dtype)
                token_counts.scatter_add_(1, top_alive_tokens, alive_token_increments)

                group_alive_sequences.append(top_alive_sequences)
                group_alive_log_probs.append(top_alive_raw_log_probs)
                group_alive_parent_indices.append(top_alive_parent_indices)
                group_alive_scores.append(top_alive_scores)

                for i in range(active_batch_size):
                    batch_id = int(active_batch_ids[i].item())
                    for j in range(group_width):
                        if not bool(torch.isfinite(top_finished_raw_log_probs[i, j]).item()):
                            continue
                        score = float(top_finished_scores[i, j].item())
                        prediction = top_finished_sequences[i, j, 1:].detach().clone()
                        finished[batch_id].append((score, prediction))

            next_alive_seq = torch.cat(group_alive_sequences, dim=1)
            next_alive_log_probs = torch.cat(group_alive_log_probs, dim=1)
            next_parent_indices = torch.cat(group_alive_parent_indices, dim=1)
            next_alive_scores = torch.cat(group_alive_scores, dim=1)

            next_batch_ids: list[int] = []
            kept_alive_seq: list[Tensor] = []
            kept_alive_log_probs: list[Tensor] = []
            kept_parent_indices: list[Tensor] = []

            for i in range(active_batch_size):
                batch_id = int(active_batch_ids[i].item())
                finished[batch_id].sort(key=lambda item: item[0], reverse=True)

                sample_alive_scores = next_alive_scores[i]
                finite_alive_scores = sample_alive_scores[torch.isfinite(sample_alive_scores)]

                # With nonzero length penalty, alive scores are not an upper bound
                # on future finished scores; score-based pruning is only safe at alpha=0.
                if alpha == 0 and len(finished[batch_id]) >= n_best:
                    nth_finished_score = finished[batch_id][n_best - 1][0]
                    if finite_alive_scores.numel() == 0 or float(finite_alive_scores.max().item()) <= nth_finished_score:
                        sample_done[i] = True
                        continue

                if finite_alive_scores.numel() == 0:
                    sample_done[i] = True
                    continue

                kept_alive_seq.append(next_alive_seq[i])
                kept_alive_log_probs.append(next_alive_log_probs[i])
                kept_parent_indices.append(next_parent_indices[i])
                next_batch_ids.append(batch_id)

        if bool(sample_done.all()):
            break

        alive_seq = torch.cat(kept_alive_seq, dim=0)
        alive_log_probs = torch.stack(kept_alive_log_probs, dim=0)
        select_indices = torch.cat(kept_parent_indices, dim=0)
        encoder_output = encoder_output.index_select(0, select_indices)
        src_lens = src_lens.index_select(0, select_indices)
        active_batch_ids = torch.tensor(next_batch_ids, dtype=torch.long, device=device)

    for batch_id in range(batch_size):
        if not finished[batch_id]:
            fallback = torch.full((1,), eos_index, dtype=torch.long, device=device)
            finished[batch_id].append((float("-inf"), fallback))
        finished[batch_id] = _take_n_best(finished[batch_id], n_best, eos_index)

    if n_best == 1:
        best_predictions = [batch_finished[0][1] for batch_finished in finished]
        return pad_sequence(best_predictions, batch_first=True, padding_value=eos_index)

    final_outputs: list[list[Tensor]] = []
    final_scores: list[list[float]] = []
    for batch_finished in finished:
        chosen = batch_finished[:n_best]
        final_outputs.append([prediction.detach().cpu() for _, prediction in chosen])
        final_scores.append([score for score, _ in chosen])

    return final_outputs, final_scores


beam_decode_diverse = diverse_beam_decode

