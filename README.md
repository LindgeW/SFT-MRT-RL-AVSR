# SFT-MRT-DPO/GRPO learning for robust AVSR

### Overview
- The core idea is to combine MRT and DPO to train a robust AVSR model. The N-best candidate results decoded by beam search are used for MRT; the one with the highest or second-highest WER among the N results is taken as the rejected example, and the ground-truth is taken as the chosen example for DPO. Notably, before the MRT-DPO training, our AVSR model needs to undergo standard supervised training (i.e., SFT) to obtain the base/reference model.
- Improvement: replace DPO with GRPO; negative WER acts as reward; N-best results produce the group reward scores.
- WER = $\frac{(S + I + D)}{N}$ -> reward = -WER / 1-WER / exp(-3*WER)
- type-aware WER = $\frac{(w_s\*S + w_i\*I + w_d\*D)}{N}$, where $w_s$, $w_i$, $w_d$ control the importance of recognition error type.
  
- [x] Supervised Fine-Tuning (SFT)
- [x] Minimum Risk Training (MRT)
- [x] Direct Preference Optimization (DPO)
- [x] Group Relative Policy Optimization (GRPO)


### Training
> python grpo_trainer.py | grpo_trainer2.py 0 grid

The active GRPO path is `MRT_GRPO_Trainer_MultiStep`: it stores behavior-policy token log-probs, uses a frozen SFT reference, and applies standard group-relative advantages and clipped updates. Candidate-specific decoder lengths are derived from candidate tokens.

### Reproducibility notes
- Install dependencies from `requirements.txt` and place the datasets, NoiseX-92 files, vocabulary files, and SFT checkpoint at the paths configured in the trainers.
- GRID evaluation currently uses babble noise at -5 dB, whereas CMLR evaluation uses clean audio; report these as different evaluation conditions.
- Beam-search N-best groups are deterministic and may contain near-duplicates. For stronger GRPO exploration, add temperature/top-k/top-p sampling and report the active-group ratio.
- Model-quality validation requires the original multimodal data and checkpoints; tensor-level regression tests alone do not establish a WER improvement.

<img src="./imgs/grpo.jpg" width="450" height="400" alt="grpo loss">
