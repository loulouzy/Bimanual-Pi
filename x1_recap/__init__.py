"""RECAP (RL with Experience and Corrections via Advantage-conditioned Policies) pipeline for X1 pi0.5.

4-stage modular pipeline aligned with RLinf RECAP, RECAP on YAM, and PiStar (pi*0.6):
  Stage 0 (local):  export_rollouts.py    - Export reviewed X1 rollouts + editor labels + teleop masks to LeRobot v2.1
  Stage 1 (remote): merge_recap_dataset.py - Merge Stage B demos + rollouts into canonical dataset + stage returns
  Stage 2 (remote): train_value_model.py   - 8-GPU DDP PaliGemma 201-bin HL-Gauss distributional value model V(o, l)
  Stage 3 (remote): label_advantages.py    - 8-GPU value inference + N-step advantage + binarization + train view
  Stage 4 (remote): run_recap_train.py     - 8-GPU OpenPI pi0.5 advantage-conditioned CFG fine-tuning from Stage B 30k
"""
from .returns import (
    ADV_NEG_PREFIX,
    ADV_POS_PREFIX,
    ADVANTAGE_HORIZON,
    NUM_BINS,
    STAGES,
    V_MAX,
    V_MIN,
    format_advantage_prompt,
    stage_from_prompt,
    strip_advantage_prefix,
)

__all__ = [
    'ADV_NEG_PREFIX',
    'ADV_POS_PREFIX',
    'ADVANTAGE_HORIZON',
    'NUM_BINS',
    'STAGES',
    'V_MAX',
    'V_MIN',
    'format_advantage_prompt',
    'stage_from_prompt',
    'strip_advantage_prefix',
]
