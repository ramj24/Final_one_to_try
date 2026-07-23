"""
Bd3BlockDiffusion - External Language Model for XLM Framework

This package implements the Bd3BlockDiffusion model with all necessary components:
- Model architecture (model_bd3_block_diffusion.py)
- Loss function (loss_bd3_block_diffusion.py) 
- Predictor for inference (predictor_bd3_block_diffusion.py)
- Data module (datamodule_bd3_block_diffusion.py)
- Metrics computation (metrics_bd3_block_diffusion.py)
- Type definitions (types_bd3_block_diffusion.py)

To use this model:
1. Add 'bd3_block_diffusion' to your xlm_models.json file
2. Use model_type=bd3_block_diffusion and model=bd3_block_diffusion in your config
"""

from .model_bd3_block_diffusion import Bd3BlockDiffusionModel
from .loss_bd3_block_diffusion import Bd3BlockDiffusionLoss
from .predictor_bd3_block_diffusion import Bd3BlockDiffusionPredictor
from .datamodule_bd3_block_diffusion import DefaultBd3BlockDiffusionCollator, Bd3BlockDiffusionSeq2SeqCollator
from .types_bd3_block_diffusion import (
    Bd3BlockDiffusionBatch,
    Bd3BlockDiffusionSeq2SeqBatch, 
    Bd3BlockDiffusionLossDict,
    Bd3BlockDiffusionPredictionDict,
)

__all__ = [
    "RotaryTransformerBd3BlockDiffusionModel",
    "Bd3BlockDiffusionLoss", 
    "Bd3BlockDiffusionPredictor",
    "DefaultBd3BlockDiffusionCollator",
    "Bd3BlockDiffusionSeq2SeqCollator",
    "Bd3BlockDiffusionBatch",
    "Bd3BlockDiffusionSeq2SeqBatch",
    "Bd3BlockDiffusionLossDict",
    "Bd3BlockDiffusionPredictionDict",
]
