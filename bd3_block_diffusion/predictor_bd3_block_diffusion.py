"""Predictor implementation for Bd3BlockDiffusion model.

This file implements the inference/generation logic.
Based on ARLM implementation - modify as needed.
"""

from typing import List, Dict, Any, Optional, Literal, Tuple
import torch
from jaxtyping import Integer, Bool
from torch import Tensor as TT
from xlm.harness import Predictor
from xlm.datamodule import Tokenizer
from xlm.noise import NoiseSchedule
from .types_bd3_block_diffusion import Bd3BlockDiffusionBatch, Bd3BlockDiffusionPredictionDict, Bd3BlockDiffusionModel


class Bd3BlockDiffusionPredictor(Predictor[Bd3BlockDiffusionBatch, Bd3BlockDiffusionPredictionDict]):
    """Predictor for Bd3BlockDiffusion model.
    
    TODO: Implement your prediction/generation logic. Common patterns include:
    - Autoregressive generation (for language models)
    - Parallel generation (for masked language models)
    - Custom generation strategies
    """

    def __init__(
        self,
        model: Bd3BlockDiffusionModel = None,
        tokenizer: Tokenizer = None,
        noise_schedule: NoiseSchedule = None,
        max_steps: int = 100,
        max_length: int = 512,
        sampling_method: str = "sample_top_p",
        p: float = 0.9,
        top_k: int = 50,
        temperature: float = 1.0,
        **kwargs
    ):
        """Initialize the predictor.

        Args:
            model: The model instance
            tokenizer: Tokenizer for text processing
            noise_schedule: Noise schedule (if applicable)
            max_steps: Maximum number of generation steps
            max_length: Maximum sequence length
            sampling_method: Sampling strategy (sample_top_p, sample_top_k, greedy)
            p: Top-p value for nucleus sampling
            top_k: Top-k value for top-k sampling
            temperature: Temperature for sampling
            **kwargs: Additional generation parameters
        """
        self.model = model
        self.tokenizer = tokenizer
        self.noise_schedule = noise_schedule
        self.max_steps = max_steps
        self.max_length = max_length
        self.sampling_method = sampling_method
        self.p = p
        self.top_k = top_k
        self.temperature = temperature

    @torch._dynamo.disable()
    def predict(
        self,
        batch: Dict[str, Any],  # type: ignore
        batch_idx: Optional[int] = None,
        dataloader_idx: Optional[int] = None,
        dataloader_name: Optional[str] = None,
        max_len: int = 0,
    ) -> Bd3BlockDiffusionPredictionDict:
        """Generate predictions from the model.

        Args:
            batch: Input batch
            batch_idx: Batch index
            dataloader_idx: Dataloader index  
            dataloader_name: Dataloader name
            max_len: Maximum length override

        Returns:
            Dictionary containing generated text and token IDs
        """
        # Record start time
        import time
        start_time = time.time()
        
        # Get batch information
        batch_size = batch["input_ids"].size(0)
        input_length = batch["input_ids"].size(1)
        device = batch["input_ids"].device
        
        # Determine generation length
        generation_steps = max_len if max_len > 0 else self.max_steps
        max_total_length = min(input_length + generation_steps, self.max_length)
        
        # Initialize generation state
        current_ids = batch["input_ids"].clone()
        current_attention_mask = batch["attention_mask"].clone()
        
        # Track positions
        positions = current_attention_mask.cumsum(dim=1) - 1
        positions *= current_attention_mask
        
        # Generate tokens autoregressively
        for step in range(generation_steps):
            if current_ids.size(1) >= max_total_length:
                break
                
            # Create causal attention mask
            seq_len = current_ids.size(1)
            causal_mask = torch.tril(
                torch.ones(seq_len, seq_len, dtype=torch.bool, device=device)
            )
            expanded_attention_mask = current_attention_mask.unsqueeze(1)
            causal_attention_mask = expanded_attention_mask & causal_mask
            
            # Forward pass
            with torch.no_grad():
                logits = self.model(current_ids, causal_attention_mask, positions)
                
            # Get next token logits  
            next_token_logits = logits[:, -1, :]
            
            # Sample next tokens
            if self.sampling_method == "sample_top_k":
                next_token_ids = self._sample_top_k(next_token_logits)
            elif self.sampling_method == "sample_top_p": 
                next_token_ids = self._sample_top_p(next_token_logits)
            else:  # Default to greedy
                next_token_ids = torch.argmax(next_token_logits, dim=-1, keepdim=True)
            
            # Append new tokens
            current_ids = torch.cat([current_ids, next_token_ids], dim=1)
            
            # Update attention mask
            new_attention = torch.ones(
                batch_size, 1, dtype=current_attention_mask.dtype, device=device
            )
            current_attention_mask = torch.cat([current_attention_mask, new_attention], dim=1)
            
            # Update positions
            new_positions = positions.max(dim=1, keepdim=True)[0] + 1
            positions = torch.cat([positions, new_positions], dim=1)
            
            # TODO: Add stopping criteria (EOS detection)
            
        # Decode to text
        generated_text = []
        generated_text_with_spl = []
        for i in range(batch_size):
            tokens = current_ids[i].tolist()
            text = self.tokenizer.decode(tokens, skip_special_tokens=True)
            text_with_spl = self.tokenizer.decode(tokens, skip_special_tokens=False)
            generated_text.append(text)
            generated_text_with_spl.append(text_with_spl)
        
        # Record end time
        end_time = time.time()
        time_taken = [end_time - start_time] * batch_size
        
        return {
            "text": generated_text,
            "text_with_spl_tokens": generated_text_with_spl,
            "ids": current_ids,
            "attention_mask": current_attention_mask,
            "positions": positions,
            "time_taken": time_taken,
            "output_start_idx": input_length,
        }

    def _sample_top_k(self, logits: torch.Tensor, k: int) -> torch.Tensor:
        """Top-k sampling implementation."""
        # TODO: Implement top-k sampling
        # For now, just return greedy
        return torch.argmax(logits, dim=-1, keepdim=True)

    def _sample_top_p(self, logits: torch.Tensor, p: float) -> torch.Tensor:
        """Top-p (nucleus) sampling implementation."""
        # TODO: Implement top-p sampling
        # For now, just return greedy
        return torch.argmax(logits, dim=-1, keepdim=True)

    def to_dict(self, batch: Bd3BlockDiffusionBatch, preds: Bd3BlockDiffusionPredictionDict, **kwargs) -> List[Dict[str, Any]]:
        """Convert predictions to dictionary format for logging.

        Args:
            batch: Original input batch
            preds: Model predictions
            **kwargs: Additional arguments

        Returns:
            List of dictionaries containing prediction results
        """
        # TODO: Customize this based on what you want to log
        
        results = []
        for i in range(len(preds["text"])):
            result = {
                "generated_text": preds["text"][i],
                "generated_ids": preds["ids"][i].tolist(),
                # TODO: Add any additional fields you want to log
                # For example:
                # "input_text": self.tokenizer.decode(batch["input_ids"][i]),
                # "generation_length": len(preds["ids"][i]) - len(batch["input_ids"][i]),
            }
            results.append(result)
        
        return results
