"""Loss function implementation for Bd3BlockDiffusion model.

This file implements the training loss computation. Modify the loss_fn method
to implement your specific loss computation logic.
"""

from typing import Optional
import torch
import torch.nn.functional as F
from xlm.harness import LossFunction, Harness
from xlm.datamodule import Tokenizer
from .types_bd3_block_diffusion import Bd3BlockDiffusionBatch, Bd3BlockDiffusionLossDict, Bd3BlockDiffusionModel


class Bd3BlockDiffusionLoss(LossFunction[Bd3BlockDiffusionBatch, Bd3BlockDiffusionLossDict]):
    """Loss function for Bd3BlockDiffusion model.
    
    TODO: Implement your loss computation logic. Common patterns include:
    - Language modeling loss (cross-entropy on next token prediction)
    - Classification loss 
    - Custom loss functions for specialized tasks
    """

    def __init__(
        self,
        model: Optional[Bd3BlockDiffusionModel] = None,
        tokenizer: Optional[Tokenizer] = None,
    ):
        """Initialize the loss function.

        Args:
            model: The model instance
            tokenizer: Tokenizer for processing tokens
        """
        self.model = model
        self.tokenizer = tokenizer
    def _subs_parameterization(self, logits, xt):
        # log prob at the mask index = - infinity
        logits[:, :, self.mask_index] += self.neg_infinity
    
        # Normalize the logits such that x.exp() is
        # a probability distribution over vocab_size.
        logits = logits - torch.logsumexp(logits, dim=-1,
                                      keepdim=True)
    
        # Apply updates directly in the logits matrix.
        # For the logits of the unmasked tokens, set all values
        # to -infinity except for the indices corresponding to
        # the unmasked tokens.
        unmasked_indices = (xt != self.mask_index)
        logits[unmasked_indices] = self.neg_infinity
        logits[unmasked_indices, xt[unmasked_indices]] = 0
        return logits

    def _process_sigma(self, sigma):
        # cause of overfitting for block size 1?
        if self.parameterization == 'ar':
            return None
        assert sigma.ndim == 2
        sigma = sigma.mean(-1).squeeze()
        if sigma.ndim == 0:
            sigma = sigma.unsqueeze(0)
        if not self.time_conditioning:
            sigma = torch.zeros_like(sigma)
        assert sigma.ndim == 1, sigma.shape
        return sigma

    def loss_fn(
        self,
        batch: Bd3BlockDiffusionBatch,
        batch_idx: Optional[int] = None,
        dataloader_idx: Optional[int] = None,
        dataloader_name: Optional[str] = None,
    ) -> Bd3BlockDiffusionLossDict:
        """Compute the causal language modeling loss.

        Args:
            batch: The input batch.
            batch_idx: The batch index.
            dataloader_idx: The dataloader index.
            dataloader_name: The dataloader name.

        Returns:
            Dictionary containing the loss.
        """
        x0 = batch["x0"]
        xt = batch["xt"]
        attention_mask = batch["attention_mask"]
        loss_mask = batch["loss_mask"]
        target_ids = batch["target_ids"]
        loss_scale = batch["loss_scale"]
        sigma = batch["sigma"]

        assert self.model is not None

        # Create position IDs considering padding on both ends
        # attention_mask has 1 for real tokens, 0 for padding
        positions = attention_mask.cumsum(dim=1) - 1
        positions *= attention_mask  # Zero out positions for padding tokens on the right

        # concateantate noisy and clean prompts
        x_input = torch.cat((xt, x0), dim=-1)
        # Get logits from the model
        sigma = self._process_sigma(sigma)
        with torch.amp.autocast("cuda", dtype=torch.float32):
            logits = self.model(x_input, sigma=sigma, attention_mask = attention_mask)
        
        model_output = self._subs_parameterization(logits=logits,
                                      xt=xt)
        
        if torch.isnan(model_output).any():
            print("NaNs found in model_output")
        
        #loss (we will come to this in a bit )
        target_len = target_ids.shape[1]

        model_output = model_output[:, -target_len:, :]  # [1, 12, 27]
        loss_mask = loss_mask[:, -target_len:]    # [1, 12]
        log_p_theta = torch.gather(
            input=model_output,
            dim=-1,
            index=target_ids[:, :, None]).squeeze(-1)
        
        loss = loss_scale * log_p_theta
        nlls = (loss * loss_mask)
        
        token_nll = nlls.sum() / loss_mask.sum()
        return {
            "loss": token_nll,
        }
    def __call__(
          self,
          batch: Bd3BlockDiffusionBatch,
          batch_idx: Optional[int] = None,
          dataloader_idx: Optional[int] = None,
          dataloader_name: Optional[str] = None,
      ) -> Bd3BlockDiffusionLossDict:
          return self.loss_fn(batch, batch_idx, dataloader_idx, dataloader_name)

    def configure(self, pl_module: Harness) -> None:
        """Configure the loss function with the lightning module.
        
        This method is called during setup. Use it for any initialization
        that requires the full lightning module.

        Args:
            pl_module: The lightning module instance
        """
        # TODO: Add any configuration logic here if needed
        # For example:
        # - Set up loss scaling
        # - Initialize auxiliary loss components
        # - Configure metric computation
        
        self.model = pl_module.model
        self.tokenizer = pl_module.tokenizer
        self.parameterization = self.model.config.algo.parameterization
        self.time_conditioning = self.model.config.algo.time_conditioning
        self.mask_index = self.tokenizer.mask_token_id
        self.neg_infinity = -1000000.0
        
