# Bd3BlockDiffusion - External Language Model for XLM

This is an external language model implementation for the XLM framework.

## Structure

- `bd3_block_diffusion/` - Python package containing the model implementation
- `configs/` - Hydra configuration files for the model
- `setup.py` - Package installation script

## Implementation Status

This is a scaffolded implementation. You need to complete the following:

### Required Implementations

1. **Model Architecture** (`bd3_block_diffusion/model_bd3_block_diffusion.py`):
   - [ ] Implement the neural network architecture in `RotaryTransformerBd3BlockDiffusionModel.forward()`
   - [ ] Add any custom layers or components your model needs
   - [ ] Configure model parameters in the `__init__` method

2. **Loss Function** (`bd3_block_diffusion/loss_bd3_block_diffusion.py`):
   - [ ] Implement loss computation in `Bd3BlockDiffusionLoss.loss_fn()`
   - [ ] Add any additional metrics you want to track
   - [ ] Configure loss-specific parameters

3. **Predictor** (`bd3_block_diffusion/predictor_bd3_block_diffusion.py`):
   - [ ] Implement generation logic in `Bd3BlockDiffusionPredictor.predict()`
   - [ ] Implement sampling methods (`_sample_top_k`, `_sample_top_p`)
   - [ ] Add stopping criteria and post-processing

4. **Data Module** (`bd3_block_diffusion/datamodule_bd3_block_diffusion.py`):
   - [ ] Implement data preprocessing in `DefaultBd3BlockDiffusionCollator.__call__()`
   - [ ] Implement seq2seq preprocessing in `Bd3BlockDiffusionSeq2SeqCollator.__call__()`
   - [ ] Add any task-specific data transformations

5. **Metrics** (`bd3_block_diffusion/metrics_bd3_block_diffusion.py`):
   - [ ] Customize metric update functions for your model
   - [ ] Add any model-specific metrics

6. **Configuration** (`configs/`):
   - [ ] Adjust model parameters in `configs/model/bd3_block_diffusion.yaml`
   - [ ] Configure training settings in `configs/experiment/bd3_block_diffusion_debug.yaml`
   - [ ] Create datamodule configs if needed

## Usage

1. **Add to XLM models list**:
   Add to `xlm_models.json`:
   ```json
   {
     "bd3_block_diffusion": "bd3_block_diffusion"
   }
   ```

2. **Install in development mode**:
   ```bash
   pip install -e .
   ```

3. **Run a debug training**:
   ```bash
   xlm job_type=train \
     job_name=bd3_block_diffusion_debug \
     experiment=bd3_block_diffusion_debug \
     debug=overfit
   ```

## Development Tips

- Start with the model architecture - this is the core component
- Test each component independently before integration
- Use the debug configs for fast iteration
- Check the XLM documentation for examples from existing models (ARLM, ILM, MLM)
- Add print statements and logging to understand data flow

## Configuration

The model can be configured through Hydra configs:

- `model=bd3_block_diffusion` - Use this model architecture
- `model_type=bd3_block_diffusion` - Use this model's loss/predictor/metrics
- `experiment=bd3_block_diffusion_debug` - Use the debug experiment configuration

## File Structure

```
bd3_block_diffusion/
├── bd3_block_diffusion/           # Python package
│   ├── __init__.py                   # Package exports
│   ├── types_bd3_block_diffusion.py              # Type definitions
│   ├── model_bd3_block_diffusion.py              # Neural network architecture
│   ├── loss_bd3_block_diffusion.py               # Loss function
│   ├── predictor_bd3_block_diffusion.py          # Inference logic
│   ├── datamodule_bd3_block_diffusion.py         # Data preprocessing
│   └── metrics_bd3_block_diffusion.py            # Metrics computation
├── configs/                 # Hydra configurations
│   ├── model/
│   ├── model_type/
│   ├── collator/
│   └── experiment/
├── setup.py                 # Package installation
└── README.md               # This file
```

## Next Steps

1. Implement the model architecture based on your research
2. Test with a simple dataset using the debug configuration
3. Iterate on the loss function and training settings
4. Add custom metrics and evaluation logic
5. Scale up to full datasets and experiments

Good luck with your model development!
