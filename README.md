# FM-FECG: An Observation-Informed Flow Matching Framework for Non-Invasive Fetal ECG Extraction

## Project layout
- `main.py`: cross-validation entrypoint with optional training.
- `flow_matching.py` / `flow_util.py`: training loop, checkpointing, and inference pipeline.
- `model.py` and `conv1d_components.py`: 1D conditional model.
- `utils/`: dataset preparation, metrics, and general utilities.
- `conf/config.py`: data/result paths and shared settings.

## Usage
- Train then evaluate all folds: `python main.py --train --device cuda`
- Evaluate with existing checkpoints: `python main.py --device cuda`

