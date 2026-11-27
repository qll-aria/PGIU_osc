# Checkpoints Directory Layout

Training via `scripts/train.py` writes the prior encoding network weights, combination-exclusive split indices, and training-set normalization statistics to `checkpoints/` (or the path specified by `--checkpoint-dir` / `PGIU_CHECKPOINT_DIR`):

```text
checkpoints/
├── best_model.pt               # Best validation checkpoint (141,723 parameters)
├── last_model.pt               # Final epoch checkpoint
├── training_config.json        # Full training configuration snapshot
├── training_history.json       # Epoch-wise training and validation losses
├── input_mean.npy              # Per-band spectral mean (28,) from training split
├── input_std.npy               # Per-band spectral std (28,) from training split
├── input_rgb_mean.npy          # Linear RGB mean (3,) from training split
├── input_rgb_std.npy           # Linear RGB std (3,) from training split
├── train_indices.npy           # Combination-exclusive training indices
├── val_indices.npy             # Combination-exclusive validation indices
├── test_indices.npy            # Combination-exclusive hold-out indices (20,115 samples)
└── combination_split.json      # Pigment-combination split manifest
```

Only `best_model.pt` and the four `input_*.npy` files are required for inference (`scripts/infer_painting.py`, `scripts/evaluate_paintouts.py`). Synthetic hold-out evaluation (`scripts/evaluate_synthetic.py`) additionally reads `test_indices.npy`.
