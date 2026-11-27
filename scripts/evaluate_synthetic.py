"""Evaluate the prior encoding network on the combination-exclusive synthetic hold-out test set."""

from __future__ import annotations

import argparse
import contextlib
import sys
from pathlib import Path
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pgiu.config import PGIUConfig, PIGMENT_NAMES, resolve_project_paths
from pgiu.dataset import DatasetManager
from pgiu.io import load_prior_checkpoint, resolve_ks_files
from pgiu.metrics import evaluate_synthetic_predictions
from pgiu.utils import save_json, select_device


@torch.no_grad()
def predict_loader(
    model,
    loader,
    mean_t: torch.Tensor,
    std_t: torch.Tensor,
    rgb_mean_t: torch.Tensor,
    rgb_std_t: torch.Tensor,
    device: torch.device,
    use_amp: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    preds: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    clean_specs: list[np.ndarray] = []
    ctx = torch.amp.autocast(device_type="cuda", enabled=True) if (use_amp and device.type == "cuda") else contextlib.nullcontext()

    for batch_x_raw, batch_x_clean, batch_rgb_raw, batch_y in loader:
        bx = (batch_x_raw.to(device) - mean_t) / std_t
        br = (batch_rgb_raw.to(device) - rgb_mean_t) / rgb_std_t
        with ctx:
            pred = model(bx, br)
        preds.append(pred.float().cpu().numpy())
        targets.append(batch_y.numpy())
        clean_specs.append(batch_x_clean.numpy())

    return (
        np.concatenate(preds, axis=0).astype(np.float32),
        np.concatenate(targets, axis=0).astype(np.float32),
        np.concatenate(clean_specs, axis=0).astype(np.float32),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate PGIU prior network on the synthetic hold-out split.")
    parser.add_argument("--config", default=str(REPO_ROOT / "configs" / "rit_acrylic.json"))
    parser.add_argument("--data-dir", default=None, help="Root data directory (default: data/ or PGIU_DATA_DIR)")
    parser.add_argument("--checkpoint-dir", default=None, help="Checkpoint directory (default: checkpoints/)")
    parser.add_argument("--output-dir", default=None, help="Output directory (default: outputs/synthetic_eval)")
    parser.add_argument("--device", default="auto", help="Execution device: auto, cpu, or cuda")
    parser.add_argument("--save-predictions", action="store_true", help="Save test_predictions.npy and test_targets.npy")
    args = parser.parse_args()

    cfg = PGIUConfig.from_json(args.config)
    paths = resolve_project_paths(
        data_dir=args.data_dir,
        checkpoint_dir=args.checkpoint_dir,
        output_dir=args.output_dir or (REPO_ROOT / "outputs" / "synthetic_eval"),
    )
    paths.output_dir.mkdir(parents=True, exist_ok=True)
    device = select_device(args.device)

    k_file, s_file, _ = resolve_ks_files(paths.data_dir)
    test_idx_file = paths.checkpoint_dir / "test_indices.npy"
    if not test_idx_file.exists():
        raise FileNotFoundError(f"Missing test split indices: {test_idx_file}")

    test_idx = np.load(test_idx_file)
    train_idx = np.load(paths.checkpoint_dir / "train_indices.npy") if (paths.checkpoint_dir / "train_indices.npy").exists() else test_idx[:1]
    val_idx = np.load(paths.checkpoint_dir / "val_indices.npy") if (paths.checkpoint_dir / "val_indices.npy").exists() else test_idx[:1]

    dm = DatasetManager(paths.data_dir / "synthetic_database", cfg.dataset, device, k_file=k_file, s_file=s_file)
    dm.check_files()
    _, _, test_loader = dm.create_loaders(train_idx, val_idx, test_idx)

    model, mean, std, rgb_mean, rgb_std, ckpt = load_prior_checkpoint(
        paths.checkpoint_dir,
        device,
        model_config=cfg.model,
        swt_config=cfg.swt,
    )

    pred, target, clean_spectra = predict_loader(
        model,
        test_loader,
        torch.tensor(mean, dtype=torch.float32, device=device),
        torch.tensor(std, dtype=torch.float32, device=device),
        torch.tensor(rgb_mean, dtype=torch.float32, device=device),
        torch.tensor(rgb_std, dtype=torch.float32, device=device),
        device,
        use_amp=cfg.training.use_amp,
    )

    K = np.load(k_file).astype(np.float32)
    S = np.load(s_file).astype(np.float32)
    metrics = evaluate_synthetic_predictions(
        pred,
        target,
        clean_spectra,
        K,
        S,
        k1=cfg.physics.saunderson_k1,
        k2=cfg.physics.saunderson_k2,
        apply_saunderson=cfg.physics.apply_saunderson,
    )
    metrics["checkpoint_epoch"] = ckpt.get("epoch", "unknown")
    metrics["best_val_loss"] = ckpt.get("val_loss", "unknown")
    metrics["split_strategy"] = "combination_level"
    metrics["pigment_names"] = list(PIGMENT_NAMES)

    save_json(paths.output_dir / "synthetic_eval.json", metrics)
    if args.save_predictions:
        np.save(paths.output_dir / "test_predictions.npy", pred)
        np.save(paths.output_dir / "test_targets.npy", target)

    print(f"Synthetic hold-out evaluation (n={metrics['sample_count']:,}):")
    print(f"  Abundance RMSE     : {metrics['abundance_rmse']:.6f}")
    print(f"  Abundance MAE      : {metrics['abundance_mae']:.6f}")
    print(f"  Abundance Macro-R2 : {metrics['abundance_macro_r2']:.6f}")
    print(f"  Abundance Global R2: {metrics['abundance_global_r2']:.6f}")
    print(f"  Detection (0.05)   : P={metrics['detection_precision']:.4f}, R={metrics['detection_recall']:.4f}, F1={metrics['detection_f1']:.4f}")
    print(f"  Pure-KM Reflectance: PSNR={metrics['pure_km_spectral_psnr_db']:.2f} dB, SAM={metrics['pure_km_spectral_sam_deg']:.2f} deg, RMSE={metrics['pure_km_spectral_rmse']:.6f}")
    print(f"Saved report to {paths.output_dir / 'synthetic_eval.json'}")


if __name__ == "__main__":
    main()
