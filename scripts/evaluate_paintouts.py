"""Evaluate PGIU (Stages 1-3, no spatial neighborhood) on 111 measured white-mixture paint-outs."""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pgiu.color import SpectralColorConverter
from pgiu.config import PGIUConfig, PIGMENT_NAMES, resolve_project_paths
from pgiu.inventory import SetPriorSelector
from pgiu.inversion import PhysicsGuidedInverter
from pgiu.io import load_prior_checkpoint, resolve_ks_files
from pgiu.metrics import evaluate_paintout_predictions
from pgiu.physics import KMForwardModel, repair_invalid_ks
from pgiu.pipeline import PriorPredictor
from pgiu.utils import save_json, select_device


def load_white_mixture_paintouts(
    paintouts_dir: Path,
    pigment_names: tuple[str, ...],
) -> tuple[list[dict], np.ndarray, np.ndarray, np.ndarray]:
    """Load unique white-background binary mixtures sliced to 28 bands (430-700 nm)."""
    spectra = np.load(paintouts_dir / "spectra.npy").astype(np.float32)
    wl = np.load(paintouts_dir / "wavelengths.npy").astype(np.float32)
    with (paintouts_dir / "metadata.csv").open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))

    band_idx = [i for i, w in enumerate(wl) if 430.0 - 1e-3 <= float(w) <= 700.0 + 1e-3]
    wl28 = wl[band_idx]

    selected: list[dict] = []
    seen_keys: set[str] = set()
    for row in rows:
        if row.get("background") != "white":
            continue
        ratio_str = row.get("ratio") or row.get("ratio_raw") or row.get("ratio_pigment_to_white")
        if ratio_str is None:
            continue
        rho = float(ratio_str)
        if not (0.0 < rho < 1.0):
            continue
        pname = row.get("pigment_name") or row.get("name")
        if pname not in pigment_names:
            continue
        dedup_key = row.get("raw_name") or f"{pname}_{rho:.6f}"
        if dedup_key in seen_keys:
            continue
        seen_keys.add(dedup_key)
        selected.append({
            "sample_id": int(row["sample_id"]),
            "raw_name": dedup_key,
            "pigment_name": pname,
            "ratio": rho,
        })

    spectra_28 = np.stack([spectra[rec["sample_id"] - 1][band_idx] for rec in selected]).astype(np.float32)
    truth = np.zeros((len(selected), len(pigment_names)), dtype=np.float32)
    for k, rec in enumerate(selected):
        pid = pigment_names.index(rec["pigment_name"])
        rho = rec["ratio"]
        truth[k, 0] = 1.0 - rho
        truth[k, pid] += rho

    return selected, spectra_28, truth, wl28


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate PGIU on known-formulation white-mixture paint-outs.")
    parser.add_argument("--config", default=str(REPO_ROOT / "configs" / "rit_acrylic.json"))
    parser.add_argument("--data-dir", default=None, help="Root data directory (default: data/ or PGIU_DATA_DIR)")
    parser.add_argument("--paintouts-dir", default=None, help="Directory with measured paint-outs (default: <data-dir>/measured_paintouts)")
    parser.add_argument("--checkpoint-dir", default=None, help="Checkpoint directory (default: checkpoints/)")
    parser.add_argument("--output-dir", default=None, help="Output directory (default: outputs/paintouts_eval)")
    parser.add_argument("--device", default="auto", help="Execution device: auto, cpu, or cuda")
    args = parser.parse_args()

    cfg = PGIUConfig.from_json(args.config)
    paths = resolve_project_paths(
        data_dir=args.data_dir,
        checkpoint_dir=args.checkpoint_dir,
        output_dir=args.output_dir or (REPO_ROOT / "outputs" / "paintouts_eval"),
    )
    paths.output_dir.mkdir(parents=True, exist_ok=True)
    paintouts_dir = Path(args.paintouts_dir) if args.paintouts_dir else (paths.data_dir / "measured_paintouts")
    device = select_device(args.device)

    records, Y, truth, wl28 = load_white_mixture_paintouts(paintouts_dir, PIGMENT_NAMES)
    print(f"Loaded {len(records)} unique white-mixture paint-outs across {Y.shape[1]} bands ({wl28[0]:.0f}-{wl28[-1]:.0f} nm).")

    k_file, s_file, wl_file = resolve_ks_files(paths.data_dir)
    K = np.load(k_file).astype(np.float32)
    S = np.load(s_file).astype(np.float32)
    wl_lib = np.load(wl_file).astype(np.float64)
    K, S = repair_invalid_ks(K, S, wl_lib)

    model, mean, std, rgb_mean, rgb_std, _ = load_prior_checkpoint(
        paths.checkpoint_dir,
        device,
        model_config=cfg.model,
        swt_config=cfg.swt,
    )
    predictor = PriorPredictor(
        model=model,
        mean=mean,
        std=std,
        rgb_mean=rgb_mean,
        rgb_std=rgb_std,
        hsi_bands=cfg.dataset.hsi_bands,
        rgb_channels=cfg.dataset.rgb_channels,
        num_pigments=cfg.dataset.num_pigments,
        pixel_batch_size=cfg.inference.pixel_batch_size,
        use_amp=cfg.inference.use_amp,
        device=device,
    )
    converter = SpectralColorConverter(cfg.physics)
    km_fwd = KMForwardModel(K, S, wl_lib, physics_config=cfg.physics).to(device)
    inverter = PhysicsGuidedInverter(
        km_fwd,
        device,
        top_k=cfg.inference.inversion_top_k,
        num_iterations=cfg.inference.inversion_iterations,
        lr=cfg.inference.inversion_lr,
        lambda_hsi=cfg.inference.inversion_lambda_hsi,
        lambda_reg=cfg.inference.inversion_lambda_reg,
        lambda_alpha=cfg.inference.inversion_lambda_alpha,
    )
    selector = SetPriorSelector(
        PIGMENT_NAMES,
        K,
        S,
        k1=cfg.physics.saunderson_k1,
        k2=cfg.physics.saunderson_k2,
        min_mass=cfg.inference.set_prior_min_mass,
        degenerate_tol=cfg.inference.set_prior_degenerate_tol,
        white_merge=cfg.inference.set_prior_white_merge,
        degenerate_merge=cfg.inference.set_prior_degenerate_merge,
        apply_saunderson=cfg.physics.apply_saunderson,
    )

    rgb_targets = converter.convert(Y, wl28)
    pred = np.zeros_like(truth)
    t0 = time.time()

    for k in range(len(records)):
        hsi = Y[k].reshape(1, 1, cfg.dataset.hsi_bands)
        rgb = rgb_targets[k].reshape(1, 1, 3)
        a_prior = predictor.predict_block(hsi, rgb)
        kept, assign, _ = selector.select(a_prior)
        ap = np.zeros(cfg.dataset.num_pigments, dtype=np.float32)
        for idx in kept:
            ap[idx] = float(a_prior[0, 0][assign == idx].sum())
        if ap.sum() <= 0.0:
            ap = a_prior[0, 0].copy()
        ap /= ap.sum()
        mask = (ap > 0).astype(np.float32)
        a_inv, _ = inverter.invert_block(
            ap.reshape(1, 1, cfg.dataset.num_pigments),
            rgb,
            hsi,
            target_space="srgb",
            allowed_mask=mask,
            lambda_set=0.0,
        )
        pred[k] = a_inv.reshape(cfg.dataset.num_pigments)

    elapsed = time.time() - t0
    metrics = evaluate_paintout_predictions(pred, truth, records, PIGMENT_NAMES)
    metrics["elapsed_sec"] = float(elapsed)

    save_json(paths.output_dir / "paintouts_summary.json", metrics)
    with (paths.output_dir / "paintouts_per_sample.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["raw_name", "pigment", "ratio", "true_white", "pred_white", "true_pigment", "pred_pigment"])
        for k, rec in enumerate(records):
            pid = PIGMENT_NAMES.index(rec["pigment_name"])
            writer.writerow([
                rec["raw_name"],
                rec["pigment_name"],
                rec["ratio"],
                float(truth[k, 0]),
                float(pred[k, 0]),
                float(truth[k, pid]),
                float(pred[k, pid]),
            ])

    print(f"Known-formulation paint-out results (n={metrics['sample_count']}, elapsed={elapsed:.1f}s):")
    print(f"  Binary RMSE        : {metrics['pair_RMSE']:.4f}")
    print(f"  White MAE          : {metrics['white_MAE']:.4f}")
    print(f"  Target pigment MAE : {metrics['pigment_MAE']:.4f}")
    print(f"  Main-pigment Top-1 : {metrics['top1_acc'] * 100:.1f}%")
    print(f"  Report rate (>=2%) : {metrics['report_rate'] * 100:.1f}%")
    print(f"Saved report to {paths.output_dir / 'paintouts_summary.json'}")


if __name__ == "__main__":
    main()
