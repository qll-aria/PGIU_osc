"""Run PGIU full-frame unmixing and evaluation on one or more real RIT paintings."""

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

from pgiu.config import PGIUConfig, resolve_project_paths
from pgiu.inventory import load_gt_inventory
from pgiu.pipeline import PGIUPipeline
from pgiu.utils import save_json, select_device


def main() -> None:
    parser = argparse.ArgumentParser(description="Run PGIU integrated unmixing on real RIT paintings.")
    parser.add_argument("--config", default=str(REPO_ROOT / "configs" / "rit_acrylic.json"))
    parser.add_argument("--data-dir", default=None, help="Root data directory (default: data/ or PGIU_DATA_DIR)")
    parser.add_argument("--paintings-dir", default=None, help="Directory of painting folders (default: <data-dir>/paintings)")
    parser.add_argument("--checkpoint-dir", default=None, help="Checkpoint directory (default: checkpoints/)")
    parser.add_argument("--output-dir", default=None, help="Output directory (default: outputs/paintings)")
    parser.add_argument("--paintings", nargs="*", default=None, help="Painting IDs (default: all 7 RIT paintings)")
    parser.add_argument("--gt-inventory", default=None, help="Optional JSON with official primary pigments for P/R/F1")
    parser.add_argument("--no-set-prior", action="store_true", help="Disable painting-scale set prior reporting")
    parser.add_argument("--lambda-set", type=float, default=None, help="Override out-of-set soft penalty coefficient")
    parser.add_argument("--hard-mask", action="store_true", help="Zero out-of-set channels during inversion")
    parser.add_argument("--min-mass", type=float, default=None, help="Override area-weighted reporting threshold")
    parser.add_argument("--no-maps", action="store_true", help="Skip saving PNG abundance and comparison images")
    parser.add_argument("--no-arrays", action="store_true", help="Skip saving float16 abundance_map.npy / alpha_map.npy")
    parser.add_argument("--device", default="auto", help="Execution device: auto, cpu, or cuda")
    args = parser.parse_args()

    cfg = PGIUConfig.from_json(args.config)
    if args.no_set_prior:
        cfg.inference.set_prior_enabled = False
    if args.lambda_set is not None:
        cfg.inference.set_prior_lambda = args.lambda_set
    if args.hard_mask:
        cfg.inference.set_prior_hard_mask = True
    if args.min_mass is not None:
        cfg.inference.set_prior_min_mass = args.min_mass
    if args.no_maps:
        cfg.inference.output_abundance_maps = False
        cfg.inference.output_reconstructed_rgb = False
        cfg.inference.output_comparison = False
    if args.no_arrays:
        cfg.inference.save_arrays = False

    paths = resolve_project_paths(
        data_dir=args.data_dir,
        checkpoint_dir=args.checkpoint_dir,
        output_dir=args.output_dir or (REPO_ROOT / "outputs" / "paintings"),
        paintings_dir=args.paintings_dir,
    )
    paths.output_dir.mkdir(parents=True, exist_ok=True)
    device = select_device(args.device)

    gt_map = load_gt_inventory(args.gt_inventory) if args.gt_inventory else {}
    target_paintings = args.paintings if args.paintings else list(cfg.paintings)

    pipeline = PGIUPipeline(cfg, device)
    summaries: list[dict] = []

    for pid in target_paintings:
        t0 = time.time()
        print(f"\n{'=' * 72}\n>>> {pid} | device={device}\n{'=' * 72}")
        summary = pipeline.run_painting(
            painting_id=pid,
            data_dir=paths.data_dir,
            paintings_dir=paths.paintings_dir,
            checkpoint_dir=paths.checkpoint_dir,
            output_dir=paths.output_dir,
            truth_pigments=gt_map.get(pid),
        )
        summary["elapsed_sec"] = float(time.time() - t0)
        summaries.append(summary)

    macro = {
        "painting_count": len(summaries),
        "paintings": [s["painting"] for s in summaries],
        "pure_km": {
            "PSNR_dB": float(np.mean([s["final"]["pure_km"]["rgb"]["PSNR_dB"] for s in summaries])),
            "SSIM": float(np.mean([s["final"]["pure_km"]["rgb"]["SSIM"] for s in summaries])),
            "SAM_degree": float(np.mean([s["final"]["pure_km"]["spectral"]["SAM_degree"] for s in summaries])),
            "MAE": float(np.mean([s["final"]["pure_km"]["spectral"]["MAE"] for s in summaries])),
        },
        "per_painting": [
            {
                "painting": s["painting"],
                "psnr_db": s["final"]["pure_km"]["rgb"]["PSNR_dB"],
                "ssim": s["final"]["pure_km"]["rgb"]["SSIM"],
                "sam_deg": s["final"]["pure_km"]["spectral"]["SAM_degree"],
                "spectral_mae": s["final"]["pure_km"]["spectral"]["MAE"],
                "reported_count": len(s["inventory"]["kept"]) if s.get("inventory") else None,
                "precision": s.get("inventory_metrics", {}).get("precision"),
                "recall": s.get("inventory_metrics", {}).get("recall"),
                "f1": s.get("inventory_metrics", {}).get("f1"),
                "elapsed_sec": s["elapsed_sec"],
            }
            for s in summaries
        ],
    }

    if all("inventory_metrics" in s for s in summaries):
        macro["inventory"] = {
            "precision_lower_bound": float(np.mean([s["inventory_metrics"]["precision"] for s in summaries])),
            "recall": float(np.mean([s["inventory_metrics"]["recall"] for s in summaries])),
            "f1": float(np.mean([s["inventory_metrics"]["f1"] for s in summaries])),
        }

    save_json(paths.output_dir / "macro_summary.json", macro)
    with (paths.output_dir / "per_painting_summary.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["painting", "psnr_db", "ssim", "sam_deg", "spectral_mae", "reported_count", "precision", "recall", "f1", "elapsed_sec"],
        )
        writer.writeheader()
        writer.writerows(macro["per_painting"])

    print(f"\nMacro mean over {len(summaries)} painting(s) [pure-KM track]:")
    print(f"  PSNR : {macro['pure_km']['PSNR_dB']:.2f} dB")
    print(f"  SSIM : {macro['pure_km']['SSIM']:.4f}")
    print(f"  SAM  : {macro['pure_km']['SAM_degree']:.2f} deg")
    print(f"  MAE  : {macro['pure_km']['MAE']:.4f}")
    if "inventory" in macro:
        inv = macro["inventory"]
        print(f"  List : P(lower bound)={inv['precision_lower_bound']:.3f} | R={inv['recall']:.3f} | F1={inv['f1']:.3f}")


if __name__ == "__main__":
    main()
