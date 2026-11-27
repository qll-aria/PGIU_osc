"""Verify strict checkpoint compatibility and numerical equivalence against a reference checkout."""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pgiu.config import PGIUConfig
from pgiu.io import load_prior_checkpoint, resolve_ks_files
from pgiu.physics import KMForwardModel


def load_module_from_path(module_name: str, file_path: Path):
    spec = importlib.util.spec_from_file_location(module_name, str(file_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load {file_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify PGIU equivalence with a reference codebase.")
    parser.add_argument("--ref-code-dir", required=True, help="Path to reference RIT code/ directory")
    parser.add_argument("--checkpoint-dir", required=True, help="Path to trained RIT checkpoint directory")
    parser.add_argument("--data-dir", required=True, help="Path to RIT database directory")
    parser.add_argument("--config", default=str(REPO_ROOT / "configs" / "rit_acrylic.json"))
    parser.add_argument("--tol", type=float, default=1e-6, help="Maximum allowed absolute difference")
    args = parser.parse_args()

    ref_dir = Path(args.ref_code_dir)
    ckpt_dir = Path(args.checkpoint_dir)
    data_dir = Path(args.data_dir)
    cfg = PGIUConfig.from_json(args.config)
    device = torch.device("cpu")

    # 1. Load standalone PGIU prior model & physics forward model
    new_model, mean, std, rgb_mean, rgb_std, ckpt = load_prior_checkpoint(
        ckpt_dir, device, model_config=cfg.model, swt_config=cfg.swt
    )
    param_info = new_model.count_parameters()
    print(f"[1] PGIU parameter count: {param_info['total']:,}")
    if param_info["total"] != 141723:
        raise AssertionError(f"Expected 141723 parameters, got {param_info['total']}")

    k_file, s_file, wl_file = resolve_ks_files(data_dir)
    new_km = KMForwardModel.from_files(k_file, s_file, wl_file, physics_config=cfg.physics).to(device)

    # 2. Load reference model & forward model in isolated module namespace
    sys.path.insert(0, str(ref_dir))
    ref_cfg_mod = load_module_from_path("ref_config", ref_dir / "config.py")
    ref_model_mod = load_module_from_path("ref_model", ref_dir / "model.py")
    sys.modules["config"] = ref_cfg_mod
    ref_fwd_mod = load_module_from_path("ref_forward_model", ref_dir / "forward_model.py")

    ref_model = ref_model_mod.SpectralUnmixingNet(ref_cfg_mod.ModelConfig(), ref_cfg_mod.SWTConfig()).to(device)
    ref_model.load_state_dict(ckpt["model_state_dict"], strict=True)
    ref_model.eval()

    ref_pc = ref_cfg_mod.PathConfig()
    ref_km = ref_fwd_mod.KMForwardModel(
        k_file,
        s_file,
        cfg.dataset.num_pigments,
        cfg.dataset.hsi_bands,
        wl_file,
        ref_pc.cie_file,
        ref_pc.illuminant_file,
    ).to(device)

    # 3. Compare prior network forward pass & KM + CIE RGB outputs on deterministic inputs
    rng = np.random.default_rng(20261127)
    x_hsi = torch.tensor(rng.normal(size=(64, cfg.dataset.hsi_bands)).astype(np.float32), device=device)
    x_rgb = torch.tensor(rng.normal(size=(64, 3)).astype(np.float32), device=device)

    with torch.no_grad():
        pred_new = new_model(x_hsi, x_rgb)
        pred_ref = ref_model(x_hsi, x_rgb)
        max_prior_diff = float(torch.max(torch.abs(pred_new - pred_ref)).item())

        spec_new = new_km(pred_new)
        spec_ref = ref_km(pred_ref)
        max_spec_diff = float(torch.max(torch.abs(spec_new - spec_ref)).item())

        rgb_new = new_km.spectrum_to_rgb(spec_new, return_unclamped=True)
        rgb_ref = ref_km.spectrum_to_rgb(spec_ref, return_unclamped=True)
        max_rgb_diff = float(torch.max(torch.abs(rgb_new - rgb_ref)).item())

    print(f"[2] Prior network max abs diff : {max_prior_diff:.3e}")
    print(f"[3] KM reflectance max abs diff: {max_spec_diff:.3e}")
    print(f"[4] Linear RGB max abs diff    : {max_rgb_diff:.3e}")

    for label, val in [("prior", max_prior_diff), ("km_spec", max_spec_diff), ("km_rgb", max_rgb_diff)]:
        if val > args.tol:
            raise AssertionError(f"{label} diff {val} exceeded tolerance {args.tol}")

    print("Equivalence verification PASSED.")


if __name__ == "__main__":
    main()
