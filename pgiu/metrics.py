"""Quantitative evaluation metrics for synthetic hold-out, measured paint-outs, and full paintings."""

from __future__ import annotations

from typing import Any, Sequence
import numpy as np
from skimage.metrics import structural_similarity

from pgiu.config import SAUNDERSON_K1, SAUNDERSON_K2
from pgiu.io import HyperSpectralCube
from pgiu.physics import km_reflectance


def evaluate_spectral_cube(
    hsi_source: HyperSpectralCube,
    reconstructed_reflectance: np.ndarray,
    height: int,
    width: int,
    chunk_size: int = 128,
    eps: float = 1e-8,
) -> dict[str, float]:
    """Compute MAE, RMSE, per-pixel RMSE, SAM (degrees), and SID across a painting cube."""
    sum_abs = 0.0
    sum_sq = 0.0
    count_vals = 0
    sum_xrmse = 0.0
    count_pixels = 0
    sum_sam = 0.0
    sum_sid = 0.0

    for y1 in range(0, height, chunk_size):
        y2 = min(y1 + chunk_size, height)
        for x1 in range(0, width, chunk_size):
            x2 = min(x1 + chunk_size, width)
            ref = hsi_source.read_block(y1, y2, x1, x2).reshape(-1, hsi_source.hsi_bands)
            pred = np.asarray(reconstructed_reflectance[y1:y2, x1:x2]).reshape(-1, hsi_source.hsi_bands)
            valid = np.all(np.isfinite(ref), axis=1) & np.all(np.isfinite(pred), axis=1)
            ref, pred = ref[valid], pred[valid]
            if ref.shape[0] == 0:
                continue

            diff = pred - ref
            sum_abs += float(np.abs(diff).sum())
            sum_sq += float(np.square(diff).sum())
            count_vals += int(diff.size)
            px_rmse = np.sqrt(np.mean(np.square(diff), axis=1))
            sum_xrmse += float(px_rmse.sum())
            count_pixels += int(px_rmse.size)

            ref_s = np.clip(ref, eps, None)
            pred_s = np.clip(pred, eps, None)
            cos = np.clip(
                np.sum(ref_s * pred_s, axis=1)
                / (np.linalg.norm(ref_s, axis=1) * np.linalg.norm(pred_s, axis=1) + eps),
                -1.0,
                1.0,
            )
            sum_sam += float(np.arccos(cos).sum())
            p = ref_s / (np.sum(ref_s, axis=1, keepdims=True) + eps)
            q = pred_s / (np.sum(pred_s, axis=1, keepdims=True) + eps)
            sum_sid += float(
                (
                    np.sum(p * np.log((p + eps) / (q + eps)), axis=1)
                    + np.sum(q * np.log((q + eps) / (p + eps)), axis=1)
                ).sum()
            )

    return {
        "MAE": float(sum_abs / max(count_vals, 1)),
        "RMSE": float(np.sqrt(sum_sq / max(count_vals, 1))),
        "xRMSE": float(sum_xrmse / max(count_pixels, 1)),
        "SAM_degree": float(np.degrees(sum_sam / max(count_pixels, 1))),
        "SID": float(sum_sid / max(count_pixels, 1)),
    }


def evaluate_rgb_image(original_rgb: np.ndarray, reconstructed_rgb: np.ndarray) -> dict[str, float | None]:
    """Compute sRGB MAE, RMSE, PSNR (dB), and SSIM (7x7 uniform window)."""
    orig = np.clip(np.asarray(original_rgb, dtype=np.float32), 0.0, 1.0)
    recon = np.clip(np.asarray(reconstructed_rgb, dtype=np.float32), 0.0, 1.0)
    diff = recon - orig
    mse = float(np.mean(np.square(diff)))
    return {
        "MAE": float(np.mean(np.abs(diff))),
        "RMSE": float(np.sqrt(mse)),
        "PSNR_dB": float(10.0 * np.log10(1.0 / mse)) if mse > 0 else None,
        "SSIM": float(structural_similarity(orig, recon, channel_axis=-1, data_range=1.0)),
    }


def evaluate_abundance_map(
    abundance_map: np.ndarray,
    pigment_names: Sequence[str],
    height: int,
    width: int,
    chunk_size: int = 128,
) -> dict[str, Any]:
    """Verify simplex constraint adherence and summarize per-pigment mean mass."""
    num_p = len(pigment_names)
    p_sum = np.zeros(num_p, dtype=np.float64)
    p_count = 0
    dev_sum = 0.0
    active_cnt = 0
    total_cnt = 0
    max_dev = 0.0

    for y1 in range(0, height, chunk_size):
        block = np.clip(np.asarray(abundance_map[y1 : min(y1 + chunk_size, height)]), 0.0, 1.0)
        sums = block.sum(axis=2)
        block_dev = np.abs(sums - 1.0)
        dev_sum += float(block_dev.sum())
        max_dev = max(max_dev, float(np.max(block_dev)))
        p_sum += block.sum(axis=(0, 1))
        active_cnt += int(np.sum(block > 0.05))
        total_cnt += int(block.size)
        p_count += int(sums.size)

    return {
        "abundance_sum_MAE_from_1": float(dev_sum / max(p_count, 1)),
        "abundance_sum_max_dev": float(max_dev),
        "active_pigment_ratio_gt_0.05": float(active_cnt / max(total_cnt, 1)),
        "mean_abundance": {
            name: float((p_sum / max(p_count, 1))[i]) for i, name in enumerate(pigment_names)
        },
    }


def evaluate_synthetic_predictions(
    pred: np.ndarray,
    target: np.ndarray,
    clean_spectra: np.ndarray,
    K: np.ndarray,
    S: np.ndarray,
    k1: float = SAUNDERSON_K1,
    k2: float = SAUNDERSON_K2,
    apply_saunderson: bool = True,
    detection_threshold: float = 0.05,
    eps: float = 1e-8,
) -> dict[str, Any]:
    """Compute synthetic hold-out metrics (abundance RMSE/MAE/R2, detection P/R/F1, pure-KM PSNR/SAM)."""
    diff = pred - target
    mae = float(np.mean(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    max_error = float(np.max(np.abs(diff)))

    y_pred_flat = pred.reshape(-1)
    y_true_flat = target.reshape(-1)
    ss_res = np.sum((y_true_flat - y_pred_flat) ** 2)
    ss_tot = np.sum((y_true_flat - np.mean(y_true_flat)) ** 2)
    global_r2 = float(1.0 - ss_res / (ss_tot + 1e-12))

    per_pigment_r2 = []
    for idx in range(target.shape[1]):
        yt = target[:, idx]
        yp = pred[:, idx]
        sr = np.sum((yt - yp) ** 2)
        st = np.sum((yt - np.mean(yt)) ** 2)
        per_pigment_r2.append(float(1.0 - sr / (st + 1e-12)))
    macro_r2 = float(np.mean(per_pigment_r2))

    # Sample-wise channel detection at threshold (0.05)
    pred_bin = pred > detection_threshold
    true_bin = target > detection_threshold
    tp = float(np.sum(pred_bin & true_bin))
    fp = float(np.sum(pred_bin & ~true_bin))
    fn = float(np.sum(~pred_bin & true_bin))
    precision = float(tp / (tp + fp + eps))
    recall = float(tp / (tp + fn + eps))
    f1 = float(2.0 * precision * recall / (precision + recall + eps))

    # Pure-KM reflectance reconstruction against clean ground-truth spectra
    r_pred = km_reflectance(
        pred @ K,
        pred @ S,
        k1=k1,
        k2=k2,
        epsilon=eps,
        apply_saunderson=apply_saunderson,
    )
    spec_mse = float(np.mean(np.square(r_pred - clean_spectra)))
    pure_km_rmse = float(np.sqrt(spec_mse))
    pure_km_psnr = float(10.0 * np.log10(1.0 / spec_mse)) if spec_mse > 1e-12 else 100.0
    pure_km_mae = float(np.mean(np.abs(r_pred - clean_spectra)))

    dot = np.sum(r_pred * clean_spectra, axis=-1)
    norm_p = np.linalg.norm(r_pred, axis=-1)
    norm_t = np.linalg.norm(clean_spectra, axis=-1)
    cos = np.clip(dot / (norm_p * norm_t + eps), -1.0, 1.0)
    pure_km_sam = float(np.mean(np.degrees(np.arccos(cos))))

    return {
        "sample_count": int(pred.shape[0]),
        "abundance_mae": mae,
        "abundance_rmse": rmse,
        "abundance_global_r2": global_r2,
        "abundance_macro_r2": macro_r2,
        "abundance_max_error": max_error,
        "detection_threshold": float(detection_threshold),
        "detection_precision": precision,
        "detection_recall": recall,
        "detection_f1": f1,
        "pure_km_spectral_psnr_db": pure_km_psnr,
        "pure_km_spectral_sam_deg": pure_km_sam,
        "pure_km_spectral_rmse": pure_km_rmse,
        "pure_km_spectral_mae": pure_km_mae,
        "per_pigment_mae": np.mean(np.abs(diff), axis=0).tolist(),
        "per_pigment_rmse": np.sqrt(np.mean(diff ** 2, axis=0)).tolist(),
        "per_pigment_r2": per_pigment_r2,
    }


def evaluate_paintout_predictions(
    pred: np.ndarray,
    truth: np.ndarray,
    records: list[dict[str, Any]],
    pigment_names: Sequence[str],
    report_threshold: float = 0.02,
) -> dict[str, Any]:
    """Evaluate abundance errors on binary white-mixture paint-out samples of known formulation."""
    white_mae: list[float] = []
    pigment_mae: list[float] = []
    pair_rmse: list[float] = []
    top1_hits: list[bool] = []
    reported: list[bool] = []

    for k, rec in enumerate(records):
        p = list(pigment_names).index(rec["pigment_name"])
        a0, ap = float(pred[k, 0]), float(pred[k, p])
        t0, tp = float(truth[k, 0]), float(truth[k, p])
        white_mae.append(abs(a0 - t0))
        pigment_mae.append(abs(ap - tp))
        pair_rmse.append(float(np.sqrt(((a0 - t0) ** 2 + (ap - tp) ** 2) / 2.0)))

        rest = pred[k].copy()
        rest[0] = -1.0
        top1_hits.append(int(rest.argmax()) == p)
        reported.append(ap >= report_threshold)

    return {
        "sample_count": len(records),
        "white_MAE": float(np.mean(white_mae)),
        "pigment_MAE": float(np.mean(pigment_mae)),
        "pair_RMSE": float(np.mean(pair_rmse)),
        "top1_acc": float(np.mean(top1_hits)),
        "report_rate": float(np.mean(reported)),
        "pred_white_mean": float(pred[:, 0].mean()),
        "true_white_mean": float(truth[:, 0].mean()),
    }
