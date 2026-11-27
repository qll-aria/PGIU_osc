"""Stage 2: Physical feasibility projection for per-pixel sparse channel support."""

from __future__ import annotations

import numpy as np

from pgiu.config import SAUNDERSON_K1, SAUNDERSON_K2
from pgiu.physics import km_reflectance


def project_abundance(
    abundance: np.ndarray,
    K: np.ndarray,
    S: np.ndarray,
    abs_threshold: float = 0.05,
    rel_threshold: float = 0.15,
    spectral_impact_threshold: float = 0.01,
    renormalize: bool = True,
    k1: float = SAUNDERSON_K1,
    k2: float = SAUNDERSON_K2,
    apply_saunderson: bool = True,
    epsilon: float = 1e-8,
) -> np.ndarray:
    """Prune minor channels in ascending order only when all three feasibility criteria hold.

    A channel is zeroed out only if:
    1) its abundance is below `abs_threshold`,
    2) its ratio to the pixel's dominant pigment abundance is below `rel_threshold`, and
    3) removing it and renormalizing changes the KM reflectance by <= `spectral_impact_threshold` (rel. RMSE).
    """
    projected = np.asarray(abundance, dtype=np.float32).copy()
    k_mat = np.asarray(K, dtype=np.float32)
    s_mat = np.asarray(S, dtype=np.float32)

    k_mix = np.einsum("hwk,kb->hwb", projected, k_mat, optimize=True)
    s_mix = np.einsum("hwk,kb->hwb", projected, s_mat, optimize=True)
    curr_r = km_reflectance(
        k_mix,
        s_mix,
        k1=k1,
        k2=k2,
        epsilon=epsilon,
        apply_saunderson=apply_saunderson,
    )
    sorted_indices = np.argsort(projected, axis=-1)

    for rank in range(projected.shape[-1] - 1):
        pidx = sorted_indices[..., rank]
        p_abun = np.take_along_axis(projected, pidx[..., None], axis=-1)[..., 0]
        max_a = np.max(projected, axis=-1)
        candidate = (p_abun < abs_threshold) & (
            (p_abun / np.maximum(max_a, 1e-8)) < rel_threshold
        )
        if not np.any(candidate):
            break

        rem = np.maximum(1.0 - p_abun, 1e-8)[..., None] if renormalize else 1.0
        k_cand = (k_mix - p_abun[..., None] * k_mat[pidx]) / rem
        s_cand = (s_mix - p_abun[..., None] * s_mat[pidx]) / rem
        cand_r = km_reflectance(
            k_cand,
            s_cand,
            k1=k1,
            k2=k2,
            epsilon=epsilon,
            apply_saunderson=apply_saunderson,
        )
        impact = np.sqrt(np.mean(np.square(cand_r - curr_r), axis=-1)) / np.sqrt(
            np.mean(np.square(curr_r), axis=-1) + 1e-8
        )
        accept = candidate & (impact <= spectral_impact_threshold)

        if np.any(accept):
            old = np.take_along_axis(projected, pidx[..., None], axis=-1)[..., 0]
            np.put_along_axis(
                projected,
                pidx[..., None],
                np.where(accept, 0.0, old)[..., None],
                axis=-1,
            )
            if renormalize:
                projected[accept] /= np.maximum(1.0 - p_abun[accept, None], 1e-8)
            k_mix = np.where(accept[..., None], k_cand, k_mix)
            s_mix = np.where(accept[..., None], s_cand, s_mix)
            curr_r = np.where(accept[..., None], cand_r, curr_r)

    return projected
