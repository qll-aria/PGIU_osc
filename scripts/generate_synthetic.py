"""Generate the 132,975-sample (1-4 pigment) synthetic KM + Saunderson database."""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import sys
from pathlib import Path
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pgiu.color import build_spectral_to_xyz_matrix
from pgiu.config import PGIUConfig, PIGMENT_NAMES, SAUNDERSON_K1, SAUNDERSON_K2, resolve_project_paths
from pgiu.physics import repair_invalid_ks


def sample_pair(rng: np.random.Generator, i: int, j: int, num_pigments: int) -> np.ndarray:
    r = rng.random()
    a = np.zeros(num_pigments, dtype=np.float32)
    if r < 0.60:
        dom, minor = (i, j) if rng.random() < 0.5 else (j, i)
        major = rng.uniform(0.65, 0.95)
        a[dom], a[minor] = major, 1.0 - major
    elif r < 0.90:
        frac = rng.uniform(0.20, 0.80)
        a[i], a[j] = frac, 1.0 - frac
    else:
        frac = rng.uniform(0.45, 0.55)
        a[i], a[j] = frac, 1.0 - frac
    return a


def sample_triple(rng: np.random.Generator, i: int, j: int, k: int, num_pigments: int) -> np.ndarray:
    r = rng.random()
    a = np.zeros(num_pigments, dtype=np.float32)
    components = [i, j, k]
    if r < 0.60:
        d_idx = int(rng.integers(0, 3))
        dom = components[d_idx]
        rest = [components[x] for x in range(3) if x != d_idx]
        dom_val = rng.uniform(0.60, 0.90)
        rem = 1.0 - dom_val
        split = rng.uniform(0.20, 0.80)
        a[dom], a[rest[0]], a[rest[1]] = dom_val, rem * split, rem * (1.0 - split)
    elif r < 0.90:
        vals = rng.dirichlet(np.full(3, 1.2, dtype=np.float64))
        a[i], a[j], a[k] = vals
    else:
        vals = np.clip(np.full(3, 1.0 / 3.0) + rng.normal(0.0, 0.03, size=3), 0.05, 0.90)
        vals /= vals.sum()
        a[i], a[j], a[k] = vals
    return a


def sample_quad(rng: np.random.Generator, i: int, j: int, k: int, l: int, num_pigments: int) -> np.ndarray:
    vals = rng.dirichlet(np.full(4, 1.5, dtype=np.float64))
    a = np.zeros(num_pigments, dtype=np.float32)
    a[i], a[j], a[k], a[l] = vals
    return a


def km_saunderson_forward(
    abundance: np.ndarray,
    K: np.ndarray,
    S: np.ndarray,
    k1: float,
    k2: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    a64 = abundance.astype(np.float64)
    k_mix = a64 @ K
    s_mix = a64 @ S
    q = k_mix / s_mix
    r_int = 1.0 + q - np.sqrt(np.maximum((1.0 + q) ** 2 - 1.0, 0.0))
    r_meas = k1 + ((1.0 - k1) * (1.0 - k2) * r_int) / (1.0 - k2 * r_int)
    return k_mix.astype(np.float32), s_mix.astype(np.float32), np.clip(r_meas, 0.0, 1.0).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic KM + Saunderson unmixing dataset.")
    parser.add_argument("--config", default=str(REPO_ROOT / "configs" / "rit_acrylic.json"))
    parser.add_argument("--data-dir", default=None, help="Root data directory (default: data/ or PGIU_DATA_DIR)")
    parser.add_argument("--output-dir", default=None, help="Output directory (default: <data-dir>/synthetic_database)")
    parser.add_argument("--no-csv", action="store_true", help="Skip writing large metadata.csv")
    args = parser.parse_args()

    cfg = PGIUConfig.from_json(args.config)
    paths = resolve_project_paths(data_dir=args.data_dir)
    db_dir = paths.data_dir
    out_dir = Path(args.output_dir) if args.output_dir else (db_dir / "synthetic_database")
    out_dir.mkdir(parents=True, exist_ok=True)

    k_raw = np.load(db_dir / "pigment_library" / "K.npy").astype(np.float64)
    s_raw = np.load(db_dir / "pigment_library" / "S.npy").astype(np.float64)
    wavelengths = np.load(db_dir / "metadata" / "wavelengths.npy").astype(np.float64)

    invalid_k = k_raw <= 0
    invalid_s = s_raw <= 0
    if cfg.synthetic_generation.repair_invalid_ks_by_interpolation:
        k_rep, s_rep = repair_invalid_ks(k_raw.astype(np.float32), s_raw.astype(np.float32), wavelengths)
        K, S = k_rep.astype(np.float64), s_rep.astype(np.float64)
    else:
        if np.any(invalid_k | invalid_s):
            raise ValueError("Invalid non-positive K/S entries found and interpolation repair is disabled.")
        K, S = k_raw, s_raw

    np.save(out_dir / "K_for_synthesis.npy", K.astype(np.float32))
    np.save(out_dir / "S_for_synthesis.npy", S.astype(np.float32))
    np.save(out_dir / "invalid_K_mask.npy", invalid_k)
    np.save(out_dir / "invalid_S_mask.npy", invalid_s)
    np.save(out_dir / "wavelengths.npy", wavelengths.astype(np.float32))

    spec_to_xyz = build_spectral_to_xyz_matrix(wavelengths).astype(np.float64)
    xyz_to_rgb = np.asarray(cfg.physics.xyz_to_rgb, dtype=np.float64)
    spec_to_rgb_mat = (spec_to_xyz @ xyz_to_rgb.T).astype(np.float32)

    def to_linear_rgb(spec: np.ndarray) -> np.ndarray:
        return np.clip(spec.astype(np.float32) @ spec_to_rgb_mat, 0.0, 1.0).astype(np.float32)

    sg = cfg.synthetic_generation
    num_p = cfg.dataset.num_pigments
    bands = cfg.dataset.hsi_bands
    pigments = list(PIGMENT_NAMES)

    combos_2 = list(itertools.combinations(range(num_p), 2))
    combos_3 = list(itertools.combinations(range(num_p), 3))
    combos_4 = list(itertools.combinations(range(num_p), 4))
    total = (
        num_p * sg.n_single_per_pigment
        + len(combos_2) * sg.n_pair_per_combo
        + len(combos_3) * sg.n_triple_per_combo
        + len(combos_4) * sg.n_quad_per_combo
    )
    print(f"Generating {total:,} synthetic samples into {out_dir}...")

    clean_spectra = np.zeros((total, bands), dtype=np.float32)
    spectra = np.zeros((total, bands), dtype=np.float32)
    rgb = np.zeros((total, 3), dtype=np.float32)
    abundance = np.zeros((total, num_p), dtype=np.float32)
    k_mix_all = np.zeros((total, bands), dtype=np.float32)
    s_mix_all = np.zeros((total, bands), dtype=np.float32)
    cov_alpha = np.ones(total, dtype=np.float32)

    rng = np.random.default_rng(sg.random_seed)
    k1 = cfg.physics.saunderson_k1
    k2 = cfg.physics.saunderson_k2

    csv_handle = None
    writer = None
    if not args.no_csv:
        csv_handle = (out_dir / "metadata.csv").open("w", encoding="utf-8-sig", newline="")
        writer = csv.writer(csv_handle)
        writer.writerow(
            ["sample_id", "n_components", "pigment_ids", "pigment_names", "abundance_sum", "coverage_alpha", "R", "G", "B"]
            + [f"abundance_{i}_{n}" for i, n in enumerate(pigments)]
        )

    sid = 0
    try:
        # 1-pigment pure samples
        for i, name in enumerate(pigments):
            a_batch = np.zeros((sg.n_single_per_pigment, num_p), dtype=np.float32)
            a_batch[:, i] = 1.0
            km, sm, clean_b = km_saunderson_forward(a_batch, K, S, k1, k2)
            for s_idx in range(sg.n_single_per_pigment):
                clean_spectra[sid] = clean_b[s_idx]
                if s_idx == 0:
                    spectra[sid] = clean_b[s_idx]
                else:
                    gain = float(rng.uniform(0.995, 1.005))
                    noise = rng.normal(0.0, 0.001, size=bands).astype(np.float32)
                    spectra[sid] = np.clip(clean_b[s_idx] * gain + noise, 0.0, 1.0).astype(np.float32)
                rgb[sid] = to_linear_rgb(spectra[sid][None, :])[0]
                abundance[sid] = a_batch[s_idx]
                k_mix_all[sid] = km[s_idx]
                s_mix_all[sid] = sm[s_idx]
                if writer is not None:
                    writer.writerow([sid, 1, str(i), name, 1.0, 1.0, float(rgb[sid, 0]), float(rgb[sid, 1]), float(rgb[sid, 2])] + a_batch[s_idx].tolist())
                sid += 1

        # 2-, 3-, 4-pigment combinations
        combo_specs = [
            (2, combos_2, sg.n_pair_per_combo, sample_pair),
            (3, combos_3, sg.n_triple_per_combo, sample_triple),
            (4, combos_4, sg.n_quad_per_combo, sample_quad),
        ]
        for n_comp, combos, per_combo, sampler in combo_specs:
            for combo in combos:
                a_batch = np.stack([sampler(rng, *combo, num_p) for _ in range(per_combo)])
                km, sm, clean_b = km_saunderson_forward(a_batch, K, S, k1, k2)
                rgb_b = to_linear_rgb(clean_b)
                end = sid + len(a_batch)
                clean_spectra[sid:end] = clean_b
                spectra[sid:end] = clean_b
                rgb[sid:end] = rgb_b
                abundance[sid:end] = a_batch
                k_mix_all[sid:end] = km
                s_mix_all[sid:end] = sm
                if writer is not None:
                    p_ids = "|".join(str(idx) for idx in combo)
                    p_names = "|".join(pigments[idx] for idx in combo)
                    for idx, a in enumerate(a_batch):
                        writer.writerow(
                            [sid + idx, n_comp, p_ids, p_names, float(a.sum()), 1.0, float(rgb_b[idx, 0]), float(rgb_b[idx, 1]), float(rgb_b[idx, 2])]
                            + a.tolist()
                        )
                sid = end
    finally:
        if csv_handle is not None:
            csv_handle.close()

    if sid != total:
        raise RuntimeError(f"Sample count mismatch: {sid} vs {total}")
    if not np.allclose(abundance.sum(axis=1), 1.0, atol=1e-5):
        raise RuntimeError("Abundance simplex sum check failed.")

    np.save(out_dir / "spectra.npy", spectra)
    np.save(out_dir / "clean_spectra.npy", clean_spectra)
    np.save(out_dir / "rgb.npy", rgb)
    np.save(out_dir / "abundance.npy", abundance)
    np.save(out_dir / "K_mix.npy", k_mix_all)
    np.save(out_dir / "S_mix.npy", s_mix_all)
    np.save(out_dir / "coverage_alpha.npy", cov_alpha)

    gen_cfg = {
        "pigment_count": num_p,
        "wavelength_count": bands,
        "wavelength_min_nm": float(wavelengths[0]),
        "wavelength_max_nm": float(wavelengths[-1]),
        "n_samples": int(total),
        "random_seed": int(sg.random_seed),
        "forward_model": "K/S linear mixing + Kubelka-Munk opaque + Saunderson correction",
        "saunderson_correction": {"enabled": True, "k1": SAUNDERSON_K1, "k2": SAUNDERSON_K2},
        "pigments": pigments,
    }
    (out_dir / "generation_config.json").write_text(json.dumps(gen_cfg, indent=2), encoding="utf-8")
    print(f"Synthetic database saved to {out_dir} ({total:,} samples).")


if __name__ == "__main__":
    main()
