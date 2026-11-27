"""Build the 28-band (430-700 nm) pigment optical library and measured paint-out set from raw RIT files."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pgiu.config import PGIUConfig, PIGMENT_NAMES, resolve_project_paths
from pgiu.physics import km_reflectance


def load_oilpaint_ks(oilpaint_file: Path, target_pigments: list[str], expected_bands: int) -> tuple[np.ndarray, np.ndarray]:
    """Read optical constants (K, S) from oilpaint.rs and slice 40 bands to 28 bands (430-700 nm)."""
    names: list[str] = []
    k_list: list[np.ndarray] = []
    s_list: list[np.ndarray] = []

    with oilpaint_file.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t")
            name = parts[0].strip().strip('"')
            vals = np.asarray([float(x) for x in parts[1:]], dtype=np.float64)
            names.append(name)
            n_raw = vals.size // 2
            k_raw = vals[:n_raw]
            s_raw = vals[n_raw:]
            if n_raw == 40 and expected_bands == 28:
                k_list.append(k_raw[7:35])
                s_list.append(s_raw[7:35])
            else:
                k_list.append(k_raw[:expected_bands])
                s_list.append(s_raw[:expected_bands])

    if names != target_pigments:
        raise ValueError(f"Pigment order mismatch in {oilpaint_file}: {names} vs {target_pigments}")
    return np.stack(k_list).astype(np.float64), np.stack(s_list).astype(np.float64)


def load_paintout_csv(paintout_file: Path, expected_bands: int) -> tuple[list[str], np.ndarray, list[list[str]]]:
    """Read paintouts_reflectance.csv and slice 40 bands to 28 bands (430-700 nm) when applicable."""
    with paintout_file.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader)
        wavelengths = np.asarray([float(x) for x in header[3:]], dtype=np.float64)
        raw_rows = list(reader)

    if wavelengths.size == 40 and expected_bands == 28:
        wavelengths = wavelengths[7:35]
        rows = [row[:3] + row[10:38] for row in raw_rows]
        header = header[:3] + [f"{w:.2f}" for w in wavelengths]
    else:
        rows = raw_rows

    if wavelengths.size != expected_bands or not np.all(np.diff(wavelengths) > 0):
        raise ValueError("Unexpected wavelength grid in paintouts_reflectance.csv.")
    return header, wavelengths, rows


def save_matrix_csv(path: Path, pigment_names: list[str], matrix: np.ndarray, wavelengths: np.ndarray) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["pigment_name"] + [f"{w:.2f}" for w in wavelengths])
        for name, row in zip(pigment_names, matrix):
            writer.writerow([name] + [("" if not np.isfinite(x) else f"{x:.10g}") for x in row])


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare 28-band RIT pigment library from source files.")
    parser.add_argument("--config", default=str(REPO_ROOT / "configs" / "rit_acrylic.json"))
    parser.add_argument("--data-dir", default=None, help="Root data directory (default: data/ or PGIU_DATA_DIR)")
    parser.add_argument("--source-dir", default=None, help="Directory with oilpaint.rs and paintouts_reflectance.csv")
    args = parser.parse_args()

    cfg = PGIUConfig.from_json(args.config)
    paths = resolve_project_paths(data_dir=args.data_dir)
    db_dir = paths.data_dir
    source_dir = Path(args.source_dir) if args.source_dir else (db_dir / "source")

    oilpaint_file = source_dir / "oilpaint.rs"
    paintout_file = source_dir / "paintouts_reflectance.csv"
    if not oilpaint_file.exists():
        raise FileNotFoundError(f"Missing oilpaint.rs at {oilpaint_file}")
    if not paintout_file.exists():
        raise FileNotFoundError(f"Missing paintouts_reflectance.csv at {paintout_file}")

    meta_dir = db_dir / "metadata"
    lib_dir = db_dir / "pigment_library"
    meas_dir = db_dir / "measured_paintouts"
    for d in (meta_dir, lib_dir, meas_dir):
        d.mkdir(parents=True, exist_ok=True)

    pigments = list(PIGMENT_NAMES)
    expected_bands = cfg.dataset.hsi_bands
    K, S = load_oilpaint_ks(oilpaint_file, pigments, expected_bands)
    header, wavelengths, csv_rows = load_paintout_csv(paintout_file, expected_bands)

    valid_ks = (K > 0) & (S > 0)
    R_opaque = np.full_like(K, np.nan, dtype=np.float64)
    for i in range(K.shape[0]):
        mask = valid_ks[i]
        R_opaque[i, mask] = km_reflectance(K[i, mask], S[i, mask], apply_saunderson=False)

    np.save(meta_dir / "wavelengths.npy", wavelengths)
    np.save(lib_dir / "K.npy", K)
    np.save(lib_dir / "S.npy", S)
    np.save(lib_dir / "R_opaque.npy", R_opaque)
    np.save(lib_dir / "valid_KS_mask.npy", valid_ks)
    np.savez_compressed(
        lib_dir / "pigment_library.npz",
        wavelengths=wavelengths,
        K=K,
        S=S,
        R_opaque=R_opaque,
        valid_KS_mask=valid_ks,
        pigment_names=np.asarray(pigments, dtype=object),
    )

    save_matrix_csv(lib_dir / "K.csv", pigments, K, wavelengths)
    save_matrix_csv(lib_dir / "S.csv", pigments, S, wavelengths)
    save_matrix_csv(lib_dir / "R_opaque.csv", pigments, R_opaque, wavelengths)

    pigment_meta = [
        {
            "pigment_id": i,
            "name": name,
            "K_source": "oilpaint.rs",
            "S_source": "oilpaint.rs",
            "wavelength_count": expected_bands,
            "wavelength_min_nm": float(wavelengths[0]),
            "wavelength_max_nm": float(wavelengths[-1]),
            "valid_KS_bands": int(valid_ks[i].sum()),
            "invalid_K_bands": int((K[i] <= 0).sum()),
            "invalid_S_bands": int((S[i] <= 0).sum()),
        }
        for i, name in enumerate(pigments)
    ]
    (meta_dir / "pigments.json").write_text(json.dumps(pigment_meta, indent=2), encoding="utf-8")

    measured_records: list[dict] = []
    for row_idx, row in enumerate(csv_rows, start=1):
        name, raw_ratio, background = row[:3]
        if name not in pigments:
            continue
        spec = np.asarray([float(x) for x in row[3:]], dtype=np.float64)
        measured_records.append({
            "sample_id": len(measured_records) + 1,
            "source_row": row_idx,
            "raw_name": f"{name}_{raw_ratio}_{background}",
            "pigment_name": name,
            "ratio": raw_ratio,
            "background": background,
            "spectrum": spec,
        })

    measured_spectra = np.stack([r["spectrum"] for r in measured_records])
    np.save(meas_dir / "spectra.npy", measured_spectra)
    np.save(meas_dir / "wavelengths.npy", wavelengths)

    with (meas_dir / "metadata.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["sample_id", "raw_name", "pigment_name", "ratio", "background"],
        )
        writer.writeheader()
        for r in measured_records:
            writer.writerow({k: r[k] for k in ["sample_id", "raw_name", "pigment_name", "ratio", "background"]})

    with (meas_dir / "target_paintouts.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        for r in measured_records:
            writer.writerow([r["pigment_name"], r["ratio"], r["background"]] + [f"{x:.10g}" for x in r["spectrum"]])

    dataset_info = {
        "database_name": "RIT_Golden_Acrylic_28band",
        "pigment_count": len(pigments),
        "wavelength_count": expected_bands,
        "wavelength_min_nm": float(wavelengths[0]),
        "wavelength_max_nm": float(wavelengths[-1]),
        "measured_target_record_count": len(measured_records),
        "full_source_csv_record_count": len(csv_rows),
    }
    (meta_dir / "dataset_info.json").write_text(json.dumps(dataset_info, indent=2), encoding="utf-8")

    print(f"Prepared pigment library under {db_dir}")
    print(f"  K={K.shape}, S={S.shape}, measured_paintouts={measured_spectra.shape}")


if __name__ == "__main__":
    main()
