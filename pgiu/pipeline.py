"""End-to-end PGIU integrated unmixing procedure over full hyperspectral paintings."""

from __future__ import annotations

import contextlib
import gc
import tempfile
from pathlib import Path
from typing import Any, Sequence
import numpy as np
import torch

from pgiu.color import SpectralColorConverter, srgb_to_linear
from pgiu.config import PGIUConfig, PIGMENT_NAMES
from pgiu.inventory import SetPriorSelector, evaluate_inventory_groups
from pgiu.inversion import PhysicsGuidedInverter
from pgiu.io import (
    HyperSpectralCube,
    load_prior_checkpoint,
    load_rgb_image,
    resolve_ks_files,
    resolve_painting_files,
)
from pgiu.metrics import evaluate_abundance_map, evaluate_rgb_image, evaluate_spectral_cube
from pgiu.model import SpectralUnmixingNet
from pgiu.physics import KMForwardModel, KMSpectralReconstructor
from pgiu.projection import project_abundance
from pgiu.spatial import EdgePreservingRegularizer
from pgiu.utils import save_json
from pgiu.visualization import ResultSaver


class PriorPredictor:
    """Stage 1: Run batched forward passes of the frozen prior encoding network."""

    def __init__(
        self,
        model: SpectralUnmixingNet,
        mean: np.ndarray,
        std: np.ndarray,
        rgb_mean: np.ndarray,
        rgb_std: np.ndarray,
        hsi_bands: int,
        rgb_channels: int,
        num_pigments: int,
        pixel_batch_size: int = 256,
        use_amp: bool = True,
        device: torch.device | None = None,
    ) -> None:
        self.model = model
        self.device = device or torch.device("cpu")
        self.hsi_bands = int(hsi_bands)
        self.rgb_channels = int(rgb_channels)
        self.num_pigments = int(num_pigments)
        self.pixel_batch_size = int(pixel_batch_size)
        self.use_amp = bool(use_amp) and self.device.type == "cuda"

        self.mean_t = torch.as_tensor(mean, dtype=torch.float32, device=self.device)
        self.std_t = torch.as_tensor(std, dtype=torch.float32, device=self.device)
        self.rgb_mean_t = torch.as_tensor(rgb_mean, dtype=torch.float32, device=self.device)
        self.rgb_std_t = torch.as_tensor(rgb_std, dtype=torch.float32, device=self.device)

    @torch.no_grad()
    def predict_block(self, block_hsi: np.ndarray, block_rgb_srgb: np.ndarray) -> np.ndarray:
        """Predict prior pigment abundances for a spatial tile (h, w, B) and sRGB tile (h, w, 3)."""
        h, w, _ = block_hsi.shape
        spectra = block_hsi.reshape(-1, self.hsi_bands)
        rgb_pixels = srgb_to_linear(block_rgb_srgb).reshape(-1, self.rgb_channels)
        output = np.zeros((spectra.shape[0], self.num_pigments), dtype=np.float32)

        for start in range(0, spectra.shape[0], self.pixel_batch_size):
            end = min(start + self.pixel_batch_size, spectra.shape[0])
            xh = (torch.from_numpy(spectra[start:end]).to(self.device) - self.mean_t) / self.std_t
            xr = (torch.from_numpy(rgb_pixels[start:end]).to(self.device) - self.rgb_mean_t) / self.rgb_std_t
            ctx = torch.amp.autocast(device_type="cuda", enabled=True) if self.use_amp else contextlib.nullcontext()
            with ctx:
                pred = self.model(xh, xr)
            output[start:end] = pred.float().cpu().numpy()

        return output.reshape(h, w, self.num_pigments)


class PGIUPipeline:
    """Execute the four-stage integrated unmixing procedure on full paintings."""

    def __init__(
        self,
        config: PGIUConfig,
        device: torch.device,
        pigment_names: Sequence[str] = PIGMENT_NAMES,
    ) -> None:
        self.config = config
        self.device = device
        self.pigment_names = list(pigment_names)

    def _project(self, abundance: np.ndarray, km_model: KMSpectralReconstructor) -> np.ndarray:
        inf = self.config.inference
        if not inf.projection_enabled:
            return np.asarray(abundance, dtype=np.float32)
        return project_abundance(
            abundance,
            km_model.K,
            km_model.S,
            abs_threshold=inf.projection_abs_threshold,
            rel_threshold=inf.projection_rel_threshold,
            spectral_impact_threshold=inf.projection_spectral_impact_threshold,
            renormalize=inf.projection_renormalize,
            k1=km_model.k1,
            k2=km_model.k2,
            apply_saunderson=km_model.apply_saunderson,
            epsilon=km_model.epsilon,
        )

    def run_painting(
        self,
        painting_id: str,
        data_dir: str | Path,
        paintings_dir: str | Path,
        checkpoint_dir: str | Path,
        output_dir: str | Path,
        truth_pigments: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        """Run Stages 1-4 on one painting and write evaluation JSON and optional maps."""
        inf = self.config.inference
        ds = self.config.dataset
        phys = self.config.physics

        out_root = Path(output_dir) / painting_id
        out_root.mkdir(parents=True, exist_ok=True)
        print(f"Device: {self.device} | Painting: {painting_id}")

        k_file, s_file, wl_file = resolve_ks_files(data_dir)
        mat_file, rgb_file = resolve_painting_files(paintings_dir, painting_id)
        wavelengths = np.load(wl_file).astype(np.float32)

        color_converter = SpectralColorConverter(phys)
        model, mean, std, rgb_mean, rgb_std, _ = load_prior_checkpoint(
            checkpoint_dir,
            self.device,
            model_config=self.config.model,
            swt_config=self.config.swt,
        )

        km_model = KMSpectralReconstructor(
            k_file,
            s_file,
            epsilon=phys.epsilon,
            apply_saunderson=phys.apply_saunderson,
            k1=phys.saunderson_k1,
            k2=phys.saunderson_k2,
        )
        km_model.repair_invalid_values(wavelengths)

        with HyperSpectralCube(mat_file, hsi_bands=ds.hsi_bands) as hsi_source:
            h, w = hsi_source.height, hsi_source.width
            original_rgb = load_rgb_image(rgb_file, h, w)
            predictor = PriorPredictor(
                model=model,
                mean=mean,
                std=std,
                rgb_mean=rgb_mean,
                rgb_std=rgb_std,
                hsi_bands=ds.hsi_bands,
                rgb_channels=ds.rgb_channels,
                num_pigments=ds.num_pigments,
                pixel_batch_size=inf.pixel_batch_size,
                use_amp=inf.use_amp,
                device=self.device,
            )

            tmp_dir = tempfile.TemporaryDirectory(prefix="pgiu_work_")
            tmp_path = Path(tmp_dir.name)
            abundance_map = None
            pure_km_refl = None
            scaled_refl = None
            alpha_map = None
            try:
                abundance_map = np.memmap(
                    tmp_path / "abundance.dat", dtype=np.float32, mode="w+", shape=(h, w, ds.num_pigments)
                )
                pure_km_refl = np.memmap(
                    tmp_path / "pure_km_refl.dat", dtype=np.float32, mode="w+", shape=(h, w, ds.hsi_bands)
                )
                scaled_refl = np.memmap(
                    tmp_path / "scaled_refl.dat", dtype=np.float32, mode="w+", shape=(h, w, ds.hsi_bands)
                )
                alpha_map = np.memmap(
                    tmp_path / "alpha.dat", dtype=np.float32, mode="w+", shape=(h, w)
                )

                reconstructed_pure_rgb = np.zeros((h, w, 3), dtype=np.float32)
                reconstructed_scaled_rgb = np.zeros((h, w, 3), dtype=np.float32)
                chunk = inf.spatial_chunk_size
                total_blocks = ((h + chunk - 1) // chunk) * ((w + chunk - 1) // chunk)

                # Stage 1 & Stage 2: Prior encoding followed by physical feasibility projection
                curr = 0
                for y1 in range(0, h, chunk):
                    y2 = min(y1 + chunk, h)
                    for x1 in range(0, w, chunk):
                        x2 = min(x1 + chunk, w)
                        prior_block = predictor.predict_block(
                            hsi_source.read_block(y1, y2, x1, x2),
                            original_rgb[y1:y2, x1:x2],
                        )
                        proj_block = self._project(prior_block, km_model)
                        abundance_map[y1:y2, x1:x2] = proj_block
                        refl_block = km_model.reconstruct(proj_block)
                        pure_km_refl[y1:y2, x1:x2] = refl_block
                        reconstructed_pure_rgb[y1:y2, x1:x2] = color_converter.convert(refl_block, wavelengths)
                        curr += 1
                        print(f"\r[Stage 1-2] Prior encoding & projection [{curr}/{total_blocks}]", end="", flush=True)
                print()
                abundance_map.flush()
                pure_km_refl.flush()

                prior_spectral = evaluate_spectral_cube(hsi_source, pure_km_refl, h, w, chunk)
                prior_rgb = evaluate_rgb_image(original_rgb, reconstructed_pure_rgb)
                prior_abundance = evaluate_abundance_map(abundance_map, self.pigment_names, h, w, chunk)

                # Painting-scale candidate pool from Stage 1-2 output
                inventory_stage1 = None
                allowed_mask = None
                selector = None
                if inf.set_prior_enabled:
                    selector = SetPriorSelector(
                        self.pigment_names,
                        km_model.K,
                        km_model.S,
                        k1=phys.saunderson_k1,
                        k2=phys.saunderson_k2,
                        min_mass=inf.set_prior_min_mass,
                        degenerate_tol=inf.set_prior_degenerate_tol,
                        white_merge=inf.set_prior_white_merge,
                        degenerate_merge=inf.set_prior_degenerate_merge,
                        apply_saunderson=phys.apply_saunderson,
                    )
                    kept, _, inventory_stage1 = selector.select(np.asarray(abundance_map), verbose=True)
                    allowed_mask = selector.allowed_mask(kept)

                # Stage 3: Physics-guided iterative inversion (followed by feasibility projection)
                inverter = None
                if inf.inversion_enabled:
                    km_fwd = KMForwardModel(km_model.K, km_model.S, wavelengths, physics_config=phys).to(self.device)
                    inverter = PhysicsGuidedInverter(
                        km_fwd,
                        self.device,
                        top_k=inf.inversion_top_k,
                        num_iterations=inf.inversion_iterations,
                        lr=inf.inversion_lr,
                        lambda_hsi=inf.inversion_lambda_hsi,
                        lambda_reg=inf.inversion_lambda_reg,
                        lambda_alpha=inf.inversion_lambda_alpha,
                    )
                    curr = 0
                    for y1 in range(0, h, chunk):
                        y2 = min(y1 + chunk, h)
                        for x1 in range(0, w, chunk):
                            x2 = min(x1 + chunk, w)
                            a_inv, a_alpha = inverter.invert_block(
                                np.asarray(abundance_map[y1:y2, x1:x2]),
                                original_rgb[y1:y2, x1:x2],
                                hsi_source.read_block(y1, y2, x1, x2),
                                target_space="srgb",
                                allowed_mask=allowed_mask,
                                lambda_set=inf.set_prior_lambda if allowed_mask is not None else 0.0,
                                hard_mask=inf.set_prior_hard_mask,
                            )
                            a_inv = self._project(a_inv, km_model)
                            abundance_map[y1:y2, x1:x2] = a_inv
                            alpha_map[y1:y2, x1:x2] = a_alpha
                            curr += 1
                            print(f"\r[Stage 3] Physics-guided inversion [{curr}/{total_blocks}]", end="", flush=True)
                    print()
                    abundance_map.flush()
                    alpha_map.flush()
                else:
                    alpha_map[:] = 1.0
                    alpha_map.flush()

                # Stage 4: Edge-preserving spatial regularization + auxiliary alpha update
                if inf.spatial_enabled:
                    print("[Stage 4] Edge-preserving spatial regularization...")
                    regularizer = EdgePreservingRegularizer(
                        iterations=inf.spatial_iterations,
                        strength=inf.spatial_strength,
                        rgb_sigma=inf.spatial_rgb_sigma,
                        device=self.device,
                    )
                    abundance_map[:] = regularizer.regularize(np.asarray(abundance_map), original_rgb)
                    abundance_map.flush()

                    if inf.inversion_enabled and inverter is not None:
                        for y1 in range(0, h, chunk):
                            y2 = min(y1 + chunk, h)
                            for x1 in range(0, w, chunk):
                                x2 = min(x1 + chunk, w)
                                alpha_map[y1:y2, x1:x2] = inverter.fit_alpha_block(
                                    np.asarray(abundance_map[y1:y2, x1:x2]),
                                    np.asarray(alpha_map[y1:y2, x1:x2]),
                                    original_rgb[y1:y2, x1:x2],
                                    hsi_source.read_block(y1, y2, x1, x2),
                                )
                        alpha_map.flush()

                # Unified reconstruction on pure-KM main track (alpha == 1) and auxiliary alpha track
                for y1 in range(0, h, chunk):
                    y2 = min(y1 + chunk, h)
                    for x1 in range(0, w, chunk):
                        x2 = min(x1 + chunk, w)
                        final_a = np.array(abundance_map[y1:y2, x1:x2], dtype=np.float32, copy=True)
                        r_pure = km_model.reconstruct(final_a)
                        r_scaled = np.clip(
                            r_pure * np.array(alpha_map[y1:y2, x1:x2], dtype=np.float32, copy=True)[..., None],
                            0.0,
                            1.0,
                        ).astype(np.float32)
                        pure_km_refl[y1:y2, x1:x2] = r_pure
                        scaled_refl[y1:y2, x1:x2] = r_scaled
                        reconstructed_pure_rgb[y1:y2, x1:x2] = color_converter.convert(r_pure, wavelengths)
                        reconstructed_scaled_rgb[y1:y2, x1:x2] = color_converter.convert(r_scaled, wavelengths)
                pure_km_refl.flush()
                scaled_refl.flush()

                final_pure_spectral = evaluate_spectral_cube(hsi_source, pure_km_refl, h, w, chunk)
                final_pure_rgb = evaluate_rgb_image(original_rgb, reconstructed_pure_rgb)
                final_abundance = evaluate_abundance_map(abundance_map, self.pigment_names, h, w, chunk)

                final_scaled_spectral = evaluate_spectral_cube(hsi_source, scaled_refl, h, w, chunk)
                final_scaled_rgb = evaluate_rgb_image(original_rgb, reconstructed_scaled_rgb)

                inventory_final = None
                if selector is not None:
                    _, _, inventory_final = selector.select(np.asarray(abundance_map), verbose=False)
                    print("  [Final Inventory]", inventory_final["kept"])

                inventory_metrics = None
                if truth_pigments is not None and inventory_final is not None:
                    inventory_metrics = evaluate_inventory_groups(inventory_final["groups"], truth_pigments)

                if inf.output_abundance_maps or inf.output_reconstructed_rgb or inf.output_comparison:
                    saver = ResultSaver(out_root, self.pigment_names, inf)
                    if inf.output_reconstructed_rgb:
                        saver.save_rgb(reconstructed_pure_rgb, "reconstructed_pure_km_rgb.png")
                        saver.save_rgb(reconstructed_scaled_rgb, "reconstructed_alpha_rgb.png")
                        saver.save_rgb(original_rgb, "original_rgb_used.png")
                        saver.save_alpha_map(np.asarray(alpha_map))
                    if inf.output_comparison:
                        saver.save_comparison(original_rgb, reconstructed_pure_rgb, "comparison_pure_km.png")
                        saver.save_comparison(original_rgb, reconstructed_scaled_rgb, "comparison.png")
                    if inf.output_abundance_maps:
                        saver.save_abundance_maps(abundance_map)
                        saver.save_grouped_abundance_maps(abundance_map, inventory_final)

                if inf.save_arrays:
                    np.save(out_root / "abundance_map.npy", np.asarray(abundance_map, dtype=np.float16))
                    np.save(out_root / "alpha_map.npy", np.asarray(alpha_map, dtype=np.float16))

                summary: dict[str, Any] = {
                    "painting": painting_id,
                    "shape_hw": [h, w],
                    "inventory": inventory_final,
                    "inventory_stage1": inventory_stage1,
                    "prior_projected": {
                        "reconstruction": {"spectral": prior_spectral, "rgb": prior_rgb},
                        "abundance": prior_abundance,
                    },
                    "final": {
                        "abundance": final_abundance,
                        "pure_km": {"spectral": final_pure_spectral, "rgb": final_pure_rgb},
                        "alpha_compensated": {"spectral": final_scaled_spectral, "rgb": final_scaled_rgb},
                    },
                    "alpha_statistics": {
                        "mean": float(np.mean(alpha_map)),
                        "std": float(np.std(alpha_map)),
                        "min": float(np.min(alpha_map)),
                        "max": float(np.max(alpha_map)),
                    },
                }
                if inventory_metrics is not None:
                    summary["inventory_metrics"] = inventory_metrics

                eval_file = out_root / "evaluation.json"
                save_json(eval_file, summary)
            finally:
                gc.collect()
                for mm in (abundance_map, pure_km_refl, scaled_refl, alpha_map):
                    if mm is not None and getattr(mm, "_mmap", None) is not None:
                        mm._mmap.close()
                del abundance_map, pure_km_refl, scaled_refl, alpha_map
                gc.collect()
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()
                tmp_dir.cleanup()

        print(
            f"Summary [{painting_id}] | Pure-KM PSNR: {final_pure_rgb['PSNR_dB']:.2f} dB | "
            f"SSIM: {final_pure_rgb['SSIM']:.4f} | SAM: {final_pure_spectral['SAM_degree']:.2f} deg | "
            f"MAE: {final_pure_spectral['MAE']:.4f}"
        )
        if inventory_metrics is not None:
            print(
                f"Inventory [{painting_id}] | P(lower bound)={inventory_metrics['precision']:.3f} | "
                f"R={inventory_metrics['recall']:.3f} | F1={inventory_metrics['f1']:.3f}"
            )
        return summary
