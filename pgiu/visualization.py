"""Visualization helpers for per-pigment abundance maps, family maps, and reconstructions."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
from PIL import Image

from pgiu.config import InferenceConfig

PIGMENT_COLOR_PALETTES = {
    "Titanium White": ["#FFFFFF", "#E0F2FE", "#7DD3FC", "#0284C7", "#0369A1", "#082F49"],
    "Titan Buff": ["#FFFFFF", "#F0F9FF", "#BAE6FD", "#0EA5E9", "#0369A1", "#0C4A6E"],
    "Carbon Black": ["#FFFFFF", "#F3F4F6", "#9CA3AF", "#4B5563", "#1F2937", "#000000"],
    "Payne's Gray": ["#FFFFFF", "#F1F5F9", "#94A3B8", "#475569", "#1E293B", "#0F172A"],
    "Cobalt Blue": ["#FFFFFF", "#EFF6FF", "#93C5FD", "#3B82F6", "#1D4ED8", "#1E40AF"],
    "Ultramarine Blue": ["#FFFFFF", "#EEF2FF", "#A5B4FC", "#6366F1", "#3730A3", "#1E1B4B"],
    "Phthalo Blue (Green Shade)": ["#FFFFFF", "#ECFEFF", "#67E8F9", "#06B6D4", "#0891B2", "#164E63"],
    "Cerulean Blue": ["#FFFFFF", "#F0F9FF", "#7DD3FC", "#0EA5E9", "#0284C7", "#0369A1"],
    "Anthraquinone Blue": ["#FFFFFF", "#EEF2FF", "#818CF8", "#4338CA", "#312E81", "#1E1B4B"],
    "Pyrrole Red": ["#FFFFFF", "#FEF2F2", "#FCA5A5", "#EF4444", "#DC2626", "#991B1B"],
    "Red Oxide": ["#FFFFFF", "#FEF2F2", "#F87171", "#DC2626", "#991B1B", "#7F1D1D"],
    "Quinacridone Magenta": ["#FFFFFF", "#FDF2F8", "#F472B6", "#DB2777", "#BE185D", "#831843"],
    "Quinacridone Crimson": ["#FFFFFF", "#FFF1F2", "#FDA4AF", "#F43F5E", "#BE123C", "#881337"],
    "Naphthol Red Medium": ["#FFFFFF", "#FFF1F2", "#FB7185", "#E11D48", "#BE123C", "#9F1239"],
    "Dioxazine Purple": ["#FFFFFF", "#FAF5FF", "#D8B4FE", "#A855F7", "#7E22CE", "#581C87"],
    "Diarylide Yellow": ["#FFFFFF", "#FFFBEB", "#FDE68A", "#F59E0B", "#D97706", "#B45309"],
    "Hansa Yellow Opaque": ["#FFFFFF", "#FEFCE8", "#FEF08A", "#FACC15", "#EAB308", "#CA8A04"],
    "Yellow Ochre": ["#FFFFFF", "#FFFBEB", "#FDE68A", "#D97706", "#B45309", "#78350F"],
    "Raw Sienna": ["#FFFFFF", "#FFF7ED", "#FED7AA", "#F97316", "#C2410C", "#7C2D12"],
    "Chromium Oxide Green": ["#FFFFFF", "#F0FDF4", "#86EFAC", "#22C55E", "#15803D", "#14532D"],
    "Phthalo Green (Blue Shade)": ["#FFFFFF", "#ECFDF5", "#6EE7B7", "#10B981", "#047857", "#064E3B"],
    "Permanent Green Light": ["#FFFFFF", "#F0FDF4", "#4ADE80", "#22C55E", "#16A34A", "#15803D"],
    "Jenkins Green": ["#FFFFFF", "#F0FDF4", "#86EFAC", "#16A34A", "#15803D", "#052E16"],
    "Green Gold": ["#FFFFFF", "#F7FEE7", "#BEF264", "#84CC16", "#65A30D", "#3F6212"],
    "Burnt Sienna": ["#FFFFFF", "#FFF7ED", "#FDBA74", "#EA580C", "#9A3412", "#7C2D12"],
    "Raw Umber": ["#FFFFFF", "#FDFBF7", "#E7D8C9", "#A87B51", "#78350F", "#451A03"],
    "Burnt Umber": ["#FFFFFF", "#FDFBF7", "#D7C4B7", "#8D5B4C", "#5C2C16", "#2E150B"],
    "Unreported": ["#FFFFFF", "#F1F5F9", "#94A3B8", "#475569", "#1E293B"],
}


def get_pigment_colormap(name: str) -> LinearSegmentedColormap:
    """Return a pigment-conformal colormap by pigment name."""
    clean_name = str(name).split(" (")[0].strip()
    colors = PIGMENT_COLOR_PALETTES.get(
        str(name).strip(),
        PIGMENT_COLOR_PALETTES.get(clean_name, ["#FFFFFF", "#94A3B8", "#334155"]),
    )
    return LinearSegmentedColormap.from_list(f"pigment_{clean_name}", colors, N=256)


class ResultSaver:
    """Write individual/grouped abundance maps, reconstructed sRGBs, and alpha maps."""

    def __init__(
        self,
        output_dir: str | Path,
        pigment_names: Sequence[str],
        inference_config: InferenceConfig | None = None,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.abundance_dir = self.output_dir / "abundance_maps"
        self.grouped_dir = self.output_dir / "abundance_maps_grouped"
        self.pigment_names = list(pigment_names)
        self.config = inference_config or InferenceConfig()

    def save_abundance_maps(self, abundance_map: np.ndarray) -> None:
        """Save per-channel abundance heatmaps and an all-pigment summary grid."""
        self.abundance_dir.mkdir(parents=True, exist_ok=True)
        num_p = min(abundance_map.shape[2], len(self.pigment_names))
        ticks = np.linspace(0.0, 1.0, 11)

        for pid, name in enumerate(self.pigment_names[:num_p]):
            fig, ax = plt.subplots(figsize=(6.2, 4.8), facecolor="white")
            im = ax.imshow(
                np.clip(abundance_map[:, :, pid], 0.0, 1.0),
                cmap=get_pigment_colormap(name),
                vmin=0.0,
                vmax=1.0,
                interpolation="bilinear",
            )
            ax.set_title(name, fontsize=12, pad=8)
            ax.axis("off")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.035, ticks=ticks).set_label("Abundance", fontsize=10)
            fig.savefig(
                self.abundance_dir / f"{pid:02d}_{name.replace(' ', '_')}.png",
                dpi=self.config.abundance_dpi,
                bbox_inches="tight",
                pad_inches=0.04,
            )
            plt.close(fig)

        cols = min(5, num_p)
        rows = int(np.ceil(num_p / cols))
        fig, axes = plt.subplots(rows, cols, figsize=(3.8 * cols, 3.4 * rows), facecolor="white")
        axes_arr = np.array(axes).reshape(rows, cols)
        for pid in range(rows * cols):
            r, c = divmod(pid, cols)
            ax = axes_arr[r, c]
            if pid < num_p:
                pname = self.pigment_names[pid]
                im = ax.imshow(
                    np.clip(abundance_map[:, :, pid], 0.0, 1.0),
                    cmap=get_pigment_colormap(pname),
                    vmin=0.0,
                    vmax=1.0,
                    interpolation="bilinear",
                )
                ax.set_title(pname, fontsize=9, pad=4)
                ax.axis("off")
                cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.035, ticks=[0.0, 0.5, 1.0])
                cbar.ax.tick_params(labelsize=7)
            else:
                ax.axis("off")
        plt.subplots_adjust(wspace=0.25, hspace=0.18)
        fig.savefig(
            self.abundance_dir / "all_pigments_comparison.png",
            dpi=self.config.all_pigments_dpi,
            bbox_inches="tight",
            pad_inches=0.04,
        )
        plt.close(fig)

    def save_grouped_abundance_maps(
        self,
        abundance_map: np.ndarray,
        inventory_info: dict[str, Any] | None,
    ) -> None:
        """Save family-level abundance maps matching the reported pigment inventory."""
        groups = (inventory_info or {}).get("groups") or []
        if not groups:
            return
        self.grouped_dir.mkdir(parents=True, exist_ok=True)
        for stale in self.grouped_dir.glob("*.png"):
            stale.unlink()

        idx_map = {n: i for i, n in enumerate(self.pigment_names)}
        ticks = np.linspace(0.0, 1.0, 11)
        labels: list[str] = []
        maps: list[np.ndarray] = []

        for g in groups:
            m = np.zeros(abundance_map.shape[:2], dtype=np.float32)
            for member in g["members"]:
                if member in idx_map:
                    m += abundance_map[:, :, idx_map[member]]
            tag = f" (x{len(g['members'])})" if len(g["members"]) > 1 else ""
            labels.append(f"{g['representative']}{tag}")
            maps.append(np.clip(m, 0.0, 1.0))

        reported = {n for g in groups for n in g["members"]}
        other = np.zeros(abundance_map.shape[:2], dtype=np.float32)
        for i, name in enumerate(self.pigment_names[: abundance_map.shape[2]]):
            if name not in reported:
                other += abundance_map[:, :, i]
        if float(other.max()) > 1e-6:
            labels.append(f"Unreported ({len(self.pigment_names) - len(reported)} ch)")
            maps.append(np.clip(other, 0.0, 1.0))

        for k, (lab, m) in enumerate(zip(labels, maps)):
            fig, ax = plt.subplots(figsize=(6.2, 4.8), facecolor="white")
            im = ax.imshow(
                m,
                cmap=get_pigment_colormap(lab),
                vmin=0.0,
                vmax=1.0,
                interpolation="bilinear",
            )
            ax.set_title(f"{lab}   mean={float(m.mean()):.4f}", fontsize=11, pad=8)
            ax.axis("off")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.035, ticks=ticks).set_label("Abundance", fontsize=10)
            safe = "".join(ch if ch.isalnum() else "_" for ch in lab.split(" (")[0])
            fig.savefig(
                self.grouped_dir / f"{k:02d}_{safe}.png",
                dpi=self.config.abundance_dpi,
                bbox_inches="tight",
                pad_inches=0.04,
            )
            plt.close(fig)

        cols = min(5, len(maps))
        rows = int(np.ceil(len(maps) / cols))
        fig, axes = plt.subplots(rows, cols, figsize=(3.8 * cols, 3.4 * rows), facecolor="white")
        axes_arr = np.array(axes).reshape(rows, cols)
        for k in range(rows * cols):
            r, c = divmod(k, cols)
            ax = axes_arr[r, c]
            if k < len(maps):
                lab = labels[k]
                im = ax.imshow(
                    maps[k],
                    cmap=get_pigment_colormap(lab),
                    vmin=0.0,
                    vmax=1.0,
                    interpolation="bilinear",
                )
                ax.set_title(lab, fontsize=9, pad=4)
                ax.axis("off")
                cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.035, ticks=[0.0, 0.5, 1.0])
                cbar.ax.tick_params(labelsize=7)
            else:
                ax.axis("off")
        plt.subplots_adjust(wspace=0.25, hspace=0.18)
        fig.savefig(
            self.grouped_dir / "groups_comparison.png",
            dpi=self.config.all_pigments_dpi,
            bbox_inches="tight",
            pad_inches=0.04,
        )
        plt.close(fig)

    def save_rgb(self, rgb: np.ndarray, filename: str) -> None:
        """Save an sRGB float image under output_dir."""
        Image.fromarray(np.clip(rgb * 255.0, 0, 255).astype(np.uint8)).save(self.output_dir / filename)

    def save_comparison(
        self,
        original_rgb: np.ndarray,
        reconstructed_rgb: np.ndarray,
        filename: str = "comparison.png",
    ) -> None:
        """Save side-by-side captured vs reconstructed sRGB image."""
        orig = np.clip(original_rgb * 255.0, 0, 255).astype(np.uint8)
        recon = np.clip(reconstructed_rgb * 255.0, 0, 255).astype(np.uint8)
        Image.fromarray(np.concatenate([orig, recon], axis=1)).save(self.output_dir / filename)

    def save_alpha_map(self, alpha_map: np.ndarray) -> None:
        """Save auxiliary per-pixel brightness factor spatial distribution."""
        fig, ax = plt.subplots(figsize=(6, 5))
        im = ax.imshow(np.clip(alpha_map, 0.5, 1.5), cmap="coolwarm", vmin=0.5, vmax=1.5)
        fig.colorbar(im, ax=ax).set_label("Brightness Factor Alpha")
        ax.set_title("Auxiliary Per-Pixel Brightness Factor alpha")
        ax.axis("off")
        fig.savefig(self.output_dir / "scale_factor_alpha.png", dpi=200, bbox_inches="tight")
        plt.close(fig)
