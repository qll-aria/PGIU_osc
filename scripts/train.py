"""Train the PGIU prior encoding network on the combination-exclusive synthetic split."""

from __future__ import annotations

import argparse
import contextlib
import sys
import time
from pathlib import Path
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pgiu.config import PGIUConfig, resolve_project_paths
from pgiu.dataset import DatasetManager, SpectralAugmentor
from pgiu.io import resolve_ks_files
from pgiu.loss import UnmixingLoss
from pgiu.model import SpectralUnmixingNet
from pgiu.physics import KMForwardModel
from pgiu.utils import make_progress, save_json, select_device, set_seed


class Trainer:
    """Manage synthetic-domain training, validation, early stopping, and checkpointing."""

    def __init__(
        self,
        model: SpectralUnmixingNet,
        km_model: KMForwardModel,
        loss_module: UnmixingLoss,
        augmentor: SpectralAugmentor,
        training_config,
        checkpoint_dir: Path,
        device: torch.device,
    ) -> None:
        self.model = model
        self.km_model = km_model
        self.loss_module = loss_module
        self.augmentor = augmentor
        self.config = training_config
        self.checkpoint_dir = Path(checkpoint_dir)
        self.device = device
        self.use_amp = bool(training_config.use_amp) and device.type == "cuda"

        self.optimizer = torch.optim.Adam(
            model.parameters(),
            lr=training_config.learning_rate,
            weight_decay=training_config.weight_decay,
        )
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode="min",
            factor=training_config.scheduler_factor,
            patience=training_config.scheduler_patience,
        )
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)
        self.best_val_loss = float("inf")
        self.best_epoch = 0
        self.patience_count = 0
        self.history: list[dict] = []

    def run_epoch(
        self,
        loader,
        mean_t: torch.Tensor,
        std_t: torch.Tensor,
        rgb_mean_t: torch.Tensor,
        rgb_std_t: torch.Tensor,
        training: bool = False,
    ) -> dict[str, float]:
        self.model.train(training)
        total_loss = 0.0
        total_ab = 0.0
        total_spec = 0.0
        total_shape = 0.0
        total_rgb = 0.0
        total_count = 0

        for batch_x_raw, batch_x_clean, batch_rgb_raw, batch_y in loader:
            batch_x_raw = batch_x_raw.to(self.device, non_blocking=True)
            batch_x_clean = batch_x_clean.to(self.device, non_blocking=True)
            batch_rgb_raw = batch_rgb_raw.to(self.device, non_blocking=True)
            batch_y = batch_y.to(self.device, non_blocking=True)

            if training:
                batch_x_in = self.augmentor(batch_x_raw)
                with torch.no_grad():
                    batch_rgb_in = self.km_model.spectrum_to_rgb(batch_x_in)
            else:
                batch_x_in = batch_x_raw
                batch_rgb_in = batch_rgb_raw

            batch_x = (batch_x_in - mean_t) / std_t
            batch_rgb = (batch_rgb_in - rgb_mean_t) / rgb_std_t

            if training:
                self.optimizer.zero_grad(set_to_none=True)

            ctx = torch.amp.autocast(device_type="cuda", enabled=True) if self.use_amp else contextlib.nullcontext()
            with torch.set_grad_enabled(training):
                with ctx:
                    pred_abundance = self.model(batch_x, batch_rgb)

                pred_ab_fp32 = pred_abundance.float()
                pred_spectrum = self.km_model(pred_ab_fp32)
                pred_rgb = self.km_model.spectrum_to_rgb(pred_spectrum, return_unclamped=True)
                losses = self.loss_module.total_loss(
                    pred_ab_fp32,
                    batch_y.float(),
                    pred_spectrum,
                    batch_x_clean.float(),
                    pred_rgb,
                    batch_rgb_raw.float(),
                )

                if training:
                    loss = losses["loss"]
                    if torch.isnan(loss) or torch.isinf(loss):
                        print(f"\n[Warning] Non-finite loss ({loss.item()}); skipping batch.")
                        self.optimizer.zero_grad(set_to_none=True)
                        continue
                    self.scaler.scale(loss).backward()
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=self.config.grad_clip_norm)
                    self.scaler.step(self.optimizer)
                    self.scaler.update()

            bs = batch_x_raw.size(0)
            total_count += bs
            total_loss += float(losses["loss"].item()) * bs
            total_ab += float(losses["abundance_loss"].item()) * bs
            total_spec += float(losses["spectral_loss"].item()) * bs
            total_shape += float(losses["shape_loss"].item()) * bs
            total_rgb += float(losses["rgb_loss"].item()) * bs

        denom = max(total_count, 1)
        return {
            "loss": total_loss / denom,
            "abundance_loss": total_ab / denom,
            "spectral_loss": total_spec / denom,
            "shape_loss": total_shape / denom,
            "rgb_loss": total_rgb / denom,
        }

    def _save_checkpoint(self, filename: str, epoch: int, val_loss: float, snapshot: dict) -> None:
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "val_loss": val_loss,
                "config": snapshot,
            },
            self.checkpoint_dir / filename,
        )

    def fit(self, train_loader, val_loader, mean_t, std_t, rgb_mean_t, rgb_std_t, snapshot: dict) -> None:
        print("Training prior encoding network...")
        for epoch in range(1, self.config.num_epochs + 1):
            t0 = time.time()
            train_m = self.run_epoch(train_loader, mean_t, std_t, rgb_mean_t, rgb_std_t, training=True)
            val_m = self.run_epoch(val_loader, mean_t, std_t, rgb_mean_t, rgb_std_t, training=False)
            self.scheduler.step(val_m["loss"])
            lr = self.optimizer.param_groups[0]["lr"]
            elapsed = time.time() - t0

            is_best = (val_m["loss"] < self.best_val_loss) and not np.isnan(val_m["loss"])
            if is_best:
                self.best_val_loss = float(val_m["loss"])
                self.best_epoch = epoch
                self.patience_count = 0
                self._save_checkpoint("best_model.pt", epoch, self.best_val_loss, snapshot)
            else:
                self.patience_count += 1

            self.history.append({
                "epoch": epoch,
                "learning_rate": float(lr),
                "time_sec": float(elapsed),
                "train": train_m,
                "val": val_m,
            })
            mark = " * BEST" if is_best else ""
            msg = (
                f"\rTraining {make_progress(epoch, self.config.num_epochs)} | "
                f"Epoch {epoch:02d}/{self.config.num_epochs} | "
                f"Train {train_m['loss']:.5f} | Val {val_m['loss']:.5f} | "
                f"LR {lr:.2e} | {elapsed:.1f}s{mark}"
            )
            print(f"{msg:<100}", end="", flush=True)

            if self.patience_count >= self.config.patience:
                print(f"\nEarly stopping triggered after {self.config.patience} epochs without improvement.")
                break
        print()

        self._save_checkpoint("last_model.pt", self.history[-1]["epoch"], self.history[-1]["val"]["loss"], snapshot)
        save_json(self.checkpoint_dir / "training_history.json", self.history)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train PGIU prior encoding network.")
    parser.add_argument("--config", default=str(REPO_ROOT / "configs" / "rit_acrylic.json"))
    parser.add_argument("--data-dir", default=None, help="Root data directory (default: data/ or PGIU_DATA_DIR)")
    parser.add_argument("--checkpoint-dir", default=None, help="Output checkpoint directory (default: checkpoints/)")
    parser.add_argument("--device", default="auto", help="Execution device: auto, cpu, or cuda")
    parser.add_argument("--epochs", type=int, default=None, help="Override number of training epochs")
    parser.add_argument("--seed", type=int, default=None, help="Override random seed")
    args = parser.parse_args()

    cfg = PGIUConfig.from_json(args.config)
    if args.epochs is not None:
        cfg.training.num_epochs = args.epochs
    if args.seed is not None:
        cfg.dataset.seed = args.seed

    paths = resolve_project_paths(data_dir=args.data_dir, checkpoint_dir=args.checkpoint_dir)
    paths.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    device = select_device(args.device)
    set_seed(cfg.dataset.seed)

    k_file, s_file, wl_file = resolve_ks_files(paths.data_dir)
    dm = DatasetManager(paths.data_dir / "synthetic_database", cfg.dataset, device, k_file=k_file, s_file=s_file)
    dm.check_files()
    spectra_mm, clean_mm, rgb_mm, abundance_mm = dm.load_memmaps()
    dm.validate_data(spectra_mm, clean_mm, rgb_mm, abundance_mm)

    train_idx, val_idx, test_idx, split_info = dm.split_combination_groups(abundance_mm)
    np.save(paths.checkpoint_dir / "train_indices.npy", train_idx)
    np.save(paths.checkpoint_dir / "val_indices.npy", val_idx)
    np.save(paths.checkpoint_dir / "test_indices.npy", test_idx)
    save_json(paths.checkpoint_dir / "combination_split.json", split_info)
    print(f"Split: train={len(train_idx):,} | val={len(val_idx):,} | test={len(test_idx):,}")

    mean, std = dm.calculate_statistics(dm.spectra_file, train_idx, cfg.dataset.hsi_bands)
    rgb_mean, rgb_std = dm.calculate_statistics(dm.rgb_file, train_idx, cfg.dataset.rgb_channels)
    std = np.maximum(std, 1e-6)
    rgb_std = np.maximum(rgb_std, 1e-6)

    np.save(paths.checkpoint_dir / "input_mean.npy", mean)
    np.save(paths.checkpoint_dir / "input_std.npy", std)
    np.save(paths.checkpoint_dir / "input_rgb_mean.npy", rgb_mean)
    np.save(paths.checkpoint_dir / "input_rgb_std.npy", rgb_std)

    train_loader, val_loader, _ = dm.create_loaders(train_idx, val_idx, test_idx)
    model = SpectralUnmixingNet(cfg.model, cfg.swt).to(device)
    km_model = KMForwardModel.from_files(k_file, s_file, wl_file, physics_config=cfg.physics).to(device)
    param_counts = model.count_parameters()
    print(f"Prior encoding network parameters: {param_counts['total']:,} ({param_counts})")

    snapshot = cfg.to_dict()
    snapshot["parameter_count"] = param_counts["total"]
    save_json(paths.checkpoint_dir / "training_config.json", snapshot)

    trainer = Trainer(
        model=model,
        km_model=km_model,
        loss_module=UnmixingLoss(cfg.loss),
        augmentor=SpectralAugmentor(cfg.augmentation),
        training_config=cfg.training,
        checkpoint_dir=paths.checkpoint_dir,
        device=device,
    )
    trainer.fit(
        train_loader,
        val_loader,
        torch.tensor(mean, dtype=torch.float32, device=device),
        torch.tensor(std, dtype=torch.float32, device=device),
        torch.tensor(rgb_mean, dtype=torch.float32, device=device),
        torch.tensor(rgb_std, dtype=torch.float32, device=device),
        snapshot,
    )
    print(f"Done. Best epoch={trainer.best_epoch}, best val loss={trainer.best_val_loss:.8f}")


if __name__ == "__main__":
    main()
