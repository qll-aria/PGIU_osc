"""Painting-scale set prior selection and family-level pigment inventory evaluation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence
import numpy as np

from pgiu.config import SAUNDERSON_K1, SAUNDERSON_K2, WHITE_FAMILY
from pgiu.physics import km_reflectance


class SetPriorSelector:
    """Unsupervised painting-scale pigment inventory selector with white-family merging."""

    def __init__(
        self,
        pigment_names: Sequence[str],
        K: np.ndarray,
        S: np.ndarray,
        k1: float = SAUNDERSON_K1,
        k2: float = SAUNDERSON_K2,
        min_mass: float = 0.02,
        degenerate_tol: float = 0.006,
        white_merge: bool = True,
        degenerate_merge: bool = False,
        apply_saunderson: bool = True,
    ) -> None:
        self.names = list(pigment_names)
        self.K = np.asarray(K, dtype=np.float64)
        self.S = np.asarray(S, dtype=np.float64)
        self.k1 = float(k1)
        self.k2 = float(k2)
        self.min_mass = float(min_mass)
        self.degenerate_tol = float(degenerate_tol)
        self.white_merge = bool(white_merge)
        self.degenerate_merge = bool(degenerate_merge)
        self.apply_saunderson = bool(apply_saunderson)
        self.R = km_reflectance(
            self.K,
            self.S,
            k1=self.k1,
            k2=self.k2,
            epsilon=1e-8,
            apply_saunderson=self.apply_saunderson,
        ).astype(np.float64)

    def spectral_distance(self, i: int, j: int) -> float:
        """Return RMSE between two pure-pigment reflectance curves."""
        return float(np.sqrt(np.mean((self.R[i] - self.R[j]) ** 2)))

    def select(
        self,
        abundance_map: np.ndarray,
        verbose: bool = False,
    ) -> tuple[list[int], np.ndarray, dict[str, Any]]:
        """Derive family-level pigment inventory and channel assignment map from an abundance field."""
        n = len(self.names)
        mean_mass = abundance_map.mean(axis=(0, 1))
        support = (abundance_map > 0.05).mean(axis=(0, 1))

        assign = np.arange(n)
        cand = [i for i in range(n) if mean_mass[i] >= self.min_mass]
        cand.sort(key=lambda i: -mean_mass[i])
        merged: list[tuple[str, str, str]] = []

        # 1) White-family merge (retain dominant white pigment as family representative)
        if self.white_merge:
            whites = [i for i in cand if self.names[i] in WHITE_FAMILY]
            if len(whites) > 1:
                rep = max(whites, key=lambda i: mean_mass[i])
                for i in whites:
                    if i != rep:
                        assign[i] = rep
                        cand.remove(i)
                        merged.append((self.names[i], self.names[rep], "white"))

        # 2) Optional spectral-degeneracy merge (disabled by default)
        if self.degenerate_merge:
            survivors: list[int] = []
            for i in cand:
                host = None
                for j in survivors:
                    if self.spectral_distance(i, j) < self.degenerate_tol:
                        host = j
                        break
                if host is None:
                    survivors.append(i)
                else:
                    assign[i] = host
                    merged.append((self.names[i], self.names[host], f"degenerate({self.spectral_distance(i, host):.4f})"))
            cand = survivors

        kept = sorted(cand, key=lambda i: -mean_mass[i])
        kept_set = set(kept)

        groups = []
        for rep in kept:
            members = [self.names[i] for i in range(n) if int(assign[i]) == rep]
            groups.append({
                "representative": self.names[rep],
                "members": members,
                "mass": float(sum(mean_mass[i] for i in np.where(assign == rep)[0])),
            })

        unreported = {
            self.names[i]: float(mean_mass[i])
            for i in range(n)
            if mean_mass[i] > 0 and i not in kept_set and int(assign[i]) not in kept_set
        }

        info: dict[str, Any] = {
            "kept": [self.names[i] for i in kept],
            "kept_idx": kept,
            "merged": merged,
            "groups": groups,
            "unreported": unreported,
            "report_threshold": self.min_mass,
            "note": (
                "kept lists family representatives; physical reconstruction always uses the full "
                "unmerged abundance array, while family maps aggregate group members."
            ),
            "mean_mass": {self.names[i]: float(mean_mass[i]) for i in range(n) if mean_mass[i] > 0},
            "support": {self.names[i]: float(support[i]) for i in kept},
        }
        if verbose:
            print("  [Set Prior] Kept:", info["kept"])
            if merged:
                print("  [Set Prior] Merged:", merged)
        return kept, assign, info

    def allowed_mask(self, kept_indices: Sequence[int]) -> np.ndarray:
        """Build binary mask over pigment channels corresponding to kept indices."""
        mask = np.zeros(len(self.names), dtype=np.float32)
        mask[list(kept_indices)] = 1.0
        return mask


def load_gt_inventory(gt_path: str | Path) -> dict[str, list[str]]:
    """Load per-painting family ground-truth pigment lists from JSON."""
    data = json.loads(Path(gt_path).read_text(encoding="utf-8"))
    return {
        pid: list(entry["truth"])
        for pid, entry in data["paintings"].items()
    }


def evaluate_inventory_groups(
    groups: list[dict[str, Any]],
    truth_pigments: Sequence[str],
) -> dict[str, Any]:
    """Compute family-level Precision (lower bound), Recall, and F1 against official primary pigments."""
    truth = set(truth_pigments)
    pred = [set(g.get("members") or [g.get("representative")]) for g in groups]
    hit = [bool(s & truth) for s in pred]
    tp = int(sum(hit))

    covered: set[str] = set()
    for s, h in zip(pred, hit):
        if h:
            covered |= (s & truth)

    precision = tp / len(pred) if pred else 0.0
    recall = len(covered) / len(truth) if truth else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if (precision + recall) > 0.0 else 0.0

    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "tp": tp,
        "n_pred": len(pred),
        "n_truth": len(truth),
        "covered": sorted(covered),
        "missed": sorted(truth - covered),
        "extra": [g.get("representative") for g, h in zip(groups, hit) if not h],
    }
