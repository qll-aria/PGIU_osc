# PGIU: Physics-Guided Iterative Unmixing

[中文说明](README_zh.md)

Standalone implementation for the paper:

> **Physics-guided unmixing network with differentiable Kubelka–Munk inversion for pigment mapping in paintings**  
> *(PGIU: Physics-Guided Iterative Unmixing, RIT Golden Acrylic 28-band / 27-pigment configuration)*

PGIU constrains painting hyperspectral unmixing to the physically feasible pigment set in an **integrated unmixing procedure** combining one learnable **prior encoding network** (141,723 parameters) with three parameter-free deterministic stages executed at inference time:

1. **Prior encoding network (`pgiu/model.py`)**: 1D-CNN + 3-level `db4` stationary wavelet transform (SWT) + zero-initialized bounded RGB gate ($\pm 0.1$) + 2-layer 4-head Pre-LN Transformer outputting per-pixel prior abundances on the probability simplex.
2. **Physical feasibility projection (`pgiu/projection.py`)**: Triple-criterion pruning (absolute threshold $< 0.05$, relative ratio $< 0.15$, KM reflectance impact $\le 1\%$) with simplex renormalization.
3. **Physics-guided iterative inversion (`pgiu/inversion.py`)**: Per-tile 25-step Adam optimization within the pruned Top-4 support through differentiable two-constant Kubelka–Munk mixing, conjugate-rationalized Saunderson interface correction, and CIE 1931 color matching.
4. **Edge-preserving spatial regularization (`pgiu/spatial.py`)**: Registered sRGB-guided 8-neighbor iterative spatial regularization preserving simplex constraints.

All primary quantitative evaluations follow the **pure physical KM track** ($\alpha \equiv 1$); the per-pixel brightness factor $\alpha$ is solved inside inversion to absorb surface/illumination scaling and is excluded from pure-KM metrics.

---

## Repository Structure

| Path | Role |
| :--- | :--- |
| `configs/rit_acrylic.json` | Hyperparameters and physical constants |
| `configs/rit_gt_inventory.json` | Official RIT principal-pigment lists (evaluation only) |
| `pgiu/model.py` | Prior encoding network (`141,723` parameters) |
| `pgiu/physics.py` | Two-constant KM, conjugate rationalization, and Saunderson correction |
| `pgiu/color_standards.py`, `pgiu/color.py` | Embedded CIE 1931 2° CMFs, D65, and sRGB transforms |
| `pgiu/loss.py` | Composite training loss (abundance + KM + shape + RGB) |
| `pgiu/dataset.py` | Combination-exclusive split and spectral augmentation |
| `pgiu/projection.py` | Stage 2: Physical feasibility projection |
| `pgiu/inversion.py` | Stage 3: Physics-guided iterative inversion |
| `pgiu/spatial.py` | Stage 4: Edge-preserving spatial regularization |
| `pgiu/inventory.py` | Painting-scale set prior (white merge) and family P/R/F1 evaluation |
| `pgiu/pipeline.py` | End-to-end 4-stage integrated unmixing pipeline |
| `scripts/prepare_library.py` | Build 28-band K/S library and measured paint-outs |
| `scripts/generate_synthetic.py` | Generate 132,975-sample (1–4 pigment) synthetic set |
| `scripts/train.py` | Train prior network on synthetic data |
| `scripts/evaluate_synthetic.py` | Evaluate 20,115-sample hold-out test split |
| `scripts/evaluate_paintouts.py` | Evaluate 111 measured white-mixture paint-outs |
| `scripts/infer_painting.py` | Run full-frame inference on real RIT paintings |

---

## Installation

Python 3.10+ and PyTorch 2.0+ are required. This repository embeds the CIE 1931 and D65 standard tables and depends only on standard PyPI packages:

```bash
pip install -r requirements.txt
pip install -e .
```

---

## Data Preparation

Download the public RIT Golden Acrylic pigment library, paint-out measurements, and seven painting hyperspectral cubes from the [RIT Studio for Scientific Imaging and Archiving of Cultural Heritage](https://www.rit.edu/science/studio-scientific-imaging-and-archiving-cultural-heritage#spectral-images-of-the-artist-paintings). See [data/README.md](data/README.md) and [checkpoints/README.md](checkpoints/README.md) for the expected directory layout.

All scripts accept `--data-dir`, `--paintings-dir`, `--checkpoint-dir`, and `--output-dir` (or environment variables `PGIU_DATA_DIR`, `PGIU_PAINTINGS_DIR`, `PGIU_CHECKPOINT_DIR`, `PGIU_OUTPUT_DIR`).

1. **Build the 28-band (430–700 nm) pigment library and paint-out arrays**:
   ```bash
   python scripts/prepare_library.py --data-dir data
   ```
2. **Generate the 132,975-sample synthetic dataset**:
   ```bash
   python scripts/generate_synthetic.py --data-dir data
   ```

---

## Training and Reproducing Results

### 1. Train the Prior Encoding Network
```bash
python scripts/train.py --data-dir data --checkpoint-dir checkpoints
```

### 2. Synthetic Hold-Out Evaluation (20,115 samples)
```bash
python scripts/evaluate_synthetic.py --data-dir data --checkpoint-dir checkpoints --output-dir outputs/synthetic_eval
```

### 3. Known-Formulation White-Mixture Paint-Outs (111 samples)
Because measured paint-out coupons have no spatial neighborhood, this script runs Stages 1–3 only:
```bash
python scripts/evaluate_paintouts.py --data-dir data --checkpoint-dir checkpoints --output-dir outputs/paintouts_eval
```

### 4. Real Acrylic Paintings (7 full frames)
Run all seven paintings with family-level inventory evaluation:
```bash
python scripts/infer_painting.py \
  --data-dir data \
  --paintings-dir data/paintings \
  --checkpoint-dir checkpoints \
  --gt-inventory configs/rit_gt_inventory.json \
  --output-dir outputs/paintings
```
Or inspect a single painting (e.g., `C_1_1_1`):
```bash
python scripts/infer_painting.py --paintings C_1_1_1 --gt-inventory configs/rit_gt_inventory.json
```

---

## Reference Benchmarks (RIT Acrylic System)

| Evaluation Domain | Key Metrics (Pure Physical KM Main Track) |
| :--- | :--- |
| Synthetic hold-out (`n = 20,115`, prior network) | Abundance RMSE `0.0496`, MAE `0.0173`, Macro-$R^2$ `0.8435` |
| Known-formulation paint-outs (`n = 111`, Stages 1–3) | Binary abundance RMSE `0.056` |
| Seven real paintings (`n = 7` macro mean, Stages 1–4) | PSNR `35.57 dB`, SSIM `0.9522`, SAM `2.85°`, Spectral MAE `0.0178`, Macro list F1 `0.747` |

*(Note: Synthetic hold-out detection metrics use per-sample 0.05 thresholding, whereas real-painting inventory F1 uses painting-scale 0.02 area-weighted reporting with white-family merging; Precision against the official principal-pigment list serves as a lower bound.)*

---

## License

Released under the [MIT License](LICENSE).
