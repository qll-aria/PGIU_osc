# PGIU：面向绘画颜料分析的可微 Kubelka–Munk 反演物理引导迭代解混方法

[English README](README.md)

本仓库为论文的独立开源实现（RIT 丙烯体系：28 波段 430–700 nm，27 种颜料）：

> **Physics-guided iterative unmixing with differentiable Kubelka–Munk inversion for painting pigment analysis**  
> （PGIU：Physics-Guided Iterative Unmixing，物理引导的迭代解混）

PGIU 将神经先验编码与确定性物理求解串联在同一丰度场上，形成**一体化解混流程**，由一个可学习的**先验编码网络**（141,723 参数）与三个无参数推理环节组成：

1. **先验编码网络（`pgiu/model.py`）**：1D-CNN 局部吸收峰分支 + 3 层 `db4` 平稳小波（SWT）分支 + 零初始化有界 RGB 门控（$\pm 0.1$）+ 2 层 4 头 Pre-LN Transformer，在概率单纯形上输出逐像素先验丰度。
2. **物理可行性投影（`pgiu/projection.py`）**：按绝对丰度 $< 0.05$、相对主颜料比 $< 0.15$ 与 KM 反射率相对变化 $\le 1\%$ 三重准则裁剪弱通道并重归一化。
3. **物理引导的迭代反演（`pgiu/inversion.py`）**：冻结网络权重，在 Top-4 支撑内穿透可微双常数 Kubelka–Munk 混色、共轭有理化 Saunderson 界面修正与 CIE 1931 颜色链，逐块执行 25 步 Adam 梯度反演，联合求解丰度与逐像素亮度因子 $\alpha$。
4. **边沿保持的空间正则化（`pgiu/spatial.py`）**：由配准 sRGB 引导的 8 邻域迭代空间正则化，在每次迭代后保持单纯形约束。

主定量评测统一在**纯物理 KM 主轨**（$\alpha \equiv 1$）上计算；$\alpha$ 仅用于反演期吸收光照与表面幅度偏移，不计入主轨指标。

---

## 仓库结构

| 路径 | 功能 |
| :--- | :--- |
| `configs/rit_acrylic.json` | 全部超参数与物理常量配置 |
| `configs/rit_gt_inventory.json` | RIT 官方主要颜料清单（仅评测读取） |
| `pgiu/model.py` | 先验编码网络（141,723 参数） |
| `pgiu/physics.py` | 双常数 KM、共轭有理化与 Saunderson 修正 |
| `pgiu/color_standards.py`, `pgiu/color.py` | 内置 CIE 1931 2° 曲线、D65 光源与 sRGB 转换 |
| `pgiu/loss.py` | 复合训练损失（丰度 + 光谱 + 形状 + RGB） |
| `pgiu/dataset.py` | 组合互斥划分与物理同步光谱增强 |
| `pgiu/projection.py` | 环节二：物理可行性投影 |
| `pgiu/inversion.py` | 环节三：物理引导的迭代反演 |
| `pgiu/spatial.py` | 环节四：边沿保持的空间正则化 |
| `pgiu/inventory.py` | 画幅级集合先验（白族合并）与族级 P/R/F1 评测 |
| `pgiu/pipeline.py` | 四环节一体化解混流程主控 |
| `scripts/prepare_library.py` | 构建 28 波段 K/S 光学库与实测混白样片库 |
| `scripts/generate_synthetic.py` | 生成 132,975 条 1–4 元合成数据集 |
| `scripts/train.py` | 训练先验编码网络 |
| `scripts/evaluate_synthetic.py` | 评测 20,115 条组合级留出测试集 |
| `scripts/evaluate_paintouts.py` | 评测 111 条配方已知实测混白样片 |
| `scripts/infer_painting.py` | 7 幅 RIT 真实画作整幅解混推理与评测 |

---

## 环境安装

需要 Python 3.10+ 与 PyTorch 2.0+。仓库已内置 CIE 1931 与 D65 标准表，不依赖任何外部私有工程或本地路径，仅使用标准 PyPI 包：

```bash
pip install -r requirements.txt
pip install -e .
```

---

## 数据准备

从 [RIT Studio for Scientific Imaging and Archiving of Cultural Heritage](https://www.rit.edu/science/studio-scientific-imaging-and-archiving-cultural-heritage#spectral-images-of-the-artist-paintings) 获取公开的 RIT Golden Acrylic 颜料库、实测样片反射率与 7 幅画作高光谱数据，并按 [data/README.md](data/README.md) 组织到 `data/`（也可通过 `--data-dir` / `--paintings-dir` 或环境变量 `PGIU_DATA_DIR`、`PGIU_PAINTINGS_DIR` 指定路径）。

1. **构建 28 波段（430–700 nm）颜料光学库与实测样片数组**：
   ```bash
   python scripts/prepare_library.py --data-dir data
   ```
2. **生成 132,975 条合成数据集**：
   ```bash
   python scripts/generate_synthetic.py --data-dir data
   ```

---

## 训练与结果复现

### 1. 训练先验编码网络
```bash
python scripts/train.py --data-dir data --checkpoint-dir checkpoints
```

### 2. 合成留出集评测（20,115 条）
```bash
python scripts/evaluate_synthetic.py --data-dir data --checkpoint-dir checkpoints --output-dir outputs/synthetic_eval
```

### 3. 配方已知混白样片评测（111 条）
独立样片无空间邻域，仅启用环节一至环节三：
```bash
python scripts/evaluate_paintouts.py --data-dir data --checkpoint-dir checkpoints --output-dir outputs/paintouts_eval
```

### 4. 真实丙烯画作整幅解混（7 幅画作）
```bash
python scripts/infer_painting.py \
  --data-dir data \
  --paintings-dir data/paintings \
  --checkpoint-dir checkpoints \
  --gt-inventory configs/rit_gt_inventory.json \
  --output-dir outputs/paintings
```
单独运行单幅画作（例如 `C_1_1_1`）：
```bash
python scripts/infer_painting.py --paintings C_1_1_1 --gt-inventory configs/rit_gt_inventory.json
```

---

## 基准结果（RIT 丙烯体系）

| 评测域 | 核心指标（纯物理 KM 主轨） |
| :--- | :--- |
| 合成留出集（$n = 20{,}115$，先验编码网络） | 丰度 RMSE `0.0496`，MAE `0.0173`，Macro-$R^2$ `0.8435` |
| 配方已知混白样片（$n = 111$，环节一至三） | 二元丰度 RMSE `0.056` |
| 7 幅真实丙烯画（$n = 7$ 宏平均，环节一至四） | PSNR `35.57 dB`，SSIM `0.9522`，SAM `2.85°`，光谱 MAE `0.0178`，清单 Macro F1 `0.747` |

*（注：合成留出集的检出指标采用逐样本 0.05 阈值；真实画作清单采用 0.02 面积加权上报与白族合并后的族级匹配，精确率 P 为以官方主要颜料清单为参照的下界，二者口径不同，不作横向比较。）*

---

## 开源协议

基于 [MIT License](LICENSE) 发布。
