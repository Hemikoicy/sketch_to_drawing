# Sketch to Drawing | Transformer-based Line Art Generation

An experimental computer vision project that adapts [StyTR²: Image Style Transfer with Transformers](https://arxiv.org/abs/2105.14576) to explore **sketch-to-line-art conversion**. The aim is to turn rough sketches into cleaner, uncolored illustrations while preserving the original structure and allowing the use of reference drawing styles.

Developed as part of my graduate research (2023–2025). This repository contains the archived experimental implementation and intermediate visual results, rather than a production-ready model.

**Technologies:** Python · PyTorch · Transformer · VGG · Computer Vision · TensorBoard

## Experimental results

<p align="center">
  <img src="./23200.jpg" alt="Intermediate training visualization 23200" width="85%">
  <img src="./23800.jpg" alt="Intermediate training visualization 23800" width="85%">
</p>

*Intermediate training visualizations from the original experiments (batch size: 2). From left to right: two style references, two content inputs, and two corresponding generated outputs.*

These examples were recorded during training and illustrate the experimental workflow. They are not results from an independent test set or a final trained model. No quantitative comparison or final benchmark is reported in this repository.

## Research approach

Conventional image style transfer focuses on combining the content of one image with the appearance of another. This project investigates whether a similar architecture can be adapted to monochrome drawings, where line structure and fine details are particularly important.

The implementation uses the following pipeline:

```
Content sketch ──► Patch embedding ──► Content encoder ──┐
                                                        ├──► Transformer decoder
Style reference ─► Patch embedding ──► Style encoder ───┘           │
                                                                   ▼
                                                          CNN image decoder
                                                                   │
                                                                   ▼
                                                            Generated image
```

A frozen VGG feature extractor is used during training to calculate perceptual and identity losses. Content-aware positional embeddings and attention layers allow the model to process spatial relationships across image patches.

### Implementation and research work

- Adapted the StyTR² image style transfer training pipeline for uncolored sketch and drawing images.
- Implemented filename-based pairing of content and style images, with an intended shared random seed for aligned cropping.
- Explored the weighting of content, style and identity losses to balance structural preservation and style transfer.
- Used intermediate training visualizations and TensorBoard loss logging to monitor experiments.
- Investigated deeper VGG feature layers and reference-conditioned line-art generation as research directions.

## Data preparation

The original experiments used uncolored image subsets derived from:

- [Anime Sketch Pairs from Tweets](https://www.kaggle.com/datasets/chaosinism/anime-sketch-pairs-from-tweets) — content images.
- [Anime Sketch Colorization Pair](https://www.kaggle.com/datasets/ktaebum/anime-sketch-colorization-pair) — style images.

The paired training loader in [`train.py`](./train.py) removes the `_paint` suffix from a style filename to locate the corresponding content image. Prepare matching filenames and ensure both files exist.

```text
data/
├── content/
│   └── example.png
└── style/
    └── example_paint.png
```

During training, images are loaded as RGB, resized to 512 × 512 and randomly cropped to 256 × 256 before conversion to tensors. The target application is uncolored drawing generation; the current network nevertheless accepts and produces three-channel images.

Datasets are not included. Consult the original dataset terms before downloading or redistributing images.

## Training configuration

The following are the defaults or fixed weights found in the committed training script, not a claim about the configuration of every historical experiment.

| Parameter | Value |
| --- | --- |
| Maximum iterations | 160,000 |
| Batch size (script default) | 8 |
| Initial learning rate argument | 5 × 10⁻⁴ |
| Optimizer | Adam |
| Content loss weight | 7.5 |
| Style loss weight | 9.0 |
| Pixel-level identity loss weight | 70 |
| Feature-level identity loss weight | 1 |
| Checkpoint interval | 10,000 iterations |

Training uses learning-rate warmup followed by decay. The transformer, image decoder and patch embedding modules are optimized; VGG feature extraction is frozen.

## Repository structure

| Path | Purpose |
| --- | --- |
| [`train.py`](./train.py) | Paired dataset loader, training loop, logging and checkpoints |
| [`test.py`](./test.py) | Reference-conditioned inference entry point |
| [`models/StyTR.py`](./models/StyTR.py) | Patch embedding, CNN decoder, VGG features and loss computation |
| [`models/transformer.py`](./models/transformer.py) | Content/style encoders, attention-based decoder and positional embedding |
| [`models/sampler.py`](./models/sampler.py) | Infinite sampling for iteration-based training |
| [`function.py`](./function.py) | Feature normalization and statistical utilities |
| [`imagehandle.py`](./imagehandle.py) | Utility for extracting the right half of paired images |
| [`strty2.ipynb`](./strty2.ipynb) | Historical experiment notebook |

## Reproducing the experiments

> **Reproducibility status:** the code is preserved as an experimental research snapshot. The commands below document the intended interfaces; they have not been re-run against the current repository. Some legacy code changes are needed before an end-to-end run.

The historical environment was Python 3.6, PyTorch 1.4.0 and torchvision 0.5.0 (CUDA 10.0), with Pillow, NumPy, SciPy, tqdm, tensorboardX and Matplotlib. A modern Python/PyTorch environment has not been validated for this snapshot.

### 1. Obtain weights

The original project referenced the following external checkpoint files. Their current availability and compatibility with this snapshot have not been re-verified.

| Weight | Historical download |
| --- | --- |
| VGG feature extractor | [Google Drive](https://drive.google.com/file/d/1BinnwM5AmIcVubr16tPTqxMjUCE8iu5M/view) |
| Patch embedding | [Google Drive](https://drive.google.com/file/d/1C3xzTOWx8dUXXybxZwmjijZN8SrC3e4B/view) |
| Image decoder | [Google Drive](https://drive.google.com/file/d/1fIIVMTA_tPuaAAFtqizr6sd1XV7CX6F9/view) |
| Transformer | [Google Drive](https://drive.google.com/file/d/1dnobsaLeE889T_LncCkAA2RkqzwsfHYy/view) |

Place the appropriate weights in `experiments/` or supply their paths explicitly. Training requires the VGG weights; inference additionally requires mutually compatible embedding, decoder and transformer checkpoints.

### 2. Training interface

```bash
python train.py \
  --content_dir data/content \
  --style_dir data/style \
  --vgg experiments/vgg_normalised.pth \
  --save_dir runs/line_art \
  --log_dir logs \
  --batch_size 2
```

The script saves intermediate image grids under `save_dir/test/`, separate model component checkpoints under `save_dir/`, and loss logs under `log_dir/`. A smaller batch size may be necessary depending on GPU memory.

### 3. Inference interface

```bash
python test.py \
  --content data/content/example.png \
  --style data/style/example_paint.png \
  --vgg experiments/vgg_normalised.pth \
  --decoder_path experiments/decoder_iter_160000.pth \
  --Trans_path experiments/transformer_iter_160000.pth \
  --embedding_path experiments/embedding_iter_160000.pth \
  --output output
```

The inference script also accepts `--content_dir` and `--style_dir` for combinations of images. It currently requires a style reference.

### Known reproduction issues

- The training script contains a hard-coded historical Google Colab import path and imports `random` as a function while calling `random.seed()`. Local module imports and the seed call need correction.
- CUDA device choices are hard-coded in parts of the implementation; a portable CPU/GPU selection is needed.
- The model currently returns an image and four losses, while the inference script expects only an image. The return contract must be reconciled.
- The historical April 2024 notes mention experiments extending VGG features to later layers, but the committed training script slices the encoder to 44 modules (through relu5-1). The later-layer experiment therefore needs separate verification.

## Limitations and next steps

- Validate the final checkpoint and reproduce inference on a held-out test set.
- Compare with the original StyTR² approach and establish quantitative evaluation criteria for line preservation and reference-style fidelity.
- Evaluate whether the loss weights and different VGG feature depths improve line details.
- Explore inference without a required reference image.
- Modernize dependencies and remove environment-specific assumptions.

These items are research and engineering follow-up directions, not completed results.

## 日本語概要

大学院で取り組んだ、Transformerを用いたスケッチから線画への変換に関する研究プロジェクトです。StyTR²をベースに、スケッチの構造を維持しながら参照画像の描画スタイルを反映することを目指し、学習データの前処理、損失関数の重み調整、学習・推論パイプラインの実装および実験を行いました。掲載画像は学習途中の出力例であり、最終的な定量評価や再現性の確認は今後の課題です。

## Acknowledgments

This project builds on the StyTR² research and implementation. See the [original paper](https://arxiv.org/abs/2105.14576) and [StyTR² repository](https://github.com/diyiiyiii/StyTR-2) for the underlying architecture. Dataset credits belong to their respective creators.

---

Documentation refreshed in December 2026 for clarity and reproducibility. The historical research code and experimental images remain unchanged.
