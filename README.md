# Tiny ImageNet Classification: NOVA IMS Deep Learning Group 07 (2026/27)

Multiclass image classification on 60,000 noisy and degraded Tiny ImageNet images (200 classes, 64x64 RGB) using pure TensorFlow and Keras.

## Group 07 Members

- Ana Carolina D'Água (20241773)
- Beatriz Calisto (20241746)
- Francisca Teixeira (20241702)
- João Panizzutti (20241624)
- Margarida Pereira (20241777)

## Deliverables

- `GROUP_7.ipynb`: Complete executed Python notebook (290 cells, 114/114 code cells executed with 0 errors and 55 rendered plots), keeping Group 07's cream/gold/brown styling and Table of Contents.
- `GROUP_7_report.pdf`: Scientific report in English (5 pages main text + Page 6 Bibliography, compiled from `report/GROUP_7_report.typ`).
- `GROUP_7.zip`: Moodle submission archive containing `GROUP_7.ipynb` and `GROUP_7_report.pdf`.
- `src/`: Modular training, evaluation, notebook-assembly, and Typst report scripts.
- `outputs/`: Saved validation/test CSV tables, JSON summaries, ablations, and 300-DPI figures (`outputs/figures/`).

## Held-Out Test Set Results (11,998 Images)

Single final model selected strictly on validation unflagged macro-F1 (no ensemble): **`12c_tl_convnext_large_224_ft_all`** (two-stage 100% fine-tuned `ConvNeXt-Large` at 224 px, `relabel_file_order`, no class weights, standard categorical cross-entropy, horizontal-flip TTA).

| Milestone Model | Test Acc | Macro-F1 | Bal. Acc | Top-5 | F1 (Unfl.) | Clean | Noisy | Blurry |
|---|---|---|---|---|---|---|---|---|
| Baseline CNN (`01_baseline`) | 12.8% | 0.070 | 0.087 | 30.9% | 0.075 | 13.8% | 12.5% | 8.6% |
| Best scratch CNN (`04b_cnn_random`) | 24.0% | 0.175 | 0.184 | 46.4% | 0.191 | 25.8% | 19.2% | 20.6% |
| Frozen EffNetB0 + recipe (`06_fe_recipe`) | 55.2% | 0.510 | 0.495 | 74.2% | 0.564 | 63.6% | 41.4% | 29.8% |
| Fine-tuned EffNetB0 100% (`08b`) | 61.2% | 0.568 | 0.554 | 78.7% | 0.627 | 66.5% | 53.2% | 44.4% |
| Frozen ConvNeXt-Small 160 px (`09_fe`) | 64.0% | 0.613 | 0.596 | 78.1% | 0.678 | 72.2% | 57.2% | 32.3% |
| Frozen ConvNeXt-Large 224 px (`09_fe`) | 71.5% | 0.691 | 0.671 | 82.0% | 0.766 | 78.9% | 69.0% | 39.8% |
| **Final ConvNeXt-Large 224 FT + TTA** | **76.9%** | **0.740** | **0.727** | **86.2%** | **0.818** | **80.9%** | **75.6%** | **59.8%** |

- Unflagged test accuracy: **83.7%**. Block-adjusted test accuracy: **83.6%**.
- 3-seed stability on held-out test set (seeds 42, 123, 456): accuracy **77.0% +/- 0.20%**, macro-F1 **0.7401 +/- 0.0017**, blurred accuracy **59.3% +/- 0.68%**.

## Running the Notebook

1. Place `data.zip` (or `tiny.zip`) inside `PROJECT_DIR` (default Google Drive folder `/content/drive/MyDrive/tiny_imagenet_classification` on Colab, or set `PROJECT_DIR` and `DATA_DIR` environment variables on a GPU server).
2. Open `GROUP_7.ipynb` and run all cells (`RETRAIN = False` loads saved checkpoints and outputs; set `RETRAIN = True` to train from scratch).
3. To reproduce the full GPU pipeline on Modal from scratch:

```bash
modal run src/modal_pipeline.py --stage prepare
modal run src/modal_pipeline.py --stage scratch
modal run src/modal_pipeline.py --stage features
modal run src/modal_pipeline.py --stage effb0
modal run src/modal_pipeline.py --stage convnext --backbones convnext_small,convnext_base
modal run src/modal_pipeline.py --stage convnext --backbones convnext_large
modal run src/modal_pipeline.py --stage select_tta
modal run src/modal_pipeline.py --stage seeds --seeds 123
modal run src/modal_pipeline.py --stage seeds --seeds 456
modal run src/modal_pipeline.py --stage eval
```
