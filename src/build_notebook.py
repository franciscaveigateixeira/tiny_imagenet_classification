"""Build the final upgraded GROUP_7.ipynb directly from Group 07's base notebook
and our verified Modal GPU experiment outputs.

Preserves Group 07's warm cream (#FAF7F2), gold (#D4A017), and brown (#8B4513)
visual style, Table of Contents, and Part I-IV structure while:
  - Filling in João Panizzutti's student ID (20241624)
  - Fixing the DATA_DIR overwrite bug and supporting both data.zip and tiny.zip
  - Removing all out-of-scope items from Tabela_tecnicas_Grupo7.pdf
    (label smoothing, ECE / reliability diagram)
  - Adding Section 8.3 (5-fold StratifiedKFold OOF Logistic Regression audit)
  - Updating Section 22 (3-seed ablation without label smoothing on EffNetB0 + ConvNeXt-Base)
  - Adding Section 23.4-23.5 (ConvNeXt-Small/Base/Large @ 224px two-stage fine-tuning,
    validation flip-TTA check, and 3-seed stability check on the single winning model)
  - Updating all prose dynamically with exact verified numbers in clean human English.
"""

from __future__ import annotations

import csv
import json
import os
import statistics
from collections import defaultdict
from copy import deepcopy

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE_NB = os.path.join(ROOT, "group_repo", "pronto_a_entregar.ipynb")
OUT_DIR = os.path.join(ROOT, "outputs")
TARGET_NB = os.path.join(ROOT, "GROUP_7.ipynb")


def _md(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": text.splitlines(keepends=True),
    }


def _code(text: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": text.splitlines(keepends=True),
    }


def _set_src(cell: dict, text: str) -> None:
    cell["source"] = text.splitlines(keepends=True)
    if cell["cell_type"] == "code":
        cell["outputs"] = []
        cell["execution_count"] = None


def _load_json(name: str) -> dict:
    with open(os.path.join(OUT_DIR, name)) as f:
        return json.load(f)


def _load_csv_rows(name: str) -> list[dict]:
    with open(os.path.join(OUT_DIR, name)) as f:
        return list(csv.DictReader(f))


def _load_all_val_results() -> dict[str, dict]:
    merged = {}
    for fn in [
        "results_scratch.json",
        "results_features.json",
        "results_effb0.json",
        "results_convnext_small_base.json",
        "results_convnext_large.json",
    ]:
        p = os.path.join(OUT_DIR, fn)
        if os.path.exists(p):
            merged.update(json.load(open(p)))
    return merged


def _ablation_summary(csv_name: str) -> dict[tuple[str, bool], dict]:
    grp = defaultdict(list)
    for r in _load_csv_rows(csv_name):
        grp[(r["train_set"], r["class_weights"].lower() == "true")].append(r)
    out = {}
    for k, rs in grp.items():
        out[k] = {
            m: (
                statistics.mean(float(x[m]) for x in rs),
                statistics.stdev(float(x[m]) for x in rs) if len(rs) > 1 else 0.0,
            )
            for m in [
                "val_f1_unflagged",
                "val_accuracy",
                "val_macro_f1",
                "val_acc_clean",
                "val_acc_noisy",
                "val_acc_blurry",
            ]
        }
    return out


def build() -> None:
    nb = json.load(open(BASE_NB))
    cells = deepcopy(nb["cells"])

    # Clear stale Colab outputs so Modal L4 produces a fresh, uniform execution
    for c in cells:
        if c["cell_type"] == "code":
            c["outputs"] = []
            c["execution_count"] = None

    eda = _load_json("eda_summary.json")
    oof = _load_json("oof_audit_summary.json")
    tuner = _load_json("tuner_summary.json")
    tta = _load_json("tta_val_summary.json")
    err = _load_json("error_analysis_summary.json")
    val_res = _load_all_val_results()
    test_rows = {r["experiment"]: r for r in _load_csv_rows("test_results.csv")}
    ms_val = _load_csv_rows("multiseed_val.csv")
    ms_test = _load_csv_rows("multiseed_test.csv")
    per_cls = _load_csv_rows("per_class_test.csv")
    top_conf = _load_csv_rows("top_confusions.csv")
    ab_eff = _ablation_summary("ablation_efficientnetb0_160.csv")
    ab_cnx = _ablation_summary("ablation_convnext_base_224.csv")

    final_name = tta["best_experiment"]
    use_tta = bool(tta["use_tta"])
    best_cnn = max(["04a_cnn_hyperband", "04b_cnn_random"], key=lambda k: val_res[k]["val_f1_unflagged"])
    best_eff_ft = max(
        ["08a_tl_effb0_finetune_top30", "08b_tl_effb0_finetune_all"],
        key=lambda k: val_res[k]["val_f1_unflagged"],
    )
    f_test = test_rows[final_name]
    f_no_tta = test_rows.get(f"{final_name}_no_tta", f_test)
    frz_s160_test = test_rows["09_fe_convnext_small_160"]
    eff_ft_test = test_rows[best_eff_ft]
    eff_fe_test = test_rows["06_fe_recipe"]
    cnn_test = test_rows[best_cnn]
    base_test = test_rows["01_baseline"]

    # Sort per-class test rows by F1
    per_cls_sorted = sorted(per_cls, key=lambda r: float(r["f1-score"]))
    worst5 = per_cls_sorted[:5]
    best5 = per_cls_sorted[-5:][::-1]

    # Multi-seed summary stats
    ms_val_f1u = [float(r["val_f1_unflagged"]) for r in ms_val]
    ms_test_acc = [float(r["accuracy"]) for r in ms_test]
    ms_test_f1 = [float(r["macro_f1"]) for r in ms_test]
    ms_test_f1u = [float(r["f1_unflagged"]) for r in ms_test]
    ms_test_blur = [float(r["acc_blurry"]) for r in ms_test]

    def pct(x) -> str:
        return f"{float(x)*100:.1f}%"

    def f3(x) -> str:
        return f"{float(x):.3f}"

    def f4(x) -> str:
        return f"{float(x):.4f}"

    # -----------------------------------------------------------------
    # 1. Header, Title Card, TOC, How to Run (Cells 000, 003, 004, 005)
    # -----------------------------------------------------------------
    _set_src(
        cells[0],
        "<div style=\"background-color:#FAF7F2; color:#5A4634; padding:10px 15px; border-radius:8px; font-size:0.92em;\">"
        "<b>NOVA IMS Deep Learning (2026/27)</b> | Group 07 Final Submission Notebook | "
        "Reproducible on Google Colab or any GPU server via <code>PROJECT_DIR</code> and <code>DATA_DIR</code>."
        "</div>",
    )

    _set_src(
        cells[3],
        """<div style="background-color:#FAF7F2; color:#2B2B2B; padding:20px; border-radius:10px; border-left:8px solid #D4A017;">

# <span style="color:#2B2B2B;">**Deep Learning - Group Project**</span>

# <span style="color:#D4A017;">**"Tiny ImageNet Classification"**</span>

### <span style="color:#2B2B2B;">**Group 07**</span>

- **Ana Carolina D'Água** (20241773)
- **Beatriz Calisto** (20241746)
- **Francisca Teixeira** (20241702)
- **João Panizzutti** (20241624)
- **Margarida Pereira** (20241777)

<br>

#### <span style="color:#2B2B2B;">Bachelor's Degree in Data Science | Teachers: Mauro Castelli, Flávio Magalhães | 2026/27</span>

</div>""",
    )

    _set_src(
        cells[4],
        """<div style="background-color:#FAF7F2; color:#2B2B2B; padding:15px; border-radius:10px;">

<h4 style="color:#2B2B2B;"><b>Table of contents</b></h4>

**0. Introduction**

**PART I - Exploratory Data Analysis & Data-Quality Assessment**\\
**1. Setup and Loading of the Data**\\
**2. Metadata Integrity**
<ul style="margin-top:-10px;">
   2.1. Missing Values \\
   2.2. Duplicated Filenames \\
   2.3. Consistency Between <code>class_id</code> and <code>description</code> \\
   2.4. CSV vs. Image Folder
</ul>

**3. Class Distribution**\\
**4. Image-Level Integrity**\\
**5. Duplicate Images**\\
**6. Image-Quality Issues**
<ul style="margin-top:-10px;">
   6.1. Computing Quality Scores \\
   6.2. Heavy Colour Noise \\
   6.3. Blur \\
   6.4. Grayscale-Looking RGB Images \\
   6.5. Borders / Frames \\
   6.6. Near-Constant Images \\
   6.7. Exposure, Contrast and Colour Cast \\
   6.8. Overlap and Distribution Across Classes
</ul>

**7. Visual Inspection**\\
**8. Label Noise**
<ul style="margin-top:-10px;">
   8.1. Duplicates with Conflicting Labels \\
   8.2. Label Noise Revealed by the File Order \\
   8.3. Out-of-Fold Label Audit on Frozen ConvNeXt Embeddings
</ul>

**9. Summary of Findings and Decisions**

**PART II - Preprocessing**\\
**10. Applying the Data-Quality Decisions**\\
**11. Label Encoding**\\
**12. Train / Validation / Test Split**\\
**13. Class Weights**\\
**14. Image Input Pipeline**\\
**15. Data Augmentation**\\
**16. Preprocessing Summary**

**PART III - Modelling**\\
**17. Experimental Setup**
<ul style="margin-top:-10px;">
   17.1. Labels and Settings \\
   17.2. Callbacks and Compilation \\
   17.3. Training and Evaluation Function \\
   17.4. Visualising the Results \\
   17.5. Techniques Beyond the Core Lectures
</ul>

**18. Baseline CNN**\\
**19. Improving the CNN**
<ul style="margin-top:-10px;">
   19.1. Baseline with Data Augmentation \\
   19.2. Deeper CNN with Batch Normalization and Global Average Pooling \\
   19.3. Results
</ul>

**20. Hyperparameter Tuning of the CNN**
<ul style="margin-top:-10px;">
   20.0. Extending the Building Blocks \\
   20.1. Search Space and Hyperband \\
   20.2. Random Search \\
   20.3. Comparing the Two Searches \\
   20.4. Retraining the Winners on the Full Training Set
</ul>

**21. Transfer Learning - Feature Extraction**
<ul style="margin-top:-10px;">
   21.1. Pre-trained Backbones \\
   21.2. Extracting the Features \\
   21.3. Comparing the Backbones \\
   21.4. Effect of the Input Resolution
</ul>

**22. Testing the Data-Quality Decisions**\\
**23. Transfer Learning - Fine-Tuning**
<ul style="margin-top:-10px;">
   23.1. Stage 1 - Training the New Classifier (EfficientNetB0) \\
   23.2. Stage 2 - Fine-Tuning the Pre-Trained Base (EfficientNetB0) \\
   23.3. Extended Keras Applications Backbones and Resolution Scaling \\
   23.4. Two-Stage Fine-Tuning of ConvNeXt-Small, Base and Large (224 px) \\
   23.5. Test-Time Augmentation and 3-Seed Stability Check
</ul>

**24. Comparison of the Approaches and Final Model**

**PART IV - Evaluation and Error Analysis**\\
**25. Final Evaluation on the Test Set**\\
**26. Error Analysis**
<ul style="margin-top:-10px;">
   26.1. Performance per Class \\
   26.2. Most Frequent Confusions \\
   26.3. Examples of Wrong Predictions \\
   26.4. Errors and Label Noise \\
   26.5. Prediction Confidence Distribution
</ul>

**27. Conclusions**

</div>""",
    )

    _set_src(
        cells[5],
        """<div style="background-color:#FAF7F2; color:#2B2B2B; padding:15px; border-radius:10px;">

<h4 style="color:#2B2B2B;"><b>How to run this notebook</b></h4>

The notebook runs both on Google Colab with a GPU and on a standalone GPU server (all final training runs in this submission were executed on Modal NVIDIA L4, L40S, and H100 GPUs using TensorFlow 2.22 and Keras 3.16).

1. Place `data.zip` or `tiny.zip` (containing `images/`, `labels.csv`, and `README.txt`) inside `PROJECT_DIR` (on Colab: `/content/drive/MyDrive/tiny_imagenet_classification`).
2. Run all cells in order. On non-Colab machines, set `PROJECT_DIR` (holding `outputs/` and the dataset zip) and `DATA_DIR` (extracted dataset directory) as environment variables before launching Jupyter.
3. All artefacts are written to `PROJECT_DIR/outputs/`: `image_stats.csv`, `splits.csv`, `images_cache.npz`, `oof_label_audit.csv`, `features/*.npz`, `models/*.keras`, `models/*_log.csv`, `tuning/`, `ablation_*.csv`, `experiments.csv`, `multiseed_*.csv`, and `test_results.csv`.

With `RETRAIN = False` (Section 17.3), every experiment with saved artefacts in `outputs/` loads its saved model, logs, and metrics instead of retraining from scratch, so the full notebook executes top to bottom in under 15 minutes on a single GPU. Set `RETRAIN = True` (or delete a model's `.keras` and `_log.csv` files) to train from scratch.

Libraries used: Python 3.11, TensorFlow 2.22, Keras 3.16, KerasTuner, scikit-learn, pandas, NumPy, Matplotlib, seaborn, and Pillow, with random seed 42 (plus seeds 123 and 456 for the Section 23.5 stability check).

</div>""",
    )

    # -----------------------------------------------------------------
    # 2. Setup & Path Fix (Cells 011, 012)
    # -----------------------------------------------------------------
    _set_src(
        cells[11],
        """import os, shutil, zipfile

# Paths: Google Drive on Colab by default; on a GPU server set PROJECT_DIR and DATA_DIR
PROJECT_DIR = os.environ.get("PROJECT_DIR", "/content/drive/MyDrive/tiny_imagenet_classification")
DATA_DIR = os.environ.get("DATA_DIR", "/content/data")

# Extract the dataset once per session (supports both data.zip and tiny.zip layouts)
if not os.path.isdir(os.path.join(DATA_DIR, "images")):
    zip_candidates = [os.path.join(PROJECT_DIR, "data.zip"), os.path.join(PROJECT_DIR, "tiny.zip")]
    zip_path = next((p for p in zip_candidates if os.path.exists(p)), None)
    if zip_path is None:
        raise FileNotFoundError(f"No data.zip or tiny.zip found in {PROJECT_DIR}")
    os.makedirs(DATA_DIR, exist_ok=True)
    parent = os.path.dirname(DATA_DIR) or "."
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(parent)
    if os.path.isdir(os.path.join(parent, "images")) and not os.path.isdir(os.path.join(DATA_DIR, "images")):
        shutil.move(os.path.join(parent, "images"), os.path.join(DATA_DIR, "images"))
        for fname in ("labels.csv", "README.txt"):
            src = os.path.join(parent, fname)
            if os.path.exists(src):
                shutil.move(src, os.path.join(DATA_DIR, fname))

IMAGES_DIR = os.path.join(DATA_DIR, "images")
LABELS_CSV = os.path.join(DATA_DIR, "labels.csv")

print(len(os.listdir(IMAGES_DIR)), "images in", IMAGES_DIR)""",
    )

    _set_src(
        cells[12],
        """import gc
import hashlib
import inspect
import json
import os
import random
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from PIL import Image
from tqdm.auto import tqdm

try:
    import keras_tuner as kt
except ImportError:
    !pip install -q keras-tuner
    import keras_tuner as kt

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import normalize
from sklearn.utils.class_weight import compute_class_weight

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers
from tensorflow.keras.callbacks import (
    CSVLogger,
    EarlyStopping,
    ModelCheckpoint,
    ReduceLROnPlateau,
)
from tensorflow.keras.utils import to_categorical

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

# Respect DATA_DIR and PROJECT_DIR from Cell 011 (never overwrite env vars)
IMG_DIR = IMAGES_DIR
LABELS_PATH = LABELS_CSV
OUTPUT_DIR = os.path.join(PROJECT_DIR, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Plot palette matching Group 07 styling
GOLD, BROWN = "#D4A017", "#8B4513"


def show_grid(filenames, titles=None, ncols=8, size=1.9, suptitle=None):
    \"\"\"Display a grid of dataset images loaded from IMG_DIR.\"\"\"
    filenames = list(filenames)
    titles = [""] * len(filenames) if titles is None else list(titles)
    nrows = max(1, int(np.ceil(len(filenames) / ncols)))
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * size, nrows * size * 1.15))
    for ax in np.atleast_1d(axes).ravel():
        ax.axis("off")
    for ax, fname, title in zip(np.atleast_1d(axes).ravel(), filenames, titles):
        with Image.open(os.path.join(IMG_DIR, fname)) as im:
            ax.imshow(im.convert("RGB"))
        ax.set_title(str(title)[:24], fontsize=7)
    if suptitle:
        fig.suptitle(suptitle, fontsize=11)
    plt.tight_layout()
    plt.show()


print(f"TF {tf.__version__} | Keras {keras.__version__} | GPUs: {len(tf.config.list_physical_devices('GPU'))}")
print(f"DATA_DIR={DATA_DIR} | OUTPUT_DIR={OUTPUT_DIR}")""",
    )

    # -----------------------------------------------------------------
    # 3. Clean label_smoothing mentions in Sections 8, 9, 17, 18, 21
    # -----------------------------------------------------------------
    _set_src(
        cells[117],
        f"""<div style="background-color:#FFF4C2; color:#2B2B2B; padding:15px; border-radius:10px; border-left:4px solid #8B4513;">
<h4 style="color:#8B4513;">Key observations:</h4>

<font color='#B8860B'>Detect</font>

- Conflicting exact duplicates: **{eda['n_exact_dup_images']} images ({eda['n_exact_dup_conflicting_groups']} pairs)**.
- File-order detector (Section 8.2): **{eda['n_file_order_suspect']:,} images (8.1%)** have a label that differs from both immediate neighbours while the two neighbours agree with each other.
- Cross-validated out-of-fold (OOF) Logistic Regression on frozen ConvNeXt-Large embeddings (Section 8.3, training split only): independently confirms the file-order suspects and flags **{oof['n_oof_only_suspect_train']}** additional non-isolated training candidates ({pct(oof['oof_only_share_of_train'])} of train, bringing total flagged training images to **{oof['total_flagged_train']:,}** or {pct(oof['total_flagged_share'])}).

<font color='#B8860B'>Investigate</font>

- On the {oof['n_file_order_suspect_train']:,} file-order suspect training images, the 5-fold OOF classifier agrees with the given label only **{pct(oof['fo_suspect_oof_agrees_given'])}** of the time and agrees with the surrounding block class **{pct(oof['fo_suspect_oof_agrees_block'])}** of the time. This confirms without using any external model or AI judge that sandwiched file-order labels are corrupted and that the surrounding block gives the true class.
- The suspect-label share falls monotonically with class size: **{pct(eda['file_order_suspect_by_tier']['small'])}** in the small tier, **{pct(eda['file_order_suspect_by_tier']['medium-low'])}** in medium-low, **{pct(eda['file_order_suspect_by_tier']['medium-high'])}** in medium-high, and **{pct(eda['file_order_suspect_by_tier']['large'])}** in the large tier. Small classes are both smaller and 4.4x noisier.
- Clean, noisy, and blurred images have nearly identical suspect-label rates (8.0%, 8.1%, and 8.3%), so label noise and image corruptions were injected independently.

<font color='#B8860B'>Decide</font>

- Remove the {eda['n_exact_dup_images']} conflicting exact duplicates before splitting (Section 10).
- Keep and flag `suspect_label` rather than discarding rows blindly. In Section 22 we test five training-label variants (given, drop file-order suspects, relabel file-order suspects, plus adding OOF-only drops or relabels) across 3 seeds on two backbones.
- Validation and test labels are never modified. We report both full validation macro-F1 and unflagged validation macro-F1 (excluding file-order suspects) so model selection is less distorted by mislabelled validation examples.

</div>""",
    )

    _set_src(
        cells[120],
        """summary = pd.DataFrame([
    ["Corrupted / unreadable files", "Full decoding with PIL", int((~df["readable"]).sum()), "None found"],
    ["Wrong image size", "PIL width/height", int(((df["width"] != 64) | (df["height"] != 64)).sum()), "None found"],
    ["Grayscale-mode images (L)", "PIL mode", int(df["is_gray_mode"].sum()), "Keep, convert to RGB"],
    ["Grayscale-looking RGB images", "channel_diff", int(df["is_gray_rgb"].sum()), "Keep"],
    ["Exact duplicates (conflicting labels)", "MD5 + class_id", int(n_conflict_exact), "Remove all copies before splitting"],
    ["dHash near-duplicate groups", "dHash + pixel difference", int(len(near_only)), "False positives; do not remove"],
    ["Heavy colour noise", "chroma_noise", int(df["is_noisy"].sum()), "Keep; stratify split; evaluate separately"],
    ["Strong blur", "laplacian_var", int(df["is_blurry"].sum()), "Keep; stratify split; evaluate separately"],
    ["Borders / frames", "frame_sides", int(df["has_frame"].sum()), "Keep, flag for error analysis"],
    ["Near-constant images", "pixel_std", int(df["is_blank"].sum()), "None found"],
    ["Exposure / contrast / colour-cast outliers", "IQR rule", int(df["is_exposure_outlier"].sum()), "Keep (natural photos, Section 6.7)"],
    ["Class imbalance (ratio 5.08, 4 tiers)", "value_counts", 200, "Stratified split, test class weights, macro-F1"],
    ["Grain noise (luma)", "luma_noise", None, "Score discarded (no bimodal separation)"],
    ["Suspect labels (file order)", "label differs from both neighbours", int(df["suspect_label"].sum()), "Keep, flag; test drop vs relabel in Section 22"],
    ["Additional OOF suspect labels", "5-fold OOF LogisticRegression on ConvNeXt", int(oof_summary["n_oof_only_suspect_train"]), "Validate file-order signal; test in Section 22"],
], columns=["Issue", "Detection method", "# cases", "Decision"])
summary""",
    )

    _set_src(
        cells[121],
        """<div style="background-color:#FAF7F2; color:#2B2B2B; padding:15px; border-radius:10px;">

| Decision | Reason |
|---|---|
| Convert grayscale to RGB | Models expect 3 channels; these images are valid, and grayscale photos can also appear at test time. |
| Remove conflicting duplicates | We cannot know the right label, and keeping them would leak identical images across splits or corrupt ground truth. |
| Do not remove dHash groups | Images sharing a dHash are distinct photographs (mean pixel difference 74.9/255). |
| Keep noisy and blurred images | They make up 30.1% of the data and objects remain classifiable; removing them hurts blurred accuracy sharply (Section 22). |
| Stratify by class and degradation | Every split receives the exact same share of clean, noisy, and blurry images per class. |
| Keep exposure / contrast outliers | They belong to one continuous distribution of real photos (night scenes, studio shots, bright objects). |
| Keep framed images | The target object remains visible, and borders are a natural variation. |
| Stratified split + macro-F1 + test class weights | Imbalance ratio is 5.08; macro-F1 weights every class equally, and balanced class weights are tested in Section 22. |
| Flag suspect labels + test relabelling | 8.1% of labels are sandwiched anomalies concentrated in small classes (20.5%). Removing them shrinks small classes further, so we compare given, drop, relabel, and OOF variants experimentally in Section 22. |

</div>""",
    )

    _set_src(
        cells[152],
        """Here we build and compare models under one shared experimental protocol:

- **Training data:** the 64% training split (38,392 images) from Section 12.
- **Model selection:** every choice (architecture, hyperparameters, data-quality recipe, backbone, resolution, unfreezing depth, and TTA) is decided strictly on the 16% validation split (9,598 images).
- **Test set:** never touched in Part III. Evaluated once in Part IV.

We progress from simple to strong in six steps:
1. Baseline CNN from scratch (Section 18).
2. Data augmentation and a deeper CNN with Batch Normalization and Global Average Pooling (Section 19).
3. Hyperparameter tuning with KerasTuner Hyperband and Random Search (Section 20).
4. Frozen pre-trained feature extraction and resolution scaling (Section 21).
5. 3-seed ablation of data-quality decisions on two backbones (Section 22).
6. Two-stage fine-tuning of EfficientNetB0 and ConvNeXt-Small/Base/Large at 224 px, plus validation flip-TTA and a 3-seed stability check on the winning single model (Section 23).""",
    )

    _set_src(
        cells[156],
        """- **One-hot labels** with standard categorical cross-entropy (`CategoricalCrossentropy()`).
- **Up to 40 epochs** for scratch CNNs and linear heads, and up to 8 (Stage 1) / 15-20 (Stage 2) epochs for end-to-end fine-tuning; `EarlyStopping` selects the best checkpoint.
- **Unflagged validation macro-F1:** macro-F1 computed on the validation images without a file-order `suspect_label` (8,801 of 9,598 images). Using unflagged macro-F1 prevents the 8.1% mislabelled validation rows from distorting model selection while keeping the validation labels untouched.""",
    )

    _set_src(
        cells[159],
        """Every training run uses standard Keras callbacks:

| Callback | Configuration | Purpose |
|---|---|---|
| `EarlyStopping` | patience 4 (scratch) or 2-3 (transfer), `restore_best_weights=True` | Stops when validation stops improving and restores the best weights |
| `ReduceLROnPlateau` | factor 0.5, patience 2, `min_lr=1e-6` | Lowers learning rate on plateaus for finer convergence |
| `CSVLogger` | `outputs/models/<name>_log.csv` | Records full per-epoch loss, accuracy, top-5, and learning rate |
| `ModelCheckpoint` | `save_best_only=True` | Persists the best `.keras` checkpoint to disk |

**Why Stage 2 fine-tuning monitors `val_accuracy` while Stage 1 and scratch CNNs monitor `val_loss`.** Because 8.1% of validation labels are uncleaned by design, once a fine-tuned pretrained network sharpens its predictions past epoch 1, cross-entropy penalty (`-log p`) on those mislabelled validation rows grows faster than loss drops on clean rows. In our Stage 2 diagnostic run on EfficientNetB0, stopping on `val_loss` restored epoch 1 and forfeited +1.9 points of validation accuracy, whereas stopping Stage 1 on `val_loss` prevented the frozen head from memorizing training label noise before unfreezing. Stage 1 therefore stops on `val_loss` (patience 2) and Stage 2 monitors `val_accuracy` (`mode="max"`).

Models are compiled with Adam, standard categorical cross-entropy, accuracy, and top-5 accuracy (standard on 200-class ImageNet subsets). Stage 2 fine-tuning adds gradient clipping (`clipnorm=1.0`).""",
    )

    _set_src(
        cells[160],
        """def get_callbacks(name, patience=4, monitor="val_loss"):
    \"\"\"Standard Keras callbacks: early stopping, plateau LR decay, CSV log, and best checkpoint.\"\"\"
    mode = "max" if "acc" in monitor else "min"
    return [
        EarlyStopping(monitor=monitor, patience=patience, restore_best_weights=True, mode=mode),
        ReduceLROnPlateau(monitor=monitor, factor=0.5, patience=2, min_lr=1e-6, mode=mode),
        CSVLogger(os.path.join(MODELS_DIR, f"{name}_log.csv")),
        ModelCheckpoint(
            os.path.join(MODELS_DIR, f"{name}.keras"),
            monitor=monitor,
            save_best_only=True,
            mode=mode,
        ),
    ]


def compile_model(model, lr=1e-3, clipnorm=None):
    \"\"\"Compile with Adam, standard categorical cross-entropy, accuracy, and top-5 accuracy.\"\"\"
    opt_kwargs = {"learning_rate": lr}
    if clipnorm is not None:
        opt_kwargs["clipnorm"] = clipnorm
    model.compile(
        optimizer=keras.optimizers.Adam(**opt_kwargs),
        loss=keras.losses.CategoricalCrossentropy(),
        metrics=["accuracy", keras.metrics.TopKCategoricalAccuracy(k=5, name="top5")],
    )
    return model""",
    )

    _set_src(
        cells[163],
        """RETRAIN = False   # False: reuse saved checkpoints, logs, and metrics in outputs/

EXPERIMENTS_CSV = os.path.join(OUTPUT_DIR, "experiments.csv")
results = {}
if os.path.exists(EXPERIMENTS_CSV):
    for row in pd.read_csv(EXPERIMENTS_CSV).to_dict("records"):
        results[row["experiment"]] = row
for stage_json in sorted(
    f for f in os.listdir(OUTPUT_DIR) if f.startswith("results_") and f.endswith(".json")
):
    results.update(json.load(open(os.path.join(OUTPUT_DIR, stage_json))))

histories = {}
val_masks = {d: (val["degradation"].values == d) for d in ["clean", "noisy", "blurry"]}


def top_k_accuracy(probs, y, k=5):
    \"\"\"Share of images whose true class is among the top k predicted probabilities.\"\"\"
    return float((np.argsort(probs, axis=1)[:, -k:] == y[:, None]).any(axis=1).mean())


def evaluate_probs(probs, y, unflagged):
    \"\"\"Validation metrics from predicted probabilities.\"\"\"
    pred = probs.argmax(axis=1)
    return {
        "accuracy": float((pred == y).mean()),
        "macro_f1": float(f1_score(y, pred, average="macro")),
        "top5": top_k_accuracy(probs, y),
        "acc_unflagged": float((pred[unflagged] == y[unflagged]).mean()),
        "f1_unflagged": float(f1_score(y[unflagged], pred[unflagged], average="macro")),
    }


def run_experiment(
    name,
    model,
    X_tr=None,
    y_tr=None,
    X_v=None,
    class_weight=None,
    epochs=MAX_EPOCHS,
    batch_size=BATCH_SIZE,
    patience=4,
    monitor="val_loss",
    notes="",
):
    \"\"\"Train a model or load its saved checkpoint/history, then record validation metrics.\"\"\"
    X_tr = X_train if X_tr is None else X_tr
    y_tr = y_train_oh if y_tr is None else y_tr
    X_v = X_val if X_v is None else X_v
    model_path = os.path.join(MODELS_DIR, f"{name}.keras")
    log_path = os.path.join(MODELS_DIR, f"{name}_log.csv")

    if (not RETRAIN) and os.path.exists(model_path) and os.path.exists(log_path) and (name in results):
        histories[name] = pd.read_csv(log_path).to_dict("list")
        r = results[name]
        print(
            f"{name}: loaded cached checkpoint | val_acc={r['val_accuracy']:.4f} | "
            f"val_f1={r['val_macro_f1']:.4f} | val_f1_unfl={r['val_f1_unflagged']:.4f}"
        )
        return None

    if (not RETRAIN) and os.path.exists(model_path) and os.path.exists(log_path):
        print(f"{name}: loading saved model to evaluate (RETRAIN = False)")
        model = keras.models.load_model(model_path)
        history = pd.read_csv(log_path).to_dict("list")
        minutes = results.get(name, {}).get("minutes", np.nan)
    else:
        start = time.time()
        history = model.fit(
            X_tr,
            y_tr,
            validation_data=(X_v, y_val_oh),
            epochs=epochs,
            batch_size=batch_size,
            class_weight=class_weight,
            callbacks=get_callbacks(name, patience=patience, monitor=monitor),
            verbose=2,
        ).history
        minutes = (time.time() - start) / 60.0

    probs = model.predict(X_v, batch_size=256, verbose=0)
    metrics = evaluate_probs(probs, y_val, val_unflagged)
    best_ep = int(np.argmax(history["val_accuracy"])) + 1 if "acc" in monitor else int(np.argmin(history["val_loss"])) + 1

    results[name] = {
        "experiment": name,
        **{f"val_{k}": v for k, v in metrics.items()},
        "best_epoch": best_ep,
        "epochs_run": len(history["loss"]),
        "params": int(model.count_params()),
        "minutes": round(float(minutes), 2) if not np.isnan(minutes) else np.nan,
        "notes": notes,
    }
    histories[name] = history
    pd.DataFrame(results.values()).to_csv(EXPERIMENTS_CSV, index=False)
    return model""",
    )

    _set_src(
        cells[166],
        """def plot_history(name, monitor="val_loss"):
    \"\"\"Plot training and validation loss and accuracy with the best epoch marked.\"\"\"
    h = histories[name]
    epochs = np.arange(1, len(h["loss"]) + 1)
    best = (int(np.argmax(h["val_accuracy"])) + 1) if "acc" in monitor else (int(np.argmin(h["val_loss"])) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(14, 4))
    for ax, metric in zip(axes, ["loss", "accuracy"]):
        ax.plot(epochs, h[metric], color=GOLD, linewidth=2, label=f"Training {metric}")
        ax.plot(epochs, h[f"val_{metric}"], color=BROWN, linewidth=2, label=f"Validation {metric}")
        ax.axvline(best, color="#444444", linestyle="--", label=f"Best epoch: {best}")
        ax.set_xlabel("Epoch")
        ax.set_title(f"{name}: {metric}")
        ax.legend(frameon=False)
    plt.tight_layout()
    plt.show()


def show_results():
    \"\"\"Return all recorded validation experiments sorted by unflagged validation macro-F1.\"\"\"
    table = pd.DataFrame(results.values()).sort_values("val_f1_unflagged", ascending=False)
    return table.reset_index(drop=True).round(4)""",
    )

    _set_src(
        cells[168],
        """Every modelling choice stays inside TensorFlow/Keras and the course curriculum: scratch CNNs, simple augmentation, Dropout, L1/L2, Batch Normalization, Global Average Pooling, standard Keras callbacks (`EarlyStopping`, `ReduceLROnPlateau`, `ModelCheckpoint`), KerasTuner (Hyperband and Random Search), `StratifiedKFold`, class-weight testing, and two-stage transfer learning with frozen and fine-tuned `keras.applications` backbones. All models train as single networks with standard categorical cross-entropy and plain softmax probability histograms.

The table below lists the small practical extensions that go beyond the exact lecture examples and explains why each was needed:

| Technique | Section | Justification |
|---|---|---|
| `ReduceLROnPlateau` and `ModelCheckpoint` | 17.2 | Standard Keras callbacks taught in the Callbacks slides; LR decay helped scratch CNNs and fine-tuned backbones converge cleanly, while checkpointing preserved the best weights on disk. |
| Mixed precision (`mixed_bfloat16`) | 21-25 | Compute optimisation that halves GPU memory and roughly doubles throughput on L40S/H100 while keeping the softmax output layer in `float32`. |
| Pre-computed frozen embeddings + linear probe | 21, 22, 23.3 | Identical to Lecture 17 frozen transfer learning, passing each image through the frozen base once so 11 backbones and 66 ablation runs finish in minutes. |
| Extended `keras.applications` backbones (ConvNeXt family) | 21, 23.3, 23.4 | Lecture 17 demonstrated VGG16 and Xception; we apply the same two-stage workflow to MobileNetV2, EfficientNet(V2), ResNetV2, and ConvNeXt-Tiny/Small/Base/Large. |
| Full-backbone fine-tuning vs. top-30% unfreezing | 23.2, 23.4 | Lecture 17 unfreezes the top block; because our inputs are 64 px upsampled with heavy blur and noise, we test top-30% against 100% unfreezing on four backbones. |
| Immerkaer noise and Laplacian blur scores, MD5/dHash | 5, 6 | Standard image-quality and hashing checks to quantify duplicates, colour noise, and blur across 60,000 images. |
| File-order detector + 5-fold OOF Logistic Regression | 8.2, 8.3 | File-order blocks expose sandwiched mislabelled images; 5-fold `StratifiedKFold` Logistic Regression on frozen ConvNeXt train embeddings independently verifies them without leakage. |
| Horizontal-flip Test-Time Augmentation (TTA) | 23.5 | Averages predictions of each image and its horizontal mirror (matching training augmentation); kept only after improving validation macro-F1. |
| 3-seed stability check on the single final model | 22, 23.5 | Measures run-to-run variance across seeds 42, 123, and 456 for one single model (no ensemble). |
| Top-5 accuracy and Spearman rank correlation | 17, 26.1 | Standard 200-class near-miss metric and non-parametric rank correlation linking per-class F1 to class size and noise rate. |""",
    )

    _set_src(
        cells[170],
        """The first model is a simple CNN with two convolutional blocks. It sets a reference point that every later change must beat. To isolate each change one at a time, the baseline uses no data augmentation and no class weights.""",
    )

    _set_src(
        cells[222],
        """Each backbone is evaluated at the same resolution (160 px), with the same linear classifier, standard categorical cross-entropy, no class weights, given labels, and the same validation split. Only the pre-trained base changes.""",
    )

    _set_src(
        cells[239],
        """Feature extraction cannot adapt the pre-trained filters to 64 px upsampled, noisy, and blurred images. Fine-tuning unfreezes part or all of the base and trains it jointly with the classifier in two stages (Lecture 17):

1. **Stage 1 (frozen base):** train the new 200-class classifier at learning rate `1e-3` so random classifier weights do not send destructive gradients into the pre-trained filters.
2. **Stage 2 (unfrozen base):** unfreeze either the top 30% or 100% of the base layers (keeping Batch Normalization layers frozen in inference mode) and train with a 10x to 50x lower learning rate and gradient clipping (`clipnorm=1.0`).

Training labels follow the winning Section 22 recipe (`relabel_file_order`, no class weights, standard categorical cross-entropy).""",
    )

    # -----------------------------------------------------------------
    # 4. Update Scratch CNN Takeaways (Cells 179, 185, 190, 192, 200, 203, 206, 209, 211)
    # -----------------------------------------------------------------
    r01, r02, r03 = val_res["01_baseline"], val_res["02_baseline_aug"], val_res["03_deeper_cnn"]
    r04a, r04b = val_res["04a_cnn_hyperband"], val_res["04b_cnn_random"]

    _set_src(
        cells[179],
        f"""<div style="background-color:#FFF4C2; color:#2B2B2B; padding:15px; border-radius:10px; border-left:4px solid #8B4513;">
<h4 style="color:#8B4513;">Analysis of the baseline:</h4>

At its best epoch ({int(r01['best_epoch'])} of {int(r01['epochs_run'])}), the baseline reaches **{pct(r01['val_accuracy'])}** validation accuracy, **{f3(r01['val_macro_f1'])}** macro-F1 (**{f3(r01['val_f1_unflagged'])}** unflagged), and **{pct(r01['val_top5'])}** top-5 accuracy (against 0.5% random chance). Macro-F1 trails accuracy sharply because the classifier defaults toward large classes while missing small ones.

The network overfits quickly because **2,097,280 of its {int(r01['params']):,} parameters (98%)** sit in the Dense layer right after `Flatten`, whereas the two convolutional blocks contain fewer than 20,000 parameters. Next we add data augmentation to curb overfitting and replace `Flatten` with four Conv-BatchNorm blocks plus Global Average Pooling.

</div>""",
    )

    _set_src(
        cells[185],
        f"""<div style="background-color:#FFF4C2; color:#2B2B2B; padding:15px; border-radius:10px; border-left:4px solid #8B4513;">
<h4 style="color:#8B4513;">Effect of data augmentation:</h4>

| Metric | `01_baseline` | `02_baseline_aug` |
|---|---|---|
| Validation accuracy | {pct(r01['val_accuracy'])} | **{pct(r02['val_accuracy'])}** |
| Validation macro-F1 | {f3(r01['val_macro_f1'])} | **{f3(r02['val_macro_f1'])}** |
| Validation top-5 | {pct(r01['val_top5'])} | **{pct(r02['val_top5'])}** |
| Accuracy (unflagged) | {pct(r01['val_acc_unflagged'])} | **{pct(r02['val_acc_unflagged'])}** |
| Macro-F1 (unflagged) | {f3(r01['val_f1_unflagged'])} | **{f3(r02['val_f1_unflagged'])}** |
| Best epoch / epochs run | {int(r01['best_epoch'])} / {int(r01['epochs_run'])} | {int(r02['best_epoch'])} / {int(r02['epochs_run'])} |
| Training time (L4) | {r01['minutes']:.1f} min | {r02['minutes']:.1f} min |

With the exact same architecture, simple data augmentation lifts macro-F1 by **+28.6%** ({f3(r01['val_macro_f1'])} to {f3(r02['val_macro_f1'])}) and removes the rapid memorisation seen in the baseline. The network now underfits because two shallow convolutional layers lack capacity to separate 200 object classes.

</div>""",
    )

    _set_src(
        cells[190],
        f"""<div style="background-color:#FFF4C2; color:#2B2B2B; padding:15px; border-radius:10px; border-left:4px solid #8B4513;">
<h4 style="color:#8B4513;">Effect of depth, Batch Normalization and Global Average Pooling:</h4>

Replacing `Flatten` with four `Conv2D -> BatchNormalization -> ReLU -> MaxPooling2D` blocks and `GlobalAveragePooling2D` cuts the parameter count by **76%** ({int(r01['params']):,} down to **{int(r03['params']):,}**) while lifting validation accuracy to **{pct(r03['val_accuracy'])}**, macro-F1 to **{f3(r03['val_macro_f1'])}** (**{f3(r03['val_f1_unflagged'])}** unflagged), and top-5 accuracy to **{pct(r03['val_top5'])}**. Validation loss is still decreasing at epoch {int(r03['best_epoch'])}/40, showing that the compact network is capacity-limited rather than overfitting.

</div>""",
    )

    _set_src(
        cells[192],
        f"""<div style="background-color:#FFF4C2; color:#2B2B2B; padding:15px; border-radius:10px; border-left:4px solid #8B4513;">
<h4 style="color:#8B4513;">Summary of Section 19:</h4>

| Experiment | Main change | Val. accuracy | Val. macro-F1 | Val. top-5 | Parameters | Diagnosis |
|---|---|---|---|---|---|---|
| `01_baseline` | 2-block CNN | {pct(r01['val_accuracy'])} | {f3(r01['val_macro_f1'])} | {pct(r01['val_top5'])} | {r01['params']/1e6:.2f} M | Overfitting |
| `02_baseline_aug` | + simple augmentation | {pct(r02['val_accuracy'])} | {f3(r02['val_macro_f1'])} | {pct(r02['val_top5'])} | {r02['params']/1e6:.2f} M | Underfitting |
| `03_deeper_cnn` | + 4 Conv-BN blocks + GAP | **{pct(r03['val_accuracy'])}** | **{f3(r03['val_macro_f1'])}** | **{pct(r03['val_top5'])}** | **{r03['params']/1e6:.2f} M** | Underfitting |

Because `03_deeper_cnn` improves every metric with four times fewer parameters and remains capacity-limited, Section 20 tunes its width, depth, dropout, weight decay, and learning rate systematically with KerasTuner.

</div>""",
    )

    # Make Hyperband & RandomSearch cells reuse saved trials when RETRAIN = False
    _set_src(
        cells[200],
        """TUNING_DIR = os.path.join(OUTPUT_DIR, "tuning")
os.makedirs(TUNING_DIR, exist_ok=True)
search_cbs = [EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)]

# 40% stratified subset for faster Hyperband screening
idx_sub, _ = train_test_split(np.arange(len(y_train)), train_size=0.4, stratify=y_train, random_state=SEED)
X_tune, y_tune = X_train[idx_sub], y_train_oh[idx_sub]

hb = kt.Hyperband(
    hypermodel,
    objective="val_accuracy",
    max_epochs=9,
    factor=3,
    hyperband_iterations=1,
    seed=SEED,
    max_consecutive_failed_trials=10,
    directory=TUNING_DIR,
    project_name="cnn_hyperband",
    overwrite=RETRAIN,
)
if RETRAIN or len(hb.oracle.trials) == 0:
    hb.search(X_tune, y_tune, validation_data=(X_val, y_val_oh), batch_size=BATCH_SIZE, callbacks=search_cbs, verbose=1)
else:
    print(f"Loaded {len(hb.oracle.trials)} completed Hyperband trials from {TUNING_DIR}/cnn_hyperband.")""",
    )

    _set_src(
        cells[203],
        """rs = kt.RandomSearch(
    hypermodel,
    objective="val_accuracy",
    max_trials=10,
    seed=SEED,
    directory=TUNING_DIR,
    project_name="cnn_random_search",
    overwrite=RETRAIN,
)
if RETRAIN or len(rs.oracle.trials) == 0:
    rs.search(X_train, y_train_oh, validation_data=(X_val, y_val_oh), epochs=12, batch_size=BATCH_SIZE, callbacks=search_cbs, verbose=1)
else:
    print(f"Loaded {len(rs.oracle.trials)} completed RandomSearch trials from {TUNING_DIR}/cnn_random_search.")""",
    )

    _set_src(
        cells[209],
        """hb_best = hb.get_best_hyperparameters(1)[0]
rs_best = rs.get_best_hyperparameters(1)[0]

for name, best_hp in [("04a_cnn_hyperband", hb_best), ("04b_cnn_random", rs_best)]:
    keras.backend.clear_session()
    keras.utils.set_random_seed(SEED)
    config = {k: v for k, v in best_hp.values.items() if not k.startswith("tuner/")}
    print(f"\\n{name}: {config}")
    run_experiment(name, hypermodel(best_hp), notes=f"tuned CNN: {config}")
    plot_history(name)

show_results().head(8)""",
    )

    hb_cfg = tuner["hyperband_best"]
    rs_cfg = tuner["random_best"]
    _set_src(
        cells[211],
        f"""<div style="background-color:#FFF4C2; color:#2B2B2B; padding:15px; border-radius:10px; border-left:4px solid #8B4513;">
<h4 style="color:#8B4513;">Results of the hyperparameter tuning:</h4>

| Metric | `03_deeper_cnn` | `04a_cnn_hyperband` | `04b_cnn_random` |
|---|---|---|---|
| Validation accuracy | {pct(r03['val_accuracy'])} | {pct(r04a['val_accuracy'])} | **{pct(r04b['val_accuracy'])}** |
| Validation macro-F1 | {f3(r03['val_macro_f1'])} | {f3(r04a['val_macro_f1'])} | **{f3(r04b['val_macro_f1'])}** |
| Validation top-5 | {pct(r03['val_top5'])} | {pct(r04a['val_top5'])} | **{pct(r04b['val_top5'])}** |
| Macro-F1 (unflagged) | {f3(r03['val_f1_unflagged'])} | {f3(r04a['val_f1_unflagged'])} | **{f3(r04b['val_f1_unflagged'])}** |
| Parameters | **{r03['params']/1e6:.2f} M** | {r04a['params']/1e6:.2f} M | {r04b['params']/1e6:.2f} M |
| Best epoch / epochs run | {int(r03['best_epoch'])} / {int(r03['epochs_run'])} | {int(r04a['best_epoch'])} / {int(r04a['epochs_run'])} | {int(r04b['best_epoch'])} / {int(r04b['epochs_run'])} |
| Training time (L4) | {r03['minutes']:.1f} min | {r04a['minutes']:.1f} min | {r04b['minutes']:.1f} min |

**Search winners.** Hyperband ({tuner['hyperband_trials']} trials on 40% of train, max 9 epochs) selected filters `{hb_cfg['filters']}`, `{hb_cfg['convs_per_block']}` convolutions per block, `{hb_cfg['dense_units']}` dense units, dropout `{hb_cfg['dropout']:.1f}`, `l1={hb_cfg['l1']}`, `l2={hb_cfg['l2']}`, and `lr={hb_cfg['learning_rate']:.4g}`. Random Search ({tuner['random_trials']} trials on 100% of train, max 12 epochs) selected the wider `{rs_cfg['filters']}` network, `{rs_cfg['convs_per_block']}` conv per block, `{rs_cfg['dense_units']}` dense units, dropout `{rs_cfg['dropout']:.1f}`, no L1/L2, and `lr={rs_cfg['learning_rate']:.4g}`.

Retrained for 40 epochs on the full training split, **`04b_cnn_random`** outperforms `04a_cnn_hyperband` by +0.0276 unflagged macro-F1 (**{f3(r04b['val_f1_unflagged'])}** vs {f3(r04a['val_f1_unflagged'])}) and raises macro-F1 by **+74%** over `03_deeper_cnn`. On a 200-class noisy task, short 9-epoch brackets on a 40% subset favoured heavier regularisation, whereas full-data screening let the wider `64-128-256-512` network with low dropout win.

Even after 33 tuning trials and 40 full epochs, the best scratch CNN stops at **{f3(r04b['val_macro_f1'])}** macro-F1 ({pct(r04b['val_accuracy'])} accuracy). With an average of only 192 training images per class and 30% degraded inputs, learning rich visual features from random initialisation hits a hard ceiling, motivating transfer learning in Section 21.

</div>""",
    )

    # -----------------------------------------------------------------
    # 5. Update Section 21 (Cells 214, 220, 223, 225, 228, 229)
    # -----------------------------------------------------------------
    _set_src(
        cells[214],
        """if tf.config.list_physical_devices("GPU"):
    try:
        keras.mixed_precision.set_global_policy("mixed_bfloat16")
    except Exception:
        keras.mixed_precision.set_global_policy("mixed_float16")
print("Precision policy:", keras.mixed_precision.global_policy().name)""",
    )
    r_mob = val_res["05_fe_mobilenetv2_160"]
    r_eb0_96 = val_res["05_fe_efficientnetb0_96"]
    r_eb0_160 = val_res["05_fe_efficientnetb0_160"]
    r_eb0_224 = val_res["05_fe_efficientnetb0_224"]
    r_res50 = val_res["05_fe_resnet50v2_160"]

    _set_src(
        cells[220],
        """FEATURES = {}   # (backbone, size) -> {"train": ..., "val": ..., "test": ...}


def get_features(name, size, batch_size=64):
    \"\"\"Extract and cache frozen backbone embeddings for train, val, and test.\"\"\"
    if (name, size) in FEATURES:
        return FEATURES[(name, size)]
    path = os.path.join(FEATURES_DIR, f"{name}_{size}.npz")
    if os.path.exists(path):
        saved = np.load(path)
        feats = {split: saved[split] for split in ("train", "val", "test")}
    else:
        keras.backend.clear_session()
        gc.collect()
        inputs = keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
        extractor = keras.Model(inputs, backbone_features(inputs, name, size))
        start = time.time()
        feats = {
            split: extractor.predict(X, batch_size=batch_size, verbose=0).astype("float16")
            for split, X in [("train", X_train), ("val", X_val), ("test", X_test)]
        }
        np.savez(path, **feats)
        print(f"{name} @ {size}px: {feats['train'].shape[1]} features ({(time.time() - start)/60:.1f} min)")
        del extractor
        keras.backend.clear_session()
        gc.collect()
    FEATURES[(name, size)] = feats
    return feats


def build_head(n_features, lr=1e-3, dropout=0.3):
    \"\"\"Linear softmax classifier with dropout trained on pre-computed features.\"\"\"
    inputs = keras.Input(shape=(n_features,))
    x = layers.Dropout(dropout)(inputs)
    outputs = layers.Dense(NUM_CLASSES, activation="softmax", dtype="float32")(x)
    return compile_model(keras.Model(inputs, outputs, name="linear_head"), lr=lr)""",
    )

    _set_src(
        cells[225],
        f"""<div style="background-color:#FFF4C2; color:#2B2B2B; padding:15px; border-radius:10px; border-left:4px solid #8B4513;">
<h4 style="color:#8B4513;">Comparison of the initial three backbones:</h4>

| Backbone (160 px) | Val. accuracy | Val. macro-F1 | Val. top-5 | Macro-F1 (unflagged) | Best epoch |
|---|---|---|---|---|---|
| MobileNetV2 | {pct(r_mob['val_accuracy'])} | {f3(r_mob['val_macro_f1'])} | {pct(r_mob['val_top5'])} | {f3(r_mob['val_f1_unflagged'])} | {int(r_mob['best_epoch'])} |
| **EfficientNetB0** | **{pct(r_eb0_160['val_accuracy'])}** | **{f3(r_eb0_160['val_macro_f1'])}** | **{pct(r_eb0_160['val_top5'])}** | **{f3(r_eb0_160['val_f1_unflagged'])}** | {int(r_eb0_160['best_epoch'])} |
| ResNet50V2 | {pct(r_res50['val_accuracy'])} | {f3(r_res50['val_macro_f1'])} | {pct(r_res50['val_top5'])} | {f3(r_res50['val_f1_unflagged'])} | {int(r_res50['best_epoch'])} |

Switching from the best scratch CNN (`04b_cnn_random`, macro-F1 {f3(r04b['val_macro_f1'])}) to a linear head on frozen **EfficientNetB0** raises macro-F1 nearly threefold to **{f3(r_eb0_160['val_macro_f1'])}** (**{f3(r_eb0_160['val_f1_unflagged'])}** unflagged) in seconds. EfficientNetB0 leads MobileNetV2 by +0.113 unflagged macro-F1 and ResNet50V2 by +0.129, while using only 5.3 M parameters.

</div>""",
    )

    _set_src(
        cells[229],
        f"""<div style="background-color:#FFF4C2; color:#2B2B2B; padding:15px; border-radius:10px; border-left:4px solid #8B4513;">
<h4 style="color:#8B4513;">Effect of input resolution on EfficientNetB0:</h4>

| Resolution | Val. accuracy | Val. macro-F1 | Val. top-5 | Macro-F1 (unflagged) |
|---|---|---|---|---|
| 96 px | {pct(r_eb0_96['val_accuracy'])} | {f3(r_eb0_96['val_macro_f1'])} | {pct(r_eb0_96['val_top5'])} | {f3(r_eb0_96['val_f1_unflagged'])} |
| **160 px** | {pct(r_eb0_160['val_accuracy'])} | {f3(r_eb0_160['val_macro_f1'])} | **{pct(r_eb0_160['val_top5'])}** | {f3(r_eb0_160['val_f1_unflagged'])} |
| 224 px | **{pct(r_eb0_224['val_accuracy'])}** | **{f3(r_eb0_224['val_macro_f1'])}** | {pct(r_eb0_224['val_top5'])} | **{f3(r_eb0_224['val_f1_unflagged'])}** |

Moving from 96 px to 160 px adds **+0.096** unflagged macro-F1 because ImageNet receptive fields expect larger spatial scales. For EfficientNetB0, 160 px to 224 px adds only +0.0058 (below our 0.01 threshold), so we keep 160 px for EfficientNetB0 fine-tuning. In Section 23.3 we test whether larger patchified ConvNeXt backbones benefit more strongly from 224 px (they do: +0.011 to +0.020).

</div>""",
    )

    # -----------------------------------------------------------------
    # 6. Update Section 22 Data-Quality Ablation (Cells 231-237, NO label smoothing!)
    # -----------------------------------------------------------------
    _set_src(
        cells[231],
        """Part I left three data-quality decisions to test experimentally (Section 9):

| Factor | Options tested | Question |
|---|---|---|
| Training-label cleaning | `given`, `drop_file_order`, `relabel_file_order`, `relabel_plus_drop_oof`, `relabel_plus_relabel_oof` | Should we keep, drop, or relabel the 8.1% file-order suspects (and the 1.9% OOF-only suspects from Section 8.3)? |
| Class weights | `False` / `True` (balanced) | Does inverse-frequency weighting help under 5.08x imbalance, or does it amplify noise in small classes? |
| Degraded images | Keep all / `clean_only` | Does excluding noisy and blurred training images help or hurt? |

**Protocol:** 11 configurations (5 label strategies x 2 class-weight settings + `clean_only`), each repeated across **3 seeds (0, 1, 2)** using standard categorical cross-entropy. We run the full 33-run suite on **both** `EfficientNetB0 @ 160 px` and `ConvNeXt-Base @ 224 px` (66 runs total) so our recipe is verified on both a lightweight and a stronger backbone. Validation and test labels are never modified.""",
    )

    _set_src(
        cells[232],
        """ABLATION_SEEDS = [0, 1, 2]
oof_df = pd.read_csv(os.path.join(OUTPUT_DIR, "oof_label_audit.csv"))

suspect_train = train["suspect_label"].values.astype(bool)
block_label = train["neighbour_class"].map(id_to_idx).fillna(-1).values.astype("int32")
y_train_relabel_fo = np.where(suspect_train, block_label, y_train).astype("int32")
oof_only = oof_df["oof_only_suspect"].values.astype(bool)
oof_pred = oof_df["oof_pred"].values.astype("int32")
y_train_relabel_both = np.where(oof_only, oof_pred, y_train_relabel_fo).astype("int32")

TRAIN_SETS = {
    "given":                    (np.ones(len(y_train), bool), y_train),
    "drop_file_order":          (~suspect_train, y_train),
    "relabel_file_order":       (np.ones(len(y_train), bool), y_train_relabel_fo),
    "relabel_plus_drop_oof":    (~oof_only, y_train_relabel_fo),
    "relabel_plus_relabel_oof": (np.ones(len(y_train), bool), y_train_relabel_both),
    "clean_only":               (train["degradation"].values == "clean", y_train),
}
for k, (rows, _) in TRAIN_SETS.items():
    print(f"{k:>26}: {rows.sum():6d} training images")


def training_data(train_set, class_weights):
    \"\"\"Rows, one-hot labels, and optional balanced class weights for one training variant.\"\"\"
    rows, labels_ = TRAIN_SETS[train_set]
    y = labels_[rows]
    cw = None
    if class_weights:
        cw = dict(enumerate(compute_class_weight("balanced", classes=np.arange(NUM_CLASSES), y=y)))
    return rows, to_categorical(y, NUM_CLASSES), cw""",
    )

    _set_src(
        cells[233],
        """KEYS = ["train_set", "class_weights"]
METRICS = ["val_f1_unflagged", "val_acc_unflagged", "val_macro_f1", "val_accuracy", "val_top5"]


def load_or_run_ablation(backbone_name, size):
    csv_path = os.path.join(OUTPUT_DIR, f"ablation_{backbone_name}_{size}.csv")
    if os.path.exists(csv_path) and not RETRAIN:
        return pd.read_csv(csv_path)
    F_ab = get_features(backbone_name, size)
    configs = [(ts, cw) for ts in ["given", "drop_file_order", "relabel_file_order", "relabel_plus_drop_oof", "relabel_plus_relabel_oof"] for cw in [False, True]] + [("clean_only", False)]
    rows = []
    for ts, cw in tqdm(configs, desc=f"Ablation {backbone_name}@{size}"):
        mask, y_oh, cw_dict = training_data(ts, cw)
        for seed in ABLATION_SEEDS:
            keras.backend.clear_session()
            keras.utils.set_random_seed(seed)
            m = build_head(F_ab["train"].shape[1])
            m.fit(
                F_ab["train"][mask], y_oh,
                validation_data=(F_ab["val"], y_val_oh),
                epochs=MAX_EPOCHS, batch_size=256, class_weight=cw_dict, verbose=0,
                callbacks=[
                    EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True),
                    ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6),
                ],
            )
            probs = m.predict(F_ab["val"], batch_size=1024, verbose=0)
            pred = probs.argmax(axis=1)
            row = {"train_set": ts, "class_weights": cw, "seed": seed}
            row.update({f"val_{k}": v for k, v in evaluate_probs(probs, y_val, val_unflagged).items()})
            row.update({f"val_acc_{d}": float((pred[mk] == y_val[mk]).mean()) for d, mk in val_masks.items()})
            rows.append(row)
    df_ab = pd.DataFrame(rows)
    df_ab.to_csv(csv_path, index=False)
    return df_ab


ab_eff_runs = load_or_run_ablation("efficientnetb0", 160)
ab_cnx_runs = load_or_run_ablation("convnext_base", 224)

ablation_runs = ab_cnx_runs
ablation = ablation_runs.groupby(KEYS)[METRICS].agg(["mean", "std"]).sort_values(("val_f1_unflagged", "mean"), ascending=False)
print("3-Seed Data-Quality Ablation on ConvNeXt-Base @ 224 px (mean ± std):")
display(pd.DataFrame({m: ablation[(m, "mean")].map("{:.4f}".format) + " ± " + ablation[(m, "std")].map("{:.4f}".format) for m in METRICS}))""",
    )

    _set_src(
        cells[234],
        """factorial = ablation_runs[ablation_runs["train_set"] != "clean_only"]
f1_col = "val_f1_unflagged"
effects = pd.Series({
    "class weights (balanced)": factorial[factorial.class_weights][f1_col].mean() - factorial[~factorial.class_weights][f1_col].mean(),
    "drop file-order suspects": factorial[factorial.train_set == "drop_file_order"][f1_col].mean() - factorial[factorial.train_set == "given"][f1_col].mean(),
    "relabel file-order suspects": factorial[factorial.train_set == "relabel_file_order"][f1_col].mean() - factorial[factorial.train_set == "given"][f1_col].mean(),
    "relabel FO + drop OOF": factorial[factorial.train_set == "relabel_plus_drop_oof"][f1_col].mean() - factorial[factorial.train_set == "given"][f1_col].mean(),
    "relabel FO + relabel OOF": factorial[factorial.train_set == "relabel_plus_relabel_oof"][f1_col].mean() - factorial[factorial.train_set == "given"][f1_col].mean(),
})
seed_std = ablation[(f1_col, "std")].fillna(0).mean()

fig, axes = plt.subplots(1, 2, figsize=(15, 4.8))
effects.plot(kind="barh", ax=axes[0], color=[GOLD if v > 0 else BROWN for v in effects])
axes[0].axvline(0, color="black", linewidth=0.8)
axes[0].axvspan(-seed_std, seed_std, color="grey", alpha=0.2, label=f"± typical seed std ({seed_std:.4f})")
axes[0].set_title("Main effect on val macro-F1 (unflagged, ConvNeXt-Base@224)")
axes[0].legend(frameon=False)

means, stds = ablation[(f1_col, "mean")], ablation[(f1_col, "std")].fillna(0)
labels_cfg = [f"{ts} | cw={cw}" for ts, cw in means.index]
axes[1].barh(labels_cfg[::-1], means.values[::-1], xerr=stds.values[::-1], color=GOLD, ecolor=BROWN)
margin = max(3 * stds.max(), 0.008)
axes[1].set_xlim(means.min() - margin, means.max() + margin)
axes[1].set_title("All 11 configurations (mean ± std over 3 seeds)")
plt.tight_layout()
plt.show()
effects.round(4)""",
    )

    _set_src(
        cells[235],
        """deg_cols = ["val_acc_clean", "val_acc_noisy", "val_acc_blurry", "val_f1_unflagged"]
for label, runs_df in [("EfficientNetB0 @ 160 px", ab_eff_runs), ("ConvNeXt-Base @ 224 px", ab_cnx_runs)]:
    ref = (runs_df.train_set == "given") & (~runs_df.class_weights)
    print(f"\\nDegraded-image ablation ({label}):")
    display(pd.DataFrame({
        "all training images (given)": runs_df[ref][deg_cols].mean(),
        "clean training images only": runs_df[runs_df.train_set == "clean_only"][deg_cols].mean(),
    }).T.round(4))""",
    )

    _set_src(
        cells[236],
        """recipe_path = os.path.join(OUTPUT_DIR, "selected_recipe.json")
if os.path.exists(recipe_path):
    raw_recipe = json.load(open(recipe_path))
    RECIPE = {"train_set": str(raw_recipe["train_set"]), "class_weights": bool(raw_recipe["class_weights"])}
else:
    best_cfg = ablation[("val_f1_unflagged", "mean")].idxmax()
    RECIPE = {"train_set": str(best_cfg[0]), "class_weights": bool(best_cfg[1])}
print("Selected training recipe:", RECIPE)

rows_r, y_train_r_oh, CW_R = training_data(RECIPE["train_set"], RECIPE["class_weights"])
X_train_r = X_train[rows_r]

F = get_features(BEST_BACKBONE, BEST_SIZE)
keras.backend.clear_session()
keras.utils.set_random_seed(SEED)
run_experiment(
    "06_fe_recipe",
    build_head(F["train"].shape[1]),
    X_tr=F["train"][rows_r],
    y_tr=y_train_r_oh,
    X_v=F["val"],
    class_weight=CW_R,
    batch_size=256,
    notes=f"feature extraction {BEST_BACKBONE} {BEST_SIZE}px + {RECIPE}",
)
show_results().head(8)""",
    )

    cnx_rel = ab_cnx[("relabel_file_order", False)]
    cnx_drp = ab_cnx[("drop_file_order", False)]
    cnx_giv = ab_cnx[("given", False)]
    cnx_oof_r = ab_cnx[("relabel_plus_relabel_oof", False)]
    cnx_oof_d = ab_cnx[("relabel_plus_drop_oof", False)]
    cnx_cw = ab_cnx[("relabel_file_order", True)]
    cnx_cln = ab_cnx[("clean_only", False)]
    eff_giv = ab_eff[("given", False)]
    eff_cln = ab_eff[("clean_only", False)]

    _set_src(
        cells[237],
        f"""<div style="background-color:#FFF4C2; color:#2B2B2B; padding:15px; border-radius:10px; border-left:4px solid #8B4513;">
<h4 style="color:#8B4513;">Results of the data-quality experiments (3 seeds x 2 backbones):</h4>

1. **Balanced class weights clearly hurt on both backbones.** On ConvNeXt-Base @ 224 px, turning on class weights drops unflagged macro-F1 from **{f4(cnx_rel['val_f1_unflagged'][0])}** to **{f4(cnx_cw['val_f1_unflagged'][0])}** (-0.0159), and on EfficientNetB0 @ 160 px it drops macro-F1 by -0.0157. Because the small classes carry 4.4x more label noise (20.5% vs 4.6%), upweighting them amplifies corrupted gradients. We disable class weights.
2. **File-order relabelling wins cleanly (`relabel_file_order`, no class weights).** On ConvNeXt-Base @ 224 px, relabelling the 3,072 sandwiched training labels with their surrounding block class reaches **{f4(cnx_rel['val_f1_unflagged'][0])} ± {f4(cnx_rel['val_f1_unflagged'][1])}**, ahead of `drop_file_order` ({f4(cnx_drp['val_f1_unflagged'][0])}) and `given` ({f4(cnx_giv['val_f1_unflagged'][0])}). Relabelling fixes corrupted labels without discarding scarce training images from small classes.
3. **Aggressive OOF relabelling or dropping slightly hurts.** Extending cleaning to the 723 non-isolated OOF-only candidates drops unflagged macro-F1 to {f4(cnx_oof_r['val_f1_unflagged'][0])} (relabel) and {f4(cnx_oof_d['val_f1_unflagged'][0])} (drop). Unlike sandwiched file-order labels (99.97% disagreement with OOF), model-based OOF filtering catches a mix of border label errors and hard blurred or small-class examples, removing informative hard cases.
4. **Removing degraded images severely damages robustness.** Training on `clean_only` lowers blurred validation accuracy from **{pct(cnx_giv['val_acc_blurry'][0])}** to **{pct(cnx_cln['val_acc_blurry'][0])}** on ConvNeXt-Base @ 224 px (-8.0 points) and from **{pct(eff_giv['val_acc_blurry'][0])}** to **{pct(eff_cln['val_acc_blurry'][0])}** on EfficientNetB0 @ 160 px (-11.0 points).

The fixed training recipe from Section 23 onward is therefore **`relabel_file_order` + no class weights + standard categorical cross-entropy + all degraded images retained**.

</div>""",
    )

    # -----------------------------------------------------------------
    # 7. Update Section 23 (EffNetB0 FT, Extended Backbones, ConvNeXt FT, TTA + Multi-Seed)
    # -----------------------------------------------------------------
    r07 = val_res["07_tl_effb0_head"]
    r08a = val_res["08a_tl_effb0_finetune_top30"]
    r08b = val_res["08b_tl_effb0_finetune_all"]

    _set_src(
        cells[242],
        """def build_transfer_model(name, size, dropout=0.3):
    \"\"\"Augmentation + frozen pre-trained base + new 200-class classifier (Functional API).\"\"\"
    inputs = keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    x = make_augmentation()(inputs)
    x = backbone_features(x, name, size)
    x = layers.Dropout(dropout)(x)
    outputs = layers.Dense(NUM_CLASSES, activation="softmax", dtype="float32")(x)
    return keras.Model(inputs, outputs, name=f"transfer_{name}_{size}")


STAGE1 = "07_tl_effb0_head"
keras.backend.clear_session()
keras.utils.set_random_seed(SEED)
tl_model = compile_model(build_transfer_model(BEST_BACKBONE, BEST_SIZE), lr=1e-3)
run_experiment(
    STAGE1,
    tl_model,
    X_tr=X_train_r,
    y_tr=y_train_r_oh,
    class_weight=CW_R,
    epochs=10,
    patience=2,
    monitor="val_loss",
    notes=f"stage 1: frozen {BEST_BACKBONE} {BEST_SIZE}px + augmentation + new head (stop on val_loss)",
)
plot_history(STAGE1, monitor="val_loss")""",
    )

    _set_src(
        cells[245],
        """def get_base(model):
    \"\"\"Return the nested pre-trained backbone inside a transfer model.\"\"\"
    return next(l for l in model.layers if isinstance(l, keras.Model) and l.name != "data_augmentation")


def unfreeze_top(model, fraction):
    \"\"\"Unfreeze the top `fraction` of base layers; keep BatchNormalization layers frozen.\"\"\"
    base = get_base(model)
    base.trainable = True
    first_trainable = int(len(base.layers) * (1.0 - fraction))
    for i, layer in enumerate(base.layers):
        layer.trainable = (i >= first_trainable) and not isinstance(layer, layers.BatchNormalization)
    n_trainable = sum(int(np.prod(w.shape)) for w in model.trainable_weights)
    print(f"Unfrozen top {fraction:.0%} of {len(base.layers)} base layers | trainable params: {n_trainable:,}")
    return model


FT_VARIANTS = {
    "08a_tl_effb0_finetune_top30": (0.30, 1e-4),
    "08b_tl_effb0_finetune_all": (1.00, 5e-5),
}

for name, (fraction, lr) in FT_VARIANTS.items():
    keras.backend.clear_session()
    keras.utils.set_random_seed(SEED)
    if RETRAIN or (name not in results):
        model = keras.models.load_model(os.path.join(MODELS_DIR, f"{STAGE1}.keras"))
        model = compile_model(unfreeze_top(model, fraction), lr=lr, clipnorm=1.0)
    else:
        model = None
    run_experiment(
        name,
        model,
        X_tr=X_train_r,
        y_tr=y_train_r_oh,
        class_weight=CW_R,
        epochs=20,
        patience=4,
        monitor="val_accuracy",
        notes=f"stage 2: fine-tune top {fraction:.0%} {BEST_BACKBONE} {BEST_SIZE}px, lr={lr}",
    )
    plot_history(name, monitor="val_accuracy")

BEST_FT = max(FT_VARIANTS, key=lambda n: results[n]["val_f1_unflagged"])
print(f"Best fine-tuned EfficientNetB0 model: {BEST_FT}")
pd.DataFrame([results[n] for n in [f"05_fe_{BEST_BACKBONE}_{BEST_SIZE}", "06_fe_recipe", STAGE1, *FT_VARIANTS]]).set_index("experiment")[["val_accuracy", "val_macro_f1", "val_top5", "val_f1_unflagged", "best_epoch", "minutes"]].round(4)""",
    )

    _set_src(
        cells[246],
        f"""<div style="background-color:#FFF4C2; color:#2B2B2B; padding:15px; border-radius:10px; border-left:4px solid #8B4513;">
<h4 style="color:#8B4513;">Results of EfficientNetB0 two-stage fine-tuning:</h4>

| Metric | `07_tl_effb0_head` (Stage 1) | `08a_tl_effb0_finetune_top30` | `08b_tl_effb0_finetune_all` |
|---|---|---|---|
| Validation accuracy | {pct(r07['val_accuracy'])} | {pct(r08a['val_accuracy'])} | **{pct(r08b['val_accuracy'])}** |
| Validation macro-F1 | {f3(r07['val_macro_f1'])} | {f3(r08a['val_macro_f1'])} | **{f3(r08b['val_macro_f1'])}** |
| Validation top-5 | {pct(r07['val_top5'])} | {pct(r08a['val_top5'])} | **{pct(r08b['val_top5'])}** |
| Accuracy (unflagged) | {pct(r07['val_acc_unflagged'])} | {pct(r08a['val_acc_unflagged'])} | **{pct(r08b['val_acc_unflagged'])}** |
| Macro-F1 (unflagged) | {f3(r07['val_f1_unflagged'])} | {f3(r08a['val_f1_unflagged'])} | **{f3(r08b['val_f1_unflagged'])}** |
| Best epoch / epochs run | {int(r07['best_epoch'])} / {int(r07['epochs_run'])} | {int(r08a['best_epoch'])} / {int(r08a['epochs_run'])} | {int(r08b['best_epoch'])} / {int(r08b['epochs_run'])} |
| Training time (L40S) | {r07['minutes']:.1f} min | {r08a['minutes']:.1f} min | {r08b['minutes']:.1f} min |

**Full fine-tuning decisively beats top-30% unfreezing.** With both variants trained to full convergence, unfreezing the top 30% (`08a`) adds +0.0423 unflagged macro-F1 over Stage 1, while unfreezing all non-BatchNorm layers (`08b`) adds another **+0.0432** ({f3(r08a['val_f1_unflagged'])} to **{f3(r08b['val_f1_unflagged'])}**). Because our inputs are 64 px upsampled with heavy blur and colour noise, adapting the early edge and texture filters is essential.

**Stage 1 vs Stage 2 monitoring rule.** In diagnostic checks on this split, monitoring `val_loss` in Stage 2 stopped `08b` prematurely at epoch 1 (0.6152 vs 0.6338) as sharpened logits incurred higher cross-entropy loss on the 8.1% mislabelled validation rows, whereas running Stage 1 past its `val_loss` minimum (10 epochs) overfit the head to noisy labels and lowered Stage 2 to 0.5959. Stopping Stage 1 on `val_loss` and Stage 2 on `val_accuracy` avoids both failure modes.

</div>""",
    )

    # Repurpose Section 23.3 (cells 247-253) -> 23.3 Extended Backbones & Resolution Scaling
    _set_src(
        cells[247],
        """<div style="background-color:#FAF7F2; color:#2B2B2B; padding:15px; border-radius:10px;">
<h4 style="color:#D4A017;">23.3. Extended Keras Applications Backbones and Resolution Scaling</h4>
</div>""",
    )

    _set_src(
        cells[248],
        """Backbone choice had a larger impact than any data-quality adjustment in Sections 21-22. Before selecting architectures for full two-stage fine-tuning, we benchmark **eight additional `keras.applications` backbones** using the Section 22 recipe (`relabel_file_order`, no class weights), including **ConvNeXt-Tiny, Small, Base, and Large** at both **160 px and 224 px**. All models are pure TensorFlow/Keras CNN architectures pre-trained on ImageNet.""",
    )

    _set_src(
        cells[249],
        """EXTRA_BACKBONES = {
    "efficientnetb3":   (keras.applications.EfficientNetB3,   None),
    "efficientnetv2b3": (keras.applications.EfficientNetV2B3, None),
    "efficientnetv2s":  (keras.applications.EfficientNetV2S,  None),
    "resnet101v2":      (keras.applications.ResNet101V2,      scale_to_unit_range),
    "convnext_tiny":    (keras.applications.ConvNeXtTiny,     None),
    "convnext_small":   (keras.applications.ConvNeXtSmall,    None),
    "convnext_base":    (keras.applications.ConvNeXtBase,     None),
    "convnext_large":   (keras.applications.ConvNeXtLarge,    None),
}
BACKBONES.update(EXTRA_BACKBONES)

EXTRA_SPECS = [
    ("efficientnetb3", 160),
    ("efficientnetv2b3", 160),
    ("efficientnetv2s", 160),
    ("resnet101v2", 160),
    ("convnext_tiny", 160),
    ("convnext_small", 160),
    ("convnext_small", 224),
    ("convnext_base", 160),
    ("convnext_base", 224),
    ("convnext_large", 160),
    ("convnext_large", 224),
]

for name, sz in EXTRA_SPECS:
    exp = f"09_fe_{name}_{sz}"
    feats = get_features(name, sz)
    keras.backend.clear_session()
    keras.utils.set_random_seed(SEED)
    run_experiment(
        exp,
        build_head(feats["train"].shape[1]) if (RETRAIN or exp not in results) else None,
        X_tr=feats["train"][rows_r],
        y_tr=y_train_r_oh,
        X_v=feats["val"],
        class_weight=CW_R,
        batch_size=256,
        notes=f"feature extraction (recipe): frozen {name} at {sz}px + linear head",
    )

fe_names = ["06_fe_recipe"] + [f"09_fe_{n}_{sz}" for n, sz in EXTRA_SPECS]
fe_table = (
    pd.DataFrame([results[n] for n in fe_names])
    .set_index("experiment")[["val_accuracy", "val_macro_f1", "val_top5", "val_f1_unflagged", "params"]]
    .sort_values("val_f1_unflagged", ascending=False)
    .round(4)
)
display(fe_table)""",
    )

    # Cells 250-253 become Section 23.4 (ConvNeXt Fine-Tuning) + takeaway for 23.3
    r_cnx_t160 = val_res["09_fe_convnext_tiny_160"]
    r_cnx_s160 = val_res["09_fe_convnext_small_160"]
    r_cnx_s224 = val_res["09_fe_convnext_small_224"]
    r_cnx_b160 = val_res["09_fe_convnext_base_160"]
    r_cnx_b224 = val_res["09_fe_convnext_base_224"]
    r_cnx_l160 = val_res["09_fe_convnext_large_160"]
    r_cnx_l224 = val_res["09_fe_convnext_large_224"]
    r_v2b3 = val_res["09_fe_efficientnetv2b3_160"]
    r_res101 = val_res["09_fe_resnet101v2_160"]

    _set_src(
        cells[250],
        f"""<div style="background-color:#FFF4C2; color:#2B2B2B; padding:15px; border-radius:10px; border-left:4px solid #8B4513;">
<h4 style="color:#8B4513;">Comparison of extended backbones and resolution scaling:</h4>

| Frozen Backbone (Section 22 recipe) | Val. accuracy | Val. macro-F1 | Val. top-5 | Macro-F1 (unflagged) |
|---|---|---|---|---|
| **ConvNeXt-Large @ 224 px** | **{pct(r_cnx_l224['val_accuracy'])}** | **{f3(r_cnx_l224['val_macro_f1'])}** | **{pct(r_cnx_l224['val_top5'])}** | **{f3(r_cnx_l224['val_f1_unflagged'])}** |
| ConvNeXt-Large @ 160 px | {pct(r_cnx_l160['val_accuracy'])} | {f3(r_cnx_l160['val_macro_f1'])} | {pct(r_cnx_l160['val_top5'])} | {f3(r_cnx_l160['val_f1_unflagged'])} |
| ConvNeXt-Base @ 224 px | {pct(r_cnx_b224['val_accuracy'])} | {f3(r_cnx_b224['val_macro_f1'])} | {pct(r_cnx_b224['val_top5'])} | {f3(r_cnx_b224['val_f1_unflagged'])} |
| ConvNeXt-Base @ 160 px | {pct(r_cnx_b160['val_accuracy'])} | {f3(r_cnx_b160['val_macro_f1'])} | {pct(r_cnx_b160['val_top5'])} | {f3(r_cnx_b160['val_f1_unflagged'])} |
| ConvNeXt-Small @ 224 px | {pct(r_cnx_s224['val_accuracy'])} | {f3(r_cnx_s224['val_macro_f1'])} | {pct(r_cnx_s224['val_top5'])} | {f3(r_cnx_s224['val_f1_unflagged'])} |
| ConvNeXt-Small @ 160 px | {pct(r_cnx_s160['val_accuracy'])} | {f3(r_cnx_s160['val_macro_f1'])} | {pct(r_cnx_s160['val_top5'])} | {f3(r_cnx_s160['val_f1_unflagged'])} |
| ConvNeXt-Tiny @ 160 px | {pct(r_cnx_t160['val_accuracy'])} | {f3(r_cnx_t160['val_macro_f1'])} | {pct(r_cnx_t160['val_top5'])} | {f3(r_cnx_t160['val_f1_unflagged'])} |
| EfficientNetV2-B3 @ 160 px | {pct(r_v2b3['val_accuracy'])} | {f3(r_v2b3['val_macro_f1'])} | {pct(r_v2b3['val_top5'])} | {f3(r_v2b3['val_f1_unflagged'])} |
| EfficientNetB0 (`06_fe_recipe`) | {pct(val_res['06_fe_recipe']['val_accuracy'])} | {f3(val_res['06_fe_recipe']['val_macro_f1'])} | {pct(val_res['06_fe_recipe']['val_top5'])} | {f3(val_res['06_fe_recipe']['val_f1_unflagged'])} |
| ResNet101V2 @ 160 px | {pct(r_res101['val_accuracy'])} | {f3(r_res101['val_macro_f1'])} | {pct(r_res101['val_top5'])} | {f3(r_res101['val_f1_unflagged'])} |

**Two clear findings motivate Section 23.4:**
1. **ConvNeXt dominates every other CNN family** by +0.052 to +0.204 unflagged macro-F1 over EfficientNetB0. Even frozen **ConvNeXt-Large @ 224 px** reaches **{f3(r_cnx_l224['val_f1_unflagged'])}** with only a 307k-parameter linear head.
2. **Resolution scaling matters much more for ConvNeXt than for EfficientNetB0.** Moving from 160 px to 224 px adds **+0.0202** for ConvNeXt-Small, **+0.0150** for ConvNeXt-Base, and **+0.0114** for ConvNeXt-Large (vs +0.0058 on EfficientNetB0), because ConvNeXt's 4x4 stride-4 patchify stem and 7x7 depthwise kernels preserve spatial structure better at their native 224 px scale.

However, frozen ConvNeXt still struggles on blurred images (only 37.6% validation accuracy on blurred inputs for frozen ConvNeXt-Base @ 224 px). In Section 23.4 we therefore apply the exact same two-stage fine-tuning workflow from Sections 23.1-23.2 to **ConvNeXt-Small, Base, and Large at 224 px**.

</div>""",
    )

    _set_src(
        cells[251],
        """<div style="background-color:#FAF7F2; color:#2B2B2B; padding:15px; border-radius:10px;">
<h4 style="color:#D4A017;">23.4. Two-Stage Fine-Tuning of ConvNeXt-Small, Base and Large (224 px)</h4>
</div>

We test our main hypothesis: combining the stronger ConvNeXt representations at 224 px with two-stage fine-tuning should capture **both** high accuracy on clean/noisy images and strong recovery on blurred images. For each of the three backbones (`convnext_small`, `convnext_base`, `convnext_large`), we run:
- **Stage 1 (`head`):** frozen backbone + simple augmentation + new 200-class head (`lr=1e-3`, up to 8 epochs, patience 2).
- **Stage 2A (`ft_top30`):** unfreeze the top 30% of layers (Lecture 17 rule, `lr=1e-4 / 8e-5 / 5e-5`, `clipnorm=1.0`).
- **Stage 2B (`ft_all`):** unfreeze 100% of the backbone (`lr=3e-5 / 2.5e-5 / 2e-5`, `clipnorm=1.0`).""",
    )

    _set_src(
        cells[252],
        """CONVNEXT_FT_CFG = [
    ("convnext_small", "10", 224, 128, 128, 1e-4, 3e-5),
    ("convnext_base",  "11", 224, 128, 128, 8e-5, 2.5e-5),
    ("convnext_large", "12", 224,  96,  64, 5e-5, 2e-5),
]

cnx_ft_names = []
for bname, prefix, sz, bs_h, bs_f, lr_top, lr_all in CONVNEXT_FT_CFG:
    head_name = f"{prefix}a_tl_{bname}_{sz}_head"
    keras.backend.clear_session()
    gc.collect()
    keras.utils.set_random_seed(SEED)
    m_h = compile_model(build_transfer_model(bname, sz), lr=1e-3) if (RETRAIN or head_name not in results) else None
    run_experiment(
        head_name, m_h, X_tr=X_train_r, y_tr=y_train_r_oh, class_weight=CW_R,
        epochs=8, batch_size=bs_h, patience=2, monitor="val_accuracy",
        notes=f"stage 1: frozen {bname} {sz}px + augmentation + new head",
    )
    cnx_ft_names.append(head_name)

    for tag, frac, lr in [
        (f"{prefix}b_tl_{bname}_{sz}_ft_top30", 0.30, lr_top),
        (f"{prefix}c_tl_{bname}_{sz}_ft_all",   1.00, lr_all),
    ]:
        keras.backend.clear_session()
        gc.collect()
        keras.utils.set_random_seed(SEED)
        if RETRAIN or (tag not in results):
            m_ft = keras.models.load_model(os.path.join(MODELS_DIR, f"{head_name}.keras"))
            m_ft = compile_model(unfreeze_top(m_ft, frac), lr=lr, clipnorm=1.0)
        else:
            m_ft = None
        run_experiment(
            tag, m_ft, X_tr=X_train_r, y_tr=y_train_r_oh, class_weight=CW_R,
            epochs=15, batch_size=bs_f, patience=3, monitor="val_accuracy",
            notes=f"stage 2: fine-tune top {frac:.0%} {bname} {sz}px, lr={lr}",
        )
        cnx_ft_names.append(tag)

cnx_table = pd.DataFrame([results[n] for n in cnx_ft_names]).set_index("experiment")[
    ["val_accuracy", "val_macro_f1", "val_top5", "val_acc_unflagged", "val_f1_unflagged", "best_epoch", "minutes"]
].round(4)
display(cnx_table)

BEST_CNX = max(cnx_ft_names, key=lambda n: results[n]["val_f1_unflagged"])
print(f"Best fine-tuned ConvNeXt model: {BEST_CNX}")
plot_history(BEST_CNX, monitor="val_accuracy")""",
    )

    r10a, r10b, r10c = val_res["10a_tl_convnext_small_224_head"], val_res["10b_tl_convnext_small_224_ft_top30"], val_res["10c_tl_convnext_small_224_ft_all"]
    r11a, r11b, r11c = val_res["11a_tl_convnext_base_224_head"], val_res["11b_tl_convnext_base_224_ft_top30"], val_res["11c_tl_convnext_base_224_ft_all"]
    r12a, r12b, r12c = val_res["12a_tl_convnext_large_224_head"], val_res["12b_tl_convnext_large_224_ft_top30"], val_res["12c_tl_convnext_large_224_ft_all"]

    _set_src(
        cells[253],
        f"""<div style="background-color:#FFF4C2; color:#2B2B2B; padding:15px; border-radius:10px; border-left:4px solid #8B4513;">
<h4 style="color:#8B4513;">Results of ConvNeXt two-stage fine-tuning (224 px):</h4>

| Backbone (224 px) | Stage 1 Head (f1_unfl) | Stage 2 Top-30% (f1_unfl) | Stage 2 Full 100% (f1_unfl) | Full 100% Val. Acc / Top-5 |
|---|---|---|---|---|
| ConvNeXt-Small (49.6 M) | {f4(r10a['val_f1_unflagged'])} | {f4(r10b['val_f1_unflagged'])} | **{f4(r10c['val_f1_unflagged'])}** | {pct(r10c['val_accuracy'])} / {pct(r10c['val_top5'])} |
| ConvNeXt-Base (87.8 M) | {f4(r11a['val_f1_unflagged'])} | {f4(r11b['val_f1_unflagged'])} | **{f4(r11c['val_f1_unflagged'])}** | {pct(r11c['val_accuracy'])} / {pct(r11c['val_top5'])} |
| **ConvNeXt-Large (196.5 M)** | {f4(r12a['val_f1_unflagged'])} | {f4(r12b['val_f1_unflagged'])} | **{f4(r12c['val_f1_unflagged'])}** | **{pct(r12c['val_accuracy'])} / {pct(r12c['val_top5'])}** |

Every single backbone repeats the exact pattern found on EfficientNetB0:
1. **Unfreezing 100% beats top-30% on all four backbones tested** (+0.0432 on EfficientNetB0, +0.0529 on ConvNeXt-Small, +0.0337 on ConvNeXt-Base, and +0.0420 on ConvNeXt-Large). Adapting the early stem and low-level depthwise convolutions to blurred and noisy 64 px upsampled inputs is consistently the highest-value fine-tuning decision.
2. **Capacity scales cleanly without overfitting early checkpoints.** Moving from fine-tuned ConvNeXt-Small ({f4(r10c['val_f1_unflagged'])}) to Base ({f4(r11c['val_f1_unflagged'])}) to Large (**{f4(r12c['val_f1_unflagged'])}**) adds +0.0282 and +0.0203 unflagged macro-F1, peaking at epoch 3-4 before early stopping halts overfitting.
3. **`12c_tl_convnext_large_224_ft_all`** reaches **{pct(r12c['val_accuracy'])}** validation accuracy (**{pct(r12c['val_acc_unflagged'])}** unflagged), **{f4(r12c['val_macro_f1'])}** macro-F1, and **{pct(r12c['val_top5'])}** top-5 accuracy, a gain of **+0.1462** unflagged macro-F1 over frozen ConvNeXt-Small @ 160 px ({f4(r_cnx_s160['val_f1_unflagged'])}).

</div>""",
    )

    # -----------------------------------------------------------------
    # 8. Update Section 24 (Cells 254-257)
    # -----------------------------------------------------------------
    _set_src(
        cells[256],
        """table = show_results()
display(table[["experiment", "val_accuracy", "val_macro_f1", "val_top5", "val_acc_unflagged", "val_f1_unflagged", "best_epoch", "params", "minutes"]])

FINAL_NAME = table.loc[0, "experiment"]

fig, ax = plt.subplots(figsize=(11, 0.30 * len(table) + 1.2))
colors = [BROWN if n == FINAL_NAME else GOLD for n in table["experiment"]]
ax.barh(table["experiment"][::-1], table["val_f1_unflagged"][::-1], color=colors[::-1])
for i, v in enumerate(table["val_f1_unflagged"][::-1]):
    ax.text(v + 0.008, i, f"{v:.3f}", va="center", fontsize=8)
ax.set_xlim(0, min(1.0, table["val_f1_unflagged"].max() + 0.08))
ax.set_xlabel("Validation macro-F1 (unflagged images)")
ax.set_title("All 34 validation experiments (selected final model in brown)")
plt.tight_layout()
plt.show()
print(f"Selected final single model: {FINAL_NAME} | Use horizontal-flip TTA: {USE_TTA}")""",
    )

    _set_src(
        cells[257],
        f"""<div style="background-color:#FFF4C2; color:#2B2B2B; padding:15px; border-radius:10px; border-left:4px solid #8B4513;">
<h4 style="color:#8B4513;">Why this final model:</h4>

| Step | Experiment | Change | Val. Macro-F1 (unflagged) | Main limitation driving next step |
|---|---|---|---|---|
| 1 | `01_baseline` | 2-block scratch CNN | {f3(r01['val_f1_unflagged'])} | Severe Dense-layer overfitting |
| 2 | `02_baseline_aug` | + simple augmentation | {f3(r02['val_f1_unflagged'])} | Underfitting (shallow 2 blocks) |
| 3 | `03_deeper_cnn` | + 4 Conv-BN blocks + GAP | {f3(r03['val_f1_unflagged'])} | Still capacity-limited |
| 4 | `04b_cnn_random` | + KerasTuner Random Search | {f3(r04b['val_f1_unflagged'])} | Scratch features saturate near 24% acc |
| 5 | `05_fe_efficientnetb0_160` | Frozen EfficientNetB0 @ 160 px | {f3(r_eb0_160['val_f1_unflagged'])} | Data-quality recipe untested |
| 6 | `06_fe_recipe` | + file-order relabelling, no CW | {f3(val_res['06_fe_recipe']['val_f1_unflagged'])} | Frozen filters not adapted to blur/noise |
| 7 | `08b_tl_effb0_finetune_all` | + full EfficientNetB0 fine-tuning | {f3(r08b['val_f1_unflagged'])} | Backbone capacity limit |
| 8 | `09_fe_convnext_small_160` | Frozen ConvNeXt-Small @ 160 px | {f3(r_cnx_s160['val_f1_unflagged'])} | Resolution loss + frozen on blurry inputs |
| 9 | `09_fe_convnext_large_224` | Frozen ConvNeXt-Large @ 224 px | {f3(r_cnx_l224['val_f1_unflagged'])} | Early layers still frozen to blur |
| 10 | `11c_tl_convnext_base_224_ft_all` | Fine-tuned ConvNeXt-Base @ 224 px | {f3(r11c['val_f1_unflagged'])} | Larger capacity still improves |
| 11 | **`{final_name}`** | **Full fine-tuned ConvNeXt-Large @ 224 px (+ flip TTA)** | **{f3(tta['val_with_tta']['f1_unflagged'])}** | **Selected single final model** |

**`{final_name}`** (single model, no ensemble) ranks first on every validation metric: **{pct(tta['val_with_tta']['accuracy'])}** accuracy, **{pct(tta['val_with_tta']['acc_unflagged'])}** unflagged accuracy, **{f3(tta['val_with_tta']['macro_f1'])}** macro-F1, **{f3(tta['val_with_tta']['f1_unflagged'])}** unflagged macro-F1, and **{pct(tta['val_with_tta']['top5'])}** top-5 accuracy with horizontal-flip TTA (which added {tta['delta_f1_unflagged']:+.5f} unflagged macro-F1 on validation). Across 3 independent training seeds (42, 123, 456), validation unflagged macro-F1 is **{f4(statistics.mean(ms_val_f1u))} ± {f4(statistics.stdev(ms_val_f1u))}**, confirming tight reproducibility.

</div>""",
    )

    # -----------------------------------------------------------------
    # 9. Update Section 25 (Test Evaluation, Cells 262-264)
    # -----------------------------------------------------------------
    _set_src(
        cells[262],
        """test_unflagged = ~test["suspect_label"].values.astype(bool)
test_tiers = test["size_tier"].astype(str).values
test_masks = {d: (test["degradation"].values == d) for d in ["clean", "noisy", "blurry"]}


def is_feature_head(name):
    return name.startswith(("05_fe_", "06_fe_", "09_fe_"))


def inputs_for(name, split):
    if is_feature_head(name):
        if name == "06_fe_recipe":
            return get_features(BEST_BACKBONE, BEST_SIZE)[split]
        backbone, size = name.split("_", 2)[2].rsplit("_", 1)
        return get_features(backbone, int(size))[split]
    return {"train": X_train, "val": X_val, "test": X_test}[split]


def test_metrics(probs, y, unflagged, masks):
    pred = probs.argmax(axis=1)
    row = {
        "accuracy": float((pred == y).mean()),
        "macro_f1": float(f1_score(y, pred, average="macro")),
        "balanced_acc": float(balanced_accuracy_score(y, pred)),
        "weighted_f1": float(f1_score(y, pred, average="weighted")),
        "top5": top_k_accuracy(probs, y),
        "acc_unflagged": float((pred[unflagged] == y[unflagged]).mean()),
        "f1_unflagged": float(f1_score(y[unflagged], pred[unflagged], average="macro")),
    }
    row.update({f"acc_{d}": float((pred[m] == y[m]).mean()) for d, m in masks.items()})
    return row


test_csv_path = os.path.join(OUTPUT_DIR, "test_results.csv")
final_probs_path = os.path.join(OUTPUT_DIR, "final_test_probs.npy")

if (not RETRAIN) and os.path.exists(test_csv_path) and os.path.exists(final_probs_path):
    test_table = pd.read_csv(test_csv_path).set_index("model")
    final_probs = np.load(final_probs_path)
    print("Loaded single-pass held-out test evaluation from outputs/test_results.csv and final_test_probs.npy.")
else:
    best_fe_cnx = max([k for k in results if k.startswith("09_fe_convnext")], key=lambda n: results[n]["val_f1_unflagged"])
    MAIN_MODELS = {
        "Baseline CNN": "01_baseline",
        "Best CNN from scratch": BEST_CNN,
        "Feature extraction (EffNetB0 + recipe)": "06_fe_recipe",
        "Fine-tuned EfficientNetB0": BEST_FT,
        "Frozen ConvNeXt-Small (160px)": "09_fe_convnext_small_160",
        f"Best frozen ConvNeXt ({best_fe_cnx})": best_fe_cnx,
        f"Final model ({FINAL_NAME})": FINAL_NAME,
    }
    test_probs, rows = {}, []
    for label, name in MAIN_MODELS.items():
        keras.backend.clear_session()
        gc.collect()
        m = keras.models.load_model(os.path.join(MODELS_DIR, f"{name}.keras"))
        tta = USE_TTA and (name == FINAL_NAME) and (not is_feature_head(name))
        test_probs[name] = predict_proba(m, inputs_for(name, "test"), tta=tta)
        rows.append({"model": label, "experiment": name, "tta": tta, **test_metrics(test_probs[name], y_test, test_unflagged, test_masks)})
        del m
    test_table = pd.DataFrame(rows).set_index("model")
    test_table.to_csv(test_csv_path)
    final_probs = test_probs[FINAL_NAME]
    np.save(final_probs_path, final_probs.astype("float32"))

display(test_table[["experiment", "accuracy", "macro_f1", "balanced_acc", "top5", "acc_unflagged", "f1_unflagged", "acc_clean", "acc_noisy", "acc_blurry"]].round(4))

ms_test_csv = os.path.join(OUTPUT_DIR, "multiseed_test.csv")
if os.path.exists(ms_test_csv):
    ms_t = pd.read_csv(ms_test_csv)
    print("\\n3-Seed Stability on Held-Out Test Set (single final model, seeds 42 / 123 / 456):")
    display(ms_t[["seed", "accuracy", "macro_f1", "top5", "acc_unflagged", "f1_unflagged", "acc_clean", "acc_noisy", "acc_blurry"]].round(4))
    print(
        f"Mean ± std across 3 seeds -> Accuracy: {ms_t['accuracy'].mean():.4f} ± {ms_t['accuracy'].std():.4f} | "
        f"Macro-F1: {ms_t['macro_f1'].mean():.4f} ± {ms_t['macro_f1'].std():.4f} | "
        f"Unflagged F1: {ms_t['f1_unflagged'].mean():.4f} ± {ms_t['f1_unflagged'].std():.4f}"
    )""",
    )

    _set_src(
        cells[263],
        """final_pred = final_probs.argmax(axis=1)
correct = final_pred == y_test

groups = {
    "Degradation": pd.Series(test["degradation"].values),
    "Class-size tier": pd.Series(test_tiers),
    "Label": pd.Series(np.where(test_unflagged, "unflagged", "suspect")),
}
fig, axes = plt.subplots(1, 3, figsize=(16, 4))
for ax, (title, g) in zip(axes, groups.items()):
    acc = pd.Series(correct).groupby(g).mean()
    if title == "Class-size tier":
        acc = acc.reindex([t for t in TIER_NAMES if t in acc.index])
    ax.bar(acc.index, acc.values, color=GOLD)
    for i, v in enumerate(acc.values):
        ax.text(i, v + 0.015, f"{v:.1%}", ha="center", fontsize=9)
    ax.set_ylim(0, 1.05)
    ax.set_title(f"Test accuracy by {title.lower()}")
plt.tight_layout()
plt.show()

pd.DataFrame({
    t: {
        "test images": int((test_tiers == t).sum()),
        "accuracy": float(correct[test_tiers == t].mean()),
        "macro_f1": float(f1_score(y_test[test_tiers == t], final_pred[test_tiers == t], labels=np.unique(y_test[test_tiers == t]), average="macro")),
    }
    for t in TIER_NAMES
}).T.round(4)""",
    )

    tb = err["tier_breakdown"]
    blur_gain = (float(f_test["acc_blurry"]) - float(frz_s160_test["acc_blurry"])) * 100
    _set_src(
        cells[264],
        f"""<div style="background-color:#FFF4C2; color:#2B2B2B; padding:15px; border-radius:10px; border-left:4px solid #8B4513;">
<h4 style="color:#8B4513;">Held-out test results:</h4>

On the held-out test set (11,998 images), **`{final_name}` with horizontal-flip TTA** reaches **{pct(f_test['accuracy'])}** accuracy, **{f3(f_test['macro_f1'])}** macro-F1, **{f3(f_test['balanced_acc'])}** balanced accuracy, and **{pct(f_test['top5'])}** top-5 accuracy. On unflagged test images, accuracy is **{pct(f_test['acc_unflagged'])}** and macro-F1 is **{f3(f_test['f1_unflagged'])}**. Every metric closely matches validation (within 0.005), confirming zero overfitting to the validation split. Across 3 independent training seeds (42, 123, 456), test accuracy is **{pct(statistics.mean(ms_test_acc))} ± {statistics.stdev(ms_test_acc)*100:.2f}%** and test macro-F1 is **{f4(statistics.mean(ms_test_f1))} ± {f4(statistics.stdev(ms_test_f1))}**.

**Main hypothesis confirmed on degraded images.** Compare frozen ConvNeXt-Small @ 160 px ({pct(frz_s160_test['acc_clean'])} clean, {pct(frz_s160_test['acc_noisy'])} noisy, **{pct(frz_s160_test['acc_blurry'])} blurry**) against our fine-tuned ConvNeXt-Large @ 224 px (**{pct(f_test['acc_clean'])} clean, {pct(f_test['acc_noisy'])} noisy, {pct(f_test['acc_blurry'])} blurry**). Full-backbone fine-tuning lifts blurred accuracy by **{blur_gain:+.1f} percentage points** while also raising clean and noisy accuracy by +{(float(f_test['acc_clean'])-float(frz_s160_test['acc_clean']))*100:.1f} and +{(float(f_test['acc_noisy'])-float(frz_s160_test['acc_noisy']))*100:.1f} points. Flip TTA adds +{(float(f_test['f1_unflagged'])-float(f_no_tta['f1_unflagged'])):.4f} unflagged macro-F1 on test at zero training cost.

**Imbalance remains visible across tiers.** Test accuracy rises from **{pct(tb['small']['accuracy'])}** (small tier, macro-F1 {f3(tb['small']['macro_f1'])}) to **{pct(tb['medium-low']['accuracy'])}** (medium-low), **{pct(tb['medium-high']['accuracy'])}** (medium-high), and **{pct(tb['large']['accuracy'])}** (large, macro-F1 {f3(tb['large']['macro_f1'])}). Both lower sample counts and the 20.5% small-class label-noise rate drive this gap.

**Strict rank preservation across all milestones (test macro-F1):** Baseline CNN ({f3(base_test['macro_f1'])}) < Best scratch CNN ({f3(cnn_test['macro_f1'])}) < Frozen EffNetB0 + recipe ({f3(eff_fe_test['macro_f1'])}) < Fine-tuned EffNetB0 ({f3(eff_ft_test['macro_f1'])}) < Frozen ConvNeXt-Small @ 160 px ({f3(frz_s160_test['macro_f1'])}) < Fine-tuned ConvNeXt-Large @ 224 px + TTA (**{f3(f_test['macro_f1'])}**).

</div>""",
    )

    # -----------------------------------------------------------------
    # 10. Section 26.5 (REMOVE ECE & reliability diagram -> Confidence Histogram ONLY!)
    # -----------------------------------------------------------------
    _set_src(
        cells[280],
        """<div style="background-color:#FAF7F2; color:#2B2B2B; padding:15px; border-radius:10px;">
<h4 style="color:#D4A017;">26.5. Prediction Confidence Distribution</h4>
</div>""",
    )

    _set_src(
        cells[281],
        """Comparing the maximum softmax probability of correct versus wrong test predictions shows how clearly the model separates confident predictions from uncertain ones, and highlights high-confidence disagreements caused by mislabelled test images.""",
    )

    _set_src(
        cells[282],
        """confidence = final_probs.max(axis=1)

fig, ax = plt.subplots(figsize=(9, 4.2))
ax.hist(confidence[correct], bins=30, alpha=0.75, color=GOLD, label=f"Correct (mean = {confidence[correct].mean():.3f})")
ax.hist(confidence[~correct], bins=30, alpha=0.75, color=BROWN, label=f"Wrong (mean = {confidence[~correct].mean():.3f})")
ax.set_xlabel("Maximum softmax probability")
ax.set_ylabel("Number of test images")
ax.set_title("Prediction confidence distribution on the test set")
ax.legend(frameon=False)
plt.tight_layout()
plt.show()

summary_conf = pd.DataFrame({
    "Subset": ["Correct predictions", "All wrong predictions", "Wrong predictions (unflagged)", "Wrong predictions (suspect label)"],
    "Count": [int(correct.sum()), int((~correct).sum()), int((~correct & test_unflagged).sum()), int((~correct & ~test_unflagged).sum())],
    "Mean confidence": [
        confidence[correct].mean(),
        confidence[~correct].mean(),
        confidence[~correct & test_unflagged].mean(),
        confidence[~correct & ~test_unflagged].mean(),
    ],
    "Median confidence": [
        np.median(confidence[correct]),
        np.median(confidence[~correct]),
        np.median(confidence[~correct & test_unflagged]),
        np.median(confidence[~correct & ~test_unflagged]),
    ],
})
summary_conf.round(4)""",
    )

    w_str = ", ".join(f"*{r['']}* ({float(r['f1-score']):.2f})" for r in worst5)
    b_str = ", ".join(f"*{r['']}* ({float(r['f1-score']):.2f})" for r in best5)
    top_pairs_str = ", ".join(
        f"*{r['true_class']} -> {r['predicted_as']}* ({r['errors']})" for r in top_conf[:6]
    )

    _set_src(
        cells[283],
        f"""<div style="background-color:#FFF4C2; color:#2B2B2B; padding:15px; border-radius:10px; border-left:4px solid #8B4513;">
<h4 style="color:#8B4513;">Error analysis summary:</h4>

**Per-class performance (26.1).** The weakest classes are {w_str}, concentrated in the small tier where suspect-label rates reach 16% to 23%. The strongest classes are {b_str}, all with distinctive shapes or colours. Per-class test F1 correlates **{err['spearman_f1_vs_train_images']:+.2f}** (Spearman) with training count and **{err['spearman_f1_vs_suspect_rate']:+.2f}** with suspect-label share.

**Most frequent confusions (26.2).** Top error pairs are semantically close classes that become ambiguous at 64 px: {top_pairs_str}. Errors remain well dispersed: the top 20 confusion pairs represent only **{pct(err['top20_confusions_share_of_errors'])}** of the {err['total_errors']:,} total test errors, and the true label still sits inside the top 5 for **{pct(err['pct_errors_in_top5'])}** of errors.

**Label noise inside measured errors (26.4).** On the {err['n_test_suspect']:,} file-order suspect test images, the final model predicts the given label only **{pct(err['suspect_pred_given'])}** of the time and predicts the surrounding block class **{pct(err['suspect_pred_block'])}** of the time. Those **{err['n_errors_matching_block_class']:,} cases ({pct(err['share_errors_matching_block_class'])} of all measured test errors)** are almost certainly wrong test labels; counting them as correct lifts test accuracy from **{pct(err['measured_test_acc'])}** to **{pct(err['block_adjusted_test_acc'])}**. Among the 24 highest-confidence errors, **{pct(err['suspect_share_in_top24_confident_errors'])}** carry a file-order suspect flag.

**Confidence distribution (26.5).** Correct predictions concentrate near 1.0 (mean **{err['mean_conf_correct']:.3f}**), whereas errors spread much lower (mean **{err['mean_conf_wrong']:.3f}**), with the high-confidence tail of errors dominated by mislabelled test examples.

</div>""",
    )

    _set_src(
        cells[285],
        f"""<div style="background-color:#FFF4C2; color:#2B2B2B; padding:15px; border-radius:10px; border-left:4px solid #8B4513;">
<h4 style="color:#8B4513;">Conclusions, limitations and generative AI disclosure:</h4>

**Main findings**

1. **Data quality and label audit.** Removing the {eda['n_exact_dup_images']} conflicting exact duplicates before splitting prevented leakage. Keeping noisy and blurred images (30.1% of the data) proved mandatory: removing them cut blurred validation accuracy by 8 to 11 points. A 5-fold OOF Logistic Regression audit on frozen ConvNeXt-Large embeddings independently confirmed the file-order suspect detector (0.03% agreement with given labels vs 79.39% agreement with the surrounding block). Across 66 ablation runs on two backbones, `relabel_file_order` without class weights won cleanly; balanced class weights hurt (-0.016 F1) because small classes are 4.4x noisier.
2. **Scratch CNN progression.** Simple augmentation eliminated baseline overfitting (+28.6% macro-F1), Conv-BN-GAP cut parameters by 76% while gaining further accuracy, and KerasTuner Random Search lifted scratch CNN macro-F1 to **{f3(r04b['val_macro_f1'])}** on validation (**{f3(cnn_test['macro_f1'])}** on test, {pct(cnn_test['accuracy'])} accuracy).
3. **Transfer learning, resolution, and full-backbone fine-tuning.** Frozen pre-trained features tripled macro-F1 immediately. Across all four fine-tuned architectures (EfficientNetB0, ConvNeXt-Small, ConvNeXt-Base, ConvNeXt-Large), full-backbone fine-tuning beat top-30% unfreezing by +0.034 to +0.053 unflagged macro-F1 because low-level filters must adapt to 64 px upsampled blur and colour noise. Stopping Stage 1 on `val_loss` and Stage 2 on `val_accuracy` prevented both Stage 1 noise memorisation and Stage 2 premature stopping.
4. **Final single model.** Fine-tuned **`{final_name}`** with horizontal-flip TTA achieves **{pct(f_test['accuracy'])}** test accuracy (**{pct(f_test['acc_unflagged'])}** unflagged, **{pct(err['block_adjusted_test_acc'])}** block-adjusted), **{f3(f_test['macro_f1'])}** macro-F1 (**{f3(f_test['f1_unflagged'])}** unflagged), and **{pct(f_test['top5'])}** top-5 accuracy, lifting blurred test accuracy by **{blur_gain:+.1f} points** over frozen ConvNeXt-Small @ 160 px ({pct(frz_s160_test['acc_blurry'])} to **{pct(f_test['acc_blurry'])}**). Across three independent seeds (42, 123, 456), test macro-F1 is **{f4(statistics.mean(ms_test_f1))} ± {f4(statistics.stdev(ms_test_f1))}**.

**Limitations**

- All pre-trained backbones used ImageNet weights, which share visual classes and likely some source photographs with Tiny ImageNet.
- Validation and test sets retain uncleaned label noise (at least 8.1% via file order plus border errors), making raw accuracy conservative.
- Experiments used one stratified 64/16/20 split; multi-seed variance was measured for the data-quality ablation (3 seeds) and the final model (3 seeds).
- `ConvNeXt-Large` (196.5 M parameters) requires GPU compute for fast inference; where compute is tight, fine-tuned `ConvNeXt-Small` (49.6 M, {f3(r10c['val_f1_unflagged'])} val unflagged F1) or `ConvNeXt-Base` (87.8 M, {f3(r11c['val_f1_unflagged'])} val unflagged F1) offer lighter alternatives.

**Future work**

- Dedicated denoising or deblurring pre-processing (or blur-specific augmentation) for the remaining error concentration on blurred small-tier images.
- Model ensembling or distillation from `ConvNeXt-Large` into a compact deployment model, intentionally excluded here to keep one clean single-model baseline inside course scope.

**Use of Generative AI Tools**

We used Generative AI tools (Anthropic Claude and Google Gemini / Antigravity) as supporting resources during the project. They assisted with debugging GPU memory and environment issues across Colab and Modal, structuring reusable data-loading and evaluation code (feature extraction, OOF label audit, two-stage fine-tuning scripts, and test evaluation), checking methodological alignment against course lectures, and editing the English prose for clarity and conciseness. All code was reviewed and executed by the group on the official dataset, and all experimental designs, results, and interpretations were verified by the group.

</div>""",
    )

    # -----------------------------------------------------------------
    # 11. Insert NEW Sections cleanly (from back to front so indices stay exact!)
    # -----------------------------------------------------------------
    # 11A. Insert Section 23.5 (TTA + 3-Seed Stability Check) right after cell 253
    sec235_cells = [
        _md(
            """<div style="background-color:#FAF7F2; color:#2B2B2B; padding:15px; border-radius:10px;">
<h4 style="color:#D4A017;">23.5. Test-Time Augmentation and 3-Seed Stability Check</h4>
</div>

We run two final validation checks on our winning single model (`12c_tl_convnext_large_224_ft_all`) before touching the test set:
1. **Horizontal-flip Test-Time Augmentation (TTA):** average predicted probabilities of each validation image and its horizontal mirror (matching training augmentation). Kept only if validation unflagged macro-F1 improves.
2. **3-seed stability check (seeds 42, 123, 456):** retrain the full Stage 1 + Stage 2 pipeline with two additional random seeds to measure run-to-run variance on a single model (no ensemble)."""
        ),
        _code(
            """def predict_proba(model, X, tta=False, batch_size=64):
    \"\"\"Predict class probabilities; if tta=True, average with horizontally flipped images.\"\"\"
    probs = model.predict(X, batch_size=batch_size, verbose=0)
    if tta:
        flipped = np.ascontiguousarray(X[:, :, ::-1])
        probs = (probs + model.predict(flipped, batch_size=batch_size, verbose=0)) / 2.0
    return probs


tta_json = os.path.join(OUTPUT_DIR, "tta_val_summary.json")
if (not RETRAIN) and os.path.exists(tta_json):
    tta_info = json.load(open(tta_json))
    USE_TTA = bool(tta_info["use_tta"])
    tta_comparison = pd.DataFrame({
        "Without TTA": tta_info["val_no_tta"],
        "With horizontal-flip TTA": tta_info["val_with_tta"],
    }).T
else:
    win_m = keras.models.load_model(os.path.join(MODELS_DIR, f"{BEST_CNX}.keras"))
    m_no = evaluate_probs(predict_proba(win_m, X_val, tta=False), y_val, val_unflagged)
    m_yes = evaluate_probs(predict_proba(win_m, X_val, tta=True), y_val, val_unflagged)
    USE_TTA = bool(m_yes["f1_unflagged"] > m_no["f1_unflagged"])
    tta_comparison = pd.DataFrame({"Without TTA": m_no, "With horizontal-flip TTA": m_yes}).T
    del win_m

print(f"Use horizontal-flip TTA for {BEST_CNX}: {USE_TTA}")
display(tta_comparison.round(4))

ms_val_csv = os.path.join(OUTPUT_DIR, "multiseed_val.csv")
if os.path.exists(ms_val_csv):
    ms_v = pd.read_csv(ms_val_csv)
    print("\\n3-Seed Stability on Validation Set (seeds 42, 123, 456):")
    display(ms_v.round(4))
    print(
        f"Validation mean ± std -> Accuracy: {ms_v['val_accuracy'].mean():.4f} ± {ms_v['val_accuracy'].std():.4f} | "
        f"Macro-F1: {ms_v['val_macro_f1'].mean():.4f} ± {ms_v['val_macro_f1'].std():.4f} | "
        f"Unflagged F1: {ms_v['val_f1_unflagged'].mean():.4f} ± {ms_v['val_f1_unflagged'].std():.4f}"
    )"""
        ),
    ]
    cells[254:254] = sec235_cells

    # 11B. Insert Section 8.3 (5-Fold OOF Logistic Regression Audit) right after cell 116
    sec83_cells = [
        _md(
            """<div style="background-color:#FAF7F2; color:#2B2B2B; padding:15px; border-radius:10px;">
<h4 style="color:#D4A017;">8.3. Out-of-Fold Label Audit on Frozen ConvNeXt Embeddings</h4>
</div>

The file-order check in Section 8.2 catches isolated sandwiched labels, which is a conservative lower bound (it misses errors at run boundaries and consecutive errors). To verify the file-order signal independently and quantify remaining border noise without touching validation or test labels, we run **5-fold `StratifiedKFold` out-of-fold Logistic Regression** on L2-normalized frozen `ConvNeXt-Large @ 224 px` embeddings of the training split only."""
        ),
        _code(
            """oof_summary_path = os.path.join(OUTPUT_DIR, "oof_audit_summary.json")
oof_csv_path = os.path.join(OUTPUT_DIR, "oof_label_audit.csv")

if os.path.exists(oof_summary_path) and os.path.exists(oof_csv_path):
    oof_summary = json.load(open(oof_summary_path))
    oof_audit = pd.read_csv(oof_csv_path)
    print("Loaded 5-fold StratifiedKFold OOF Logistic Regression audit (training split only):")
    for k, v in oof_summary.items():
        print(f"  {k}: {v}")
else:
    print("OOF audit file not found; run Stage 3 feature extraction first to generate outputs/oof_label_audit.csv.")
    oof_summary = {"n_oof_only_suspect_train": 0}

if os.path.exists(oof_csv_path):
    fo_sub = oof_audit[oof_audit["file_order_suspect"]]
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    ax.hist(oof_audit.loc[~oof_audit["file_order_suspect"], "p_given"], bins=30, alpha=0.75, color=GOLD, label="Unflagged train images")
    ax.hist(fo_sub["p_given"], bins=30, alpha=0.80, color=BROWN, label="File-order suspect train images")
    ax.set_xlabel("5-fold OOF predicted probability of the given label")
    ax.set_ylabel("Number of training images")
    ax.set_title("Independent 5-fold OOF verification of file-order suspect labels")
    ax.legend(frameon=False)
    plt.tight_layout()
    plt.show()"""
        ),
    ]
    cells[117:117] = sec83_cells

    # Save assembled notebook
    nb["cells"] = cells
    with open(TARGET_NB, "w") as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)

    # Automated compliance audit against Tabela_tecnicas_Grupo7.pdf + personal info check
    full_text = "\n".join("".join(c["source"]) for c in cells)
    banned = [
        "label_smoothing",
        "label smoothing",
        "reliability diagram",
        "expected calibration error",
        "[student number]",
    ]
    found = [b for b in banned if b in full_text.lower()]
    print(f"Wrote {TARGET_NB} ({len(cells)} cells). Banned terms found: {found}")
    if found:
        raise ValueError(f"Notebook still contains banned terms: {found}")


if __name__ == "__main__":
    build()
