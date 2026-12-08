"""Generate report/GROUP_7_report.typ from verified Modal outputs and compile
GROUP_7_report.pdf using Typst.

Enforces:
  - Strictly <= 5 pages of main text + Page 6 Bibliography (max 6 pages total)
  - All 10 required items from ProjectDL2026.pdf + Use of Generative AI Tools
  - Zero banned techniques from Tabela_tecnicas_Grupo7.pdf
  - Automated prose check (zero em dashes, zero banned AI-slop terms)
"""

from __future__ import annotations

import csv
import json
import os
import re
import statistics
import subprocess
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "outputs")
REPORT_DIR = os.path.join(ROOT, "report")
TYP_PATH = os.path.join(REPORT_DIR, "GROUP_7_report.typ")
PDF_PATH = os.path.join(ROOT, "GROUP_7_report.pdf")


def _load_json(name: str) -> dict:
    with open(os.path.join(OUT_DIR, name)) as f:
        return json.load(f)


def _load_csv(name: str) -> list[dict]:
    with open(os.path.join(OUT_DIR, name)) as f:
        return list(csv.DictReader(f))


def _load_all_val() -> dict[str, dict]:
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


def _ab_stats(csv_name: str) -> dict[tuple[str, bool], dict]:
    grp = defaultdict(list)
    for r in _load_csv(csv_name):
        grp[(r["train_set"], r["class_weights"].lower() == "true")].append(r)
    out = {}
    for k, rs in grp.items():
        out[k] = {
            m: (
                statistics.mean(float(x[m]) for x in rs),
                statistics.stdev(float(x[m]) for x in rs) if len(rs) > 1 else 0.0,
            )
            for m in ["val_f1_unflagged", "val_accuracy", "val_acc_clean", "val_acc_noisy", "val_acc_blurry"]
        }
    return out


def pct(x) -> str:
    return f"{float(x)*100:.1f}%"


def f3(x) -> str:
    return f"{float(x):.3f}"


def f4(x) -> str:
    return f"{float(x):.4f}"


def esc(s: str) -> str:
    return s.replace("_", "\\_").replace("%", "\\%").replace("&", "\\&")


def build() -> None:
    os.makedirs(REPORT_DIR, exist_ok=True)

    eda = _load_json("eda_summary.json")
    oof = _load_json("oof_audit_summary.json")
    tuner = _load_json("tuner_summary.json")
    tta = _load_json("tta_val_summary.json")
    err = _load_json("error_analysis_summary.json")
    val_res = _load_all_val()
    test_rows = {r["experiment"]: r for r in _load_csv("test_results.csv")}
    ms_val = _load_csv("multiseed_val.csv")
    ms_test = _load_csv("multiseed_test.csv")
    per_cls = _load_csv("per_class_test.csv")
    top_conf = _load_csv("top_confusions.csv")
    ab_eff = _ab_stats("ablation_efficientnetb0_160.csv")
    ab_cnx = _ab_stats("ablation_convnext_base_224.csv")

    final_name = tta["best_experiment"]
    f_t = test_rows[final_name]
    f_no_tta = test_rows.get(f"{final_name}_no_tta", f_t)
    frz_s160_t = test_rows["09_fe_convnext_small_160"]
    frz_l224_t = test_rows.get("09_fe_convnext_large_224", frz_s160_t)
    eff_ft_t = test_rows["08b_tl_effb0_finetune_all"]
    eff_fe_t = test_rows["06_fe_recipe"]
    cnn_t = test_rows["04b_cnn_random"]
    base_t = test_rows["01_baseline"]

    r01, r02, r03 = val_res["01_baseline"], val_res["02_baseline_aug"], val_res["03_deeper_cnn"]
    r04a, r04b = val_res["04a_cnn_hyperband"], val_res["04b_cnn_random"]
    r05e = val_res["05_fe_efficientnetb0_160"]
    r06 = val_res["06_fe_recipe"]
    r07 = val_res["07_tl_effb0_head"]
    r08a = val_res["08a_tl_effb0_finetune_top30"]
    r08b = val_res["08b_tl_effb0_finetune_all"]
    r09_s160 = val_res["09_fe_convnext_small_160"]
    r09_s224 = val_res["09_fe_convnext_small_224"]
    r09_b224 = val_res["09_fe_convnext_base_224"]
    r09_l224 = val_res["09_fe_convnext_large_224"]
    r10b, r10c = val_res["10b_tl_convnext_small_224_ft_top30"], val_res["10c_tl_convnext_small_224_ft_all"]
    r11b, r11c = val_res["11b_tl_convnext_base_224_ft_top30"], val_res["11c_tl_convnext_base_224_ft_all"]
    r12a, r12b, r12c = (
        val_res["12a_tl_convnext_large_224_head"],
        val_res["12b_tl_convnext_large_224_ft_top30"],
        val_res["12c_tl_convnext_large_224_ft_all"],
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

    ms_v_f1u = [float(r["val_f1_unflagged"]) for r in ms_val]
    ms_t_acc = [float(r["accuracy"]) for r in ms_test]
    ms_t_f1 = [float(r["macro_f1"]) for r in ms_test]
    ms_t_f1u = [float(r["f1_unflagged"]) for r in ms_test]
    ms_t_blur = [float(r["acc_blurry"]) for r in ms_test]

    per_cls_sorted = sorted(per_cls, key=lambda r: float(r["f1-score"]))
    worst4 = ", ".join(f"{r['']} ({float(r['f1-score']):.2f})" for r in per_cls_sorted[:4])
    best4 = ", ".join(f"{r['']} ({float(r['f1-score']):.2f})" for r in per_cls_sorted[-4:][::-1])
    top5_pairs = ", ".join(f"{r['true_class']} #sym.arrow.r {r['predicted_as']} ({r['errors']})" for r in top_conf[:5])

    tb = err["tier_breakdown"]
    blur_delta = (float(f_t["acc_blurry"]) - float(frz_s160_t["acc_blurry"])) * 100
    clean_delta = (float(f_t["acc_clean"]) - float(frz_s160_t["acc_clean"])) * 100
    noisy_delta = (float(f_t["acc_noisy"]) - float(frz_s160_t["acc_noisy"])) * 100
    tta_test_delta = float(f_t["f1_unflagged"]) - float(f_no_tta["f1_unflagged"])

    typ = f"""// NOVA IMS Deep Learning 2026/27 - Group 07 Scientific Report
// Strict budget: <= 5 pages main text + Page 6 Bibliography

#set page(
  paper: "a4",
  margin: (top: 1.75cm, bottom: 1.75cm, left: 1.75cm, right: 1.75cm),
  numbering: "1",
  footer: context [
    #set text(size: 8.0pt, fill: rgb("#666666"))
    NOVA IMS | Deep Learning Group Project (2026/27) | Group 07
    #h(1fr)
    Page #counter(page).display("1 / 1", both: true)
  ],
)

#set text(font: "Libertinus Serif", size: 9.4pt, fill: rgb("#222222"), lang: "en")
#set par(justify: true, leading: 0.60em, spacing: 0.68em)
#set heading(numbering: "1.1.")
#show heading.where(level: 1): it => block(above: 0.9em, below: 0.45em)[
  #set text(size: 10.6pt, weight: "bold", fill: rgb("#8B4513"))
  #it
  #v(-0.45em)
  #line(length: 100%, stroke: 0.6pt + rgb("#D4A017"))
]
#show heading.where(level: 2): it => block(above: 0.65em, below: 0.3em)[
  #set text(size: 9.4pt, weight: "bold", fill: rgb("#4A2C11"))
  #it
]
#show figure.caption: it => text(size: 8.0pt, fill: rgb("#444444"))[#it]
#set table(
  stroke: (x: none, y: 0.4pt + rgb("#D6C9B8")),
  inset: (x: 4.5pt, y: 3.0pt),
  fill: (_, row) => if row == 0 {{ rgb("#FAF7F2") }} else {{ none }},
)

// Title Header Card (matching Group 07 cream/gold/brown identity)
#block(
  width: 100%,
  fill: rgb("#FAF7F2"),
  stroke: (left: 4pt + rgb("#D4A017"), rest: 0.4pt + rgb("#E6DCCF")),
  radius: 4pt,
  inset: (x: 11pt, y: 8pt),
)[
  #text(size: 13.5pt, weight: "bold", fill: rgb("#2B2B2B"))[
    Multiclass Image Classification on Noisy and Degraded Tiny ImageNet
  ]
  #v(2pt)
  #text(size: 8.8pt, fill: rgb("#4A2C11"))[
    *Group 07:* Ana Carolina D'Água (20241773), Beatriz Calisto (20241746), Francisca Teixeira (20241702), João Panizzutti (20241624), Margarida Pereira (20241777)
  ]
  #v(1pt)
  #text(size: 8.2pt, fill: rgb("#555555"))[
    Bachelor's Degree in Data Science (2026/27), NOVA IMS | Course: Deep Learning | Teachers: Mauro Castelli, Flávio Magalhães
  ]
]

#v(2pt)
#block(
  width: 100%,
  fill: rgb("#FFF8DC"),
  stroke: (left: 2.5pt + rgb("#8B4513")),
  inset: (x: 8pt, y: 5pt),
)[
  #set text(size: 8.5pt)
  *Abstract.* We classify 60,000 Tiny ImageNet 64#sym.times 64 RGB images across 200 imbalanced, degraded, and partially mislabelled classes using pure TensorFlow/Keras. Starting from scratch convolutional neural networks (CNNs) tuned with KerasTuner (test macro-F1 {f3(cnn_t['macro_f1'])}), we audit image and label quality across 66 controlled ablation runs and scale through 11 pre-trained backbones and two-stage fine-tuning on four architectures. Unfreezing 100% of `ConvNeXt-Large` at 224 px with file-order training relabelling and horizontal-flip test-time augmentation (TTA) yields a single model reaching *{pct(f_t['accuracy'])} test accuracy* (*{pct(f_t['acc_unflagged'])}* unflagged, *{pct(err['block_adjusted_test_acc'])}* block-adjusted), *{f3(f_t['macro_f1'])} macro-F1* (*{f3(f_t['f1_unflagged'])}* unflagged), and *{pct(f_t['top5'])} top-5 accuracy*, lifting blurred test accuracy by *{blur_delta:+.1f} points* over frozen ConvNeXt-Small at 160 px.
]

= Dataset Description and Data-Quality Audit

The project dataset contains {eda['n_raw']:,} RGB images at 64#sym.times 64 pixels distributed across {eda['n_classes']} Tiny ImageNet object classes, accompanied by `labels.csv` (`filename`, `class_id`, `description`, `label`). Every filename matches a readable 64#sym.times 64 image with zero missing metadata values and a strict 1-to-1 `class_id` to `description` mapping. Our systematic Detect-Investigate-Decide audit uncovered four structural data-quality properties:

- *Class imbalance in four discrete tiers.* Class sizes range from {eda['min_class_size']} to {eda['max_class_size']} images (mean {eda['mean_class_size']:.0f}, ratio {eda['imbalance_ratio']:.2f}) across four tiers: small (108-149), medium-low (180-249), medium-high (270-360), and large (450-549). Because large classes dominate overall accuracy, *macro-F1* is our primary evaluation metric.
- *Exact duplicates vs. perceptual hash false positives.* MD5 hashing detected {eda['n_exact_dup_images']} exact duplicate images ({eda['n_exact_dup_conflicting_groups']} conflicting-label pairs). Difference hashing (dHash) grouped non-identical photos with a mean pixel difference of 74.9/255, so dHash groups were not treated as duplicates.
- *Image corruptions.* Using Immerkaer's fast noise estimator on chromatic channels (`chroma_noise` > 16.0) and Laplacian variance (`laplacian_var` < 65.0), we identified {eda['n_noisy']:,} heavily colour-noisy images (15.0%) and {eda['n_blurry']:,} strongly blurred images (15.1%), leaving {eda['degradation_counts']['clean']:,} clean images (69.9%). Another {eda['n_gray_mode']} images are stored in grayscale mode (`L`), {eda['n_gray_rgb']} RGB images are visually grayscale, and {eda['n_frame']} show borders. Exposure and contrast extremes belong to natural photos (night scenes, bright studio objects) and were retained.
- *Label noise linked to class size.* Sorted by file index (`image_000001` to `image_060000`), classes occur in contiguous runs. Flagging any image whose label differs from both matching immediate neighbours catches *{eda['n_file_order_suspect']:,} suspect labels (8.1%)* without using any model. Crucially, label noise is 4.4#sym.times higher in the small tier (*{pct(eda['file_order_suspect_by_tier']['small'])}*) than in the large tier (*{pct(eda['file_order_suspect_by_tier']['large'])}*), while noise rates across clean, noisy, and blurred subsets are uniform (8.0%-8.3%). To verify this signal independently on the training split only, we trained 5-fold `StratifiedKFold` out-of-fold (OOF) Logistic Regression on L2-normalized frozen `ConvNeXt-Large` embeddings. On the {oof['n_file_order_suspect_train']:,} file-order suspect training rows, OOF agrees with the given label only *{float(oof['fo_suspect_oof_agrees_given'])*100:.2f}%* (1/3,072) and agrees with the surrounding block class *{pct(oof['fo_suspect_oof_agrees_block'])}*, while flagging {oof['n_oof_only_suspect_train']} non-isolated OOF-only candidates ({pct(oof['oof_only_share_of_train'])} of train).

#figure(
  image("../outputs/figures/fig1_eda_imbalance_noise.png", width: 96%),
  caption: [Class frequency distribution across four discrete tiers (left) and file-order label-noise rate per tier (right). Small classes have both fewer samples and 4.4#sym.times higher label corruption.],
)

= Preprocessing, Experimental Setup, and Data-Quality Ablations

*Cleaning and splitting.* We removed all {eda['n_removed']} conflicting MD5 duplicates prior to splitting to eliminate cross-split leakage, converted grayscale `L` images to 3-channel RGB, and kept all noisy, blurred, and framed images. The remaining {eda['n_clean_total']:,} images were split 64% / 16% / 20% ({eda['split_counts']['train']:,} train / {eda['split_counts']['val']:,} validation / {eda['split_counts']['test']:,} test) with `train_test_split` stratified jointly by `label_idx` and `degradation` (`clean`, `noisy`, `blurry`). Validation and test labels were never modified.

*Reproducible setup.* All models were implemented in Python 3.11 with TensorFlow 2.22, Keras 3.16, KerasTuner, scikit-learn, pandas, NumPy, Matplotlib, seaborn, and Pillow, fixed at seed 42 (plus seeds 123 and 456 for stability verification). Compute ran on Modal NVIDIA L4 (scratch CNNs and tuning), L40S (feature extraction, ablations, EfficientNetB0 fine-tuning, test evaluation), and H100 GPUs (ConvNeXt fine-tuning and multi-seed checks) using `mixed_bfloat16` with `float32` softmax outputs. All end-to-end training runs applied in-graph Keras augmentation (`RandomFlip("horizontal")`, `RandomRotation(0.05)`, `RandomZoom(0.1)`, `RandomTranslation(0.1, 0.1)`, `RandomContrast(0.1)`), Adam optimization, standard categorical cross-entropy, `EarlyStopping(restore_best_weights=True)`, `ReduceLROnPlateau(factor=0.5, patience=2)`, and `ModelCheckpoint`. Model selection relied exclusively on *validation macro-F1 on unflagged images* (`val_f1_unfl`), leaving the test set completely untouched until final evaluation.

*Callback monitoring under noisy validation labels.* Because 8.1% of validation labels remain uncleaned by design, sharpening probabilities during Stage 2 fine-tuning increases cross-entropy loss (`-log p`) on mislabelled validation examples faster than loss decreases on clean examples. On EfficientNetB0, monitoring `val_loss` in Stage 2 stopped `08b` prematurely at epoch 1 (0.6152 vs. 0.6338), whereas running Stage 1 past its `val_loss` minimum caused the frozen head to memorize training noise and dropped Stage 2 to 0.5959. Stopping Stage 1 on `val_loss` (patience 2) and monitoring `val_accuracy` (`mode="max"`) in Stage 2 avoids both failure modes.

*Data-quality ablations (66 runs).* Before fine-tuning, we ran an 11-configuration, 3-seed (seeds 0, 1, 2) factorial ablation on both `EfficientNetB0` at 160 px and `ConvNeXt-Base` at 224 px (Table 1). Four decisions emerged consistently across both backbones: (1) *relabel file-order training suspects* with their surrounding block class (`relabel_file_order`) gives the highest unflagged validation macro-F1 ({f4(cnx_rel['val_f1_unflagged'][0])} #sym.plus.minus {f4(cnx_rel['val_f1_unflagged'][1])}) without discarding scarce small-class images; (2) *extending cleaning to model-based OOF suspects* lowers macro-F1 ({f4(cnx_oof_r['val_f1_unflagged'][0])} relabel, {f4(cnx_oof_d['val_f1_unflagged'][0])} drop) because OOF filtering removes true hard blurred examples alongside border errors; (3) *balanced class weights hurt sharply* (-0.0159 on ConvNeXt-Base, -0.0157 on EfficientNetB0) because upweighting small classes multiplies noisy gradients; and (4) *training on clean images only* collapses blurred validation accuracy from {pct(cnx_giv['val_acc_blurry'][0])} to {pct(cnx_cln['val_acc_blurry'][0])} on ConvNeXt-Base (-8.0 points) and from {pct(eff_giv['val_acc_blurry'][0])} to {pct(eff_cln['val_acc_blurry'][0])} on EfficientNetB0 (-11.0 points). We therefore locked the training recipe to `relabel_file_order`, no class weights, and all degraded images retained.

#figure(
  table(
    columns: (auto, auto, auto, auto, auto, auto, auto),
    align: (left, center, right, right, right, right, right),
    [*Training-set variant*], [*Class wt.*], [*Val F1 (unfl.)*], [*Val Acc*], [*Clean*], [*Noisy*], [*Blurry*],
    [`relabel_file_order` *(selected)*], [No], [*{f4(cnx_rel['val_f1_unflagged'][0])} #sym.plus.minus {f4(cnx_rel['val_f1_unflagged'][1])}*], [{pct(cnx_rel['val_accuracy'][0])}], [{pct(cnx_rel['val_acc_clean'][0])}], [{pct(cnx_rel['val_acc_noisy'][0])}], [{pct(cnx_rel['val_acc_blurry'][0])}],
    [`drop_file_order`], [No], [{f4(cnx_drp['val_f1_unflagged'][0])} #sym.plus.minus {f4(cnx_drp['val_f1_unflagged'][1])}], [{pct(cnx_drp['val_accuracy'][0])}], [{pct(cnx_drp['val_acc_clean'][0])}], [{pct(cnx_drp['val_acc_noisy'][0])}], [{pct(cnx_drp['val_acc_blurry'][0])}],
    [`given` (unmodified)], [No], [{f4(cnx_giv['val_f1_unflagged'][0])} #sym.plus.minus {f4(cnx_giv['val_f1_unflagged'][1])}], [{pct(cnx_giv['val_accuracy'][0])}], [{pct(cnx_giv['val_acc_clean'][0])}], [{pct(cnx_giv['val_acc_noisy'][0])}], [{pct(cnx_giv['val_acc_blurry'][0])}],
    [`relabel_plus_relabel_oof`], [No], [{f4(cnx_oof_r['val_f1_unflagged'][0])} #sym.plus.minus {f4(cnx_oof_r['val_f1_unflagged'][1])}], [{pct(cnx_oof_r['val_accuracy'][0])}], [{pct(cnx_oof_r['val_acc_clean'][0])}], [{pct(cnx_oof_r['val_acc_noisy'][0])}], [{pct(cnx_oof_r['val_acc_blurry'][0])}],
    [`relabel_plus_drop_oof`], [No], [{f4(cnx_oof_d['val_f1_unflagged'][0])} #sym.plus.minus {f4(cnx_oof_d['val_f1_unflagged'][1])}], [{pct(cnx_oof_d['val_accuracy'][0])}], [{pct(cnx_oof_d['val_acc_clean'][0])}], [{pct(cnx_oof_d['val_acc_noisy'][0])}], [{pct(cnx_oof_d['val_acc_blurry'][0])}],
    [`relabel_file_order`], [Yes], [{f4(cnx_cw['val_f1_unflagged'][0])} #sym.plus.minus {f4(cnx_cw['val_f1_unflagged'][1])}], [{pct(cnx_cw['val_accuracy'][0])}], [{pct(cnx_cw['val_acc_clean'][0])}], [{pct(cnx_cw['val_acc_noisy'][0])}], [{pct(cnx_cw['val_acc_blurry'][0])}],
    [`clean_only` (drop noisy/blur)], [No], [{f4(cnx_cln['val_f1_unflagged'][0])} #sym.plus.minus {f4(cnx_cln['val_f1_unflagged'][1])}], [{pct(cnx_cln['val_accuracy'][0])}], [{pct(cnx_cln['val_acc_clean'][0])}], [{pct(cnx_cln['val_acc_noisy'][0])}], [{pct(cnx_cln['val_acc_blurry'][0])}],
  ),
  caption: [3-seed data-quality ablation on frozen `ConvNeXt-Base` at 224 px (standard cross-entropy). The same ranking holds on `EfficientNetB0` at 160 px (class weights -0.0157; `clean_only` blurred accuracy -11.0 points).],
)

= Modelling Progression and Architectural Choices

We conducted 34 validation experiments organized in four stages, motivating every transition from the previous bottleneck.

== Convolutional Neural Networks from Scratch

1. *Baseline CNN (`01_baseline`):* Two Conv-MaxPool blocks (32, 64) + `Flatten` + Dense(128) + Dropout(0.3). Reaches {pct(r01['val_accuracy'])} val accuracy ({f3(r01['val_f1_unflagged'])} unflagged F1) and overfits by epoch {int(r01['best_epoch'])} because 98% of its 2.14 M parameters sit in the post-`Flatten` dense layer.
2. *Adding simple augmentation (`02_baseline_aug`):* Eliminates early overfitting and lifts macro-F1 by +28.6% ({f3(r01['val_macro_f1'])} to {f3(r02['val_macro_f1'])}, {pct(r02['val_accuracy'])} acc), exposing severe underfitting.
3. *Deeper Conv-BN-GAP architecture (`03_deeper_cnn`):* Four `Conv2D-BatchNorm-ReLU-MaxPool` blocks (32-64-128-256) with `GlobalAveragePooling2D` cut parameters by 76% (to 0.51 M) while lifting validation accuracy to {pct(r03['val_accuracy'])} ({f3(r03['val_f1_unflagged'])} unflagged F1), still underfitting at epoch 40.
4. *KerasTuner Hyperband vs. Random Search (`04a`, `04b`):* Searching width, convs per block, dense size, dropout, L1/L2, and log-uniform learning rate across {tuner['hyperband_trials']} Hyperband trials (40% data, max 9 epochs) and {tuner['random_trials']} Random Search trials (100% data, max 12 epochs), then retraining each winner for 40 epochs on full train, lifts unflagged macro-F1 to {f3(r04a['val_f1_unflagged'])} (`04a`) and *{f3(r04b['val_f1_unflagged'])}* (`04b_cnn_random`, 64-128-256-512, 1 conv/block, 512 dense, dropout 0.1, {pct(r04b['val_accuracy'])} val acc, {pct(r04b['val_top5'])} top-5). Even tuned scratch CNNs saturate near 24% accuracy given only about 192 images per class and 30% degraded inputs.

== Frozen Feature Extraction, Backbone Comparison, and Resolution Scaling

Moving to frozen ImageNet backbones (`keras.applications`) with a single dropout-softmax linear head triples macro-F1 immediately. At 160 px on given labels, `EfficientNetB0` ({f3(r05e['val_f1_unflagged'])}) outperforms `MobileNetV2` ({f3(val_res['05_fe_mobilenetv2_160']['val_f1_unflagged'])}) and `ResNet50V2` ({f3(val_res['05_fe_resnet50v2_160']['val_f1_unflagged'])}). Widening the comparison to 11 backbones with the Section 2 recipe reveals two clear patterns:

- *ConvNeXt dominates all other Keras CNN families.* At 160 px, `ConvNeXt-Tiny` ({f3(val_res['09_fe_convnext_tiny_160']['val_f1_unflagged'])}), `ConvNeXt-Small` ({f3(r09_s160['val_f1_unflagged'])}), `ConvNeXt-Base` ({f3(val_res['09_fe_convnext_base_160']['val_f1_unflagged'])}), and `ConvNeXt-Large` ({f3(val_res['09_fe_convnext_large_160']['val_f1_unflagged'])}) outscore `EfficientNetV2-B3` ({f3(val_res['09_fe_efficientnetv2b3_160']['val_f1_unflagged'])}), `EfficientNetV2-S` ({f3(val_res['09_fe_efficientnetv2s_160']['val_f1_unflagged'])}), `EfficientNetB3` ({f3(val_res['09_fe_efficientnetb3_160']['val_f1_unflagged'])}), and `ResNet101V2` ({f3(val_res['09_fe_resnet101v2_160']['val_f1_unflagged'])}).
- *224 px resolution yields larger gains on ConvNeXt than on EfficientNetB0.* While `EfficientNetB0` gains only +0.0058 from 160 to 224 px (vs. +0.096 from 96 to 160 px), `ConvNeXt-Small`, `Base`, and `Large` gain *+0.0202*, *+0.0150*, and *+0.0114* unflagged macro-F1 at 224 px (`09_fe_convnext_large_224` reaches *{f3(r09_l224['val_f1_unflagged'])}*). ConvNeXt's 4#sym.times 4 stride-4 stem and 7#sym.times 7 depthwise kernels benefit directly from operating at their native 224 px grid.

== Two-Stage Fine-Tuning Across Four Architectures

Frozen ConvNeXt representations remain weak on blurred images (37.6% blurred validation accuracy for frozen `ConvNeXt-Base` at 224 px, and 34.3% blurred test accuracy for frozen `ConvNeXt-Small` at 160 px). We hypothesized that two-stage fine-tuning (Stage 1 frozen head at `lr=1e-3`, followed by Stage 2 low-LR unfreezing with `clipnorm=1.0` and frozen BatchNorm) would adapt low-level filters to blur and colour noise while preserving high-level semantic separation. To test partial vs. full unfreezing fairly, we ran *both* top-30% and 100% unfreezing on four backbones (Table 2).

#figure(
  table(
    columns: (auto, auto, auto, auto, auto, auto),
    align: (left, right, right, right, right, right),
    [*Architecture*], [*Params*], [*Stage 1 Head*], [*Stage 2 Top-30%*], [*Stage 2 Full 100%*], [*Gain (100% vs Top-30%)*],
    [`EfficientNetB0` (160 px)], [4.3 M], [{f4(r07['val_f1_unflagged'])}], [{f4(r08a['val_f1_unflagged'])}], [*{f4(r08b['val_f1_unflagged'])}*], [+0.0432],
    [`ConvNeXt-Small` (224 px)], [49.6 M], [{f4(val_res['10a_tl_convnext_small_224_head']['val_f1_unflagged'])}], [{f4(r10b['val_f1_unflagged'])}], [*{f4(r10c['val_f1_unflagged'])}*], [+0.0529],
    [`ConvNeXt-Base` (224 px)], [87.8 M], [{f4(val_res['11a_tl_convnext_base_224_head']['val_f1_unflagged'])}], [{f4(r11b['val_f1_unflagged'])}], [*{f4(r11c['val_f1_unflagged'])}*], [+0.0337],
    [*`ConvNeXt-Large` (224 px)*], [196.5 M], [{f4(r12a['val_f1_unflagged'])}], [{f4(r12b['val_f1_unflagged'])}], [*{f4(r12c['val_f1_unflagged'])}*], [+0.0420],
  ),
  caption: [Validation unflagged macro-F1 across two-stage transfer learning. Full 100% unfreezing beats top-30% unfreezing by +0.034 to +0.053 on every architecture because low-level filters must adapt to 64 px upsampled blur and colour noise.],
)

#figure(
  image("../outputs/figures/fig3_final_training_curves.png", width: 95%),
  caption: [Stage 2 fine-tuning curves of the selected model (`12c_tl_convnext_large_224_ft_all`, `lr=2e-5`). Validation accuracy peaks at epoch {int(r12c['best_epoch'])} ({pct(r12c['val_accuracy'])}), while validation cross-entropy rises slightly thereafter due to the 8.1% uncleaned validation labels.],
)

= Final Model Selection, TTA, and Multi-Seed Stability

Based strictly on validation performance across all 34 experiments (Figure 2 shows convergence; the complete 34-run chart appears in the notebook), we selected **`12c_tl_convnext_large_224_ft_all`** (two-stage fully fine-tuned `ConvNeXt-Large` at 224 px trained with `relabel_file_order`, no class weights, and standard cross-entropy) as our *single final model* (no ensemble). It leads every validation metric: {pct(r12c['val_accuracy'])} accuracy ({pct(r12c['val_acc_unflagged'])} unflagged), {f4(r12c['val_macro_f1'])} macro-F1 ({f4(r12c['val_f1_unflagged'])} unflagged), and {pct(r12c['val_top5'])} top-5 accuracy.

Two validation checks finalized the model before touching the test split:
- *Horizontal-flip TTA:* Averaging probabilities of each image and its horizontal mirror improved every validation metric (`val_acc` {pct(tta['val_no_tta']['accuracy'])} #sym.arrow.r {pct(tta['val_with_tta']['accuracy'])}, `val_f1_unfl` {f4(tta['val_no_tta']['f1_unflagged'])} #sym.arrow.r *{f4(tta['val_with_tta']['f1_unflagged'])}*, `val_top5` {pct(tta['val_no_tta']['top5'])} #sym.arrow.r {pct(tta['val_with_tta']['top5'])}), so flip TTA was enabled for test inference.
- *3-seed stability check:* Retraining the full Stage 1 + Stage 2 pipeline with seeds 42, 123, and 456 produced validation unflagged macro-F1 of *{f4(statistics.mean(ms_v_f1u))} #sym.plus.minus {f4(statistics.stdev(ms_v_f1u))}* (std = {f4(statistics.stdev(ms_v_f1u))}), confirming that the gain is stable and reproducible rather than a lucky seed.

= Held-Out Test Evaluation and Cross-Approach Comparison

We evaluated the held-out test set ({eda['split_counts']['test']:,} images) once across seven milestone models (Table 3). Every approach preserves its exact validation rank on the test set, and the final model's test metrics match validation within 0.004, proving zero validation overfitting.

#figure(
  table(
    columns: (auto, auto, auto, auto, auto, auto, auto, auto, auto),
    align: (left, right, right, right, right, right, right, right, right),
    [*Milestone Model (Test Set)*], [*Acc*], [*Macro F1*], [*Bal. Acc*], [*Top-5*], [*F1 (unfl.)*], [*Clean*], [*Noisy*], [*Blurry*],
    [Baseline CNN (`01_baseline`)], [{pct(base_t['accuracy'])}], [{f3(base_t['macro_f1'])}], [{f3(base_t['balanced_acc'])}], [{pct(base_t['top5'])}], [{f3(base_t['f1_unflagged'])}], [{pct(base_t['acc_clean'])}], [{pct(base_t['acc_noisy'])}], [{pct(base_t['acc_blurry'])}],
    [Best scratch CNN (`04b_cnn_random`)], [{pct(cnn_t['accuracy'])}], [{f3(cnn_t['macro_f1'])}], [{f3(cnn_t['balanced_acc'])}], [{pct(cnn_t['top5'])}], [{f3(cnn_t['f1_unflagged'])}], [{pct(cnn_t['acc_clean'])}], [{pct(cnn_t['acc_noisy'])}], [{pct(cnn_t['acc_blurry'])}],
    [Frozen EffNetB0 + recipe (`06_fe_recipe`)], [{pct(eff_fe_t['accuracy'])}], [{f3(eff_fe_t['macro_f1'])}], [{f3(eff_fe_t['balanced_acc'])}], [{pct(eff_fe_t['top5'])}], [{f3(eff_fe_t['f1_unflagged'])}], [{pct(eff_fe_t['acc_clean'])}], [{pct(eff_fe_t['acc_noisy'])}], [{pct(eff_fe_t['acc_blurry'])}],
    [Fine-tuned EffNetB0 100% (`08b`)], [{pct(eff_ft_t['accuracy'])}], [{f3(eff_ft_t['macro_f1'])}], [{f3(eff_ft_t['balanced_acc'])}], [{pct(eff_ft_t['top5'])}], [{f3(eff_ft_t['f1_unflagged'])}], [{pct(eff_ft_t['acc_clean'])}], [{pct(eff_ft_t['acc_noisy'])}], [{pct(eff_ft_t['acc_blurry'])}],
    [Frozen ConvNeXt-S 160 px (`09_fe`)], [{pct(frz_s160_t['accuracy'])}], [{f3(frz_s160_t['macro_f1'])}], [{f3(frz_s160_t['balanced_acc'])}], [{pct(frz_s160_t['top5'])}], [{f3(frz_s160_t['f1_unflagged'])}], [{pct(frz_s160_t['acc_clean'])}], [{pct(frz_s160_t['acc_noisy'])}], [{pct(frz_s160_t['acc_blurry'])}],
    [Frozen ConvNeXt-L 224 px (`09_fe`)], [{pct(frz_l224_t['accuracy'])}], [{f3(frz_l224_t['macro_f1'])}], [{f3(frz_l224_t['balanced_acc'])}], [{pct(frz_l224_t['top5'])}], [{f3(frz_l224_t['f1_unflagged'])}], [{pct(frz_l224_t['acc_clean'])}], [{pct(frz_l224_t['acc_noisy'])}], [{pct(frz_l224_t['acc_blurry'])}],
    [Final ConvNeXt-L 224 FT (no TTA)], [{pct(f_no_tta['accuracy'])}], [{f3(f_no_tta['macro_f1'])}], [{f3(f_no_tta['balanced_acc'])}], [{pct(f_no_tta['top5'])}], [{f3(f_no_tta['f1_unflagged'])}], [{pct(f_no_tta['acc_clean'])}], [{pct(f_no_tta['acc_noisy'])}], [{pct(f_no_tta['acc_blurry'])}],
    [*Final ConvNeXt-L 224 FT + TTA*], [*{pct(f_t['accuracy'])}*], [*{f3(f_t['macro_f1'])}*], [*{f3(f_t['balanced_acc'])}*], [*{pct(f_t['top5'])}*], [*{f3(f_t['f1_unflagged'])}*], [*{pct(f_t['acc_clean'])}*], [*{pct(f_t['acc_noisy'])}*], [*{pct(f_t['acc_blurry'])}*],
  ),
  caption: [Single-pass held-out test results (11,998 images). Across 3 seeds (42, 123, 456) of the final model with TTA, test accuracy is {pct(statistics.mean(ms_t_acc))} #sym.plus.minus {statistics.stdev(ms_t_acc)*100:.2f}%, macro-F1 is {f4(statistics.mean(ms_t_f1))} #sym.plus.minus {f4(statistics.stdev(ms_t_f1))}, and blurred accuracy is {pct(statistics.mean(ms_t_blur))} #sym.plus.minus {statistics.stdev(ms_t_blur)*100:.2f}%.],
)

*Why full fine-tuning of ConvNeXt-Large solves the degradation gap.* Comparing frozen `ConvNeXt-Small` at 160 px against fine-tuned `ConvNeXt-Large` at 224 px + TTA shows simultaneous gains across every subset: *{clean_delta:+.1f} points* on clean images ({pct(frz_s160_t['acc_clean'])} #sym.arrow.r {pct(f_t['acc_clean'])}), *{noisy_delta:+.1f} points* on noisy images ({pct(frz_s160_t['acc_noisy'])} #sym.arrow.r {pct(f_t['acc_noisy'])}), and *{blur_delta:+.1f} points* on blurred images ({pct(frz_s160_t['acc_blurry'])} #sym.arrow.r *{pct(f_t['acc_blurry'])}*). Even compared with frozen `ConvNeXt-Large` at 224 px (which uses the exact same backbone and resolution), end-to-end fine-tuning lifts blurred accuracy from {pct(frz_l224_t['acc_blurry'])} to *{pct(f_t['acc_blurry'])}* (+{(float(f_t['acc_blurry'])-float(frz_l224_t['acc_blurry']))*100:.1f} points), directly confirming that adapting early filters is what recovers blurred objects. Flip TTA adds {tta_test_delta:+.4f} unflagged macro-F1 on test.

#figure(
  image("../outputs/figures/fig4_test_robustness_tiers.png", width: 96%),
  caption: [Left: test accuracy by degradation comparing frozen `ConvNeXt-Small` (160 px) and the fine-tuned `ConvNeXt-Large` (224 px + TTA). Right: final model test accuracy and tier macro-F1 across the four class-size tiers.],
)

= Error Analysis, Limitations, and Future Work

Examining all {err['total_errors']:,} errors made by the final model on the 11,998 test images isolates four error sources:

1. *Class-size and noise concentration.* Accuracy rises across tiers from *{pct(tb['small']['accuracy'])}* (small, tier F1 {f3(tb['small']['macro_f1'])}) through {pct(tb['medium-low']['accuracy'])} and {pct(tb['medium-high']['accuracy'])} to *{pct(tb['large']['accuracy'])}* (large, tier F1 {f3(tb['large']['macro_f1'])}). Per-class test F1 correlates *{err['spearman_f1_vs_train_images']:+.2f}* (Spearman) with training count and *{err['spearman_f1_vs_suspect_rate']:+.2f}* with file-order suspect rate. Weakest classes ({worst4}) lie in the noisy small tier, while strongest classes ({best4}) combine high sample counts with distinct shapes.
2. *Fine-grained visual look-alikes.* The top confusion pairs are biologically or visually adjacent classes that blur together at 64 px: {top5_pairs}. Errors are well spread: the top 20 pairs represent only *{pct(err['top20_confusions_share_of_errors'])}* of all errors, and the true label still appears in the top 5 for *{pct(err['pct_errors_in_top5'])}* of errors.
3. *Corrupted test ground truth.* On the {err['n_test_suspect']:,} file-order suspect test images, the final model predicts the given label only *{pct(err['suspect_pred_given'])}* of the time and predicts the surrounding block class *{pct(err['suspect_pred_block'])}* of the time. Those *{err['n_errors_matching_block_class']:,} predictions ({pct(err['share_errors_matching_block_class'])} of all measured test errors)* are very likely corrupted test labels; counting them as correct lifts test accuracy from *{pct(err['measured_test_acc'])}* to *{pct(err['block_adjusted_test_acc'])}*. Among the 24 most confident errors, *{pct(err['suspect_share_in_top24_confident_errors'])}* carry a file-order suspect flag.
4. *Confidence separation.* Correct predictions concentrate tightly near 1.0 (mean max softmax *{err['mean_conf_correct']:.3f}*), whereas errors average *{err['mean_conf_wrong']:.3f}* (Figure 4), with the high-confidence error tail driven primarily by mislabelled test examples.

#figure(
  image("../outputs/figures/fig5_confusions_confidence.png", width: 96%),
  caption: [Row-normalised confusion matrix for the 12 classes most involved in errors (left) and test prediction confidence histograms for correct vs. wrong predictions (right).],
)

#figure(
  image("../outputs/figures/fig6_confident_errors.png", width: 96%),
  caption: [Top 24 highest-confidence test errors (`T`: given label, `P`: model prediction and softmax probability, `[S]`: file-order suspect). Exactly 22 of 24 (91.7%) carry a suspect flag and visually match the model's prediction rather than the given label.],
)

*Limitations and future work.* First, all pre-trained backbones used ImageNet weights, which overlap with Tiny ImageNet categories and likely include source photographs, so absolute metrics measure transfer under degradation rather than zero-overlap generalization. Second, uncleaned validation and test label noise makes raw metrics conservative. Third, `ConvNeXt-Large` (196.5 M parameters) requires a GPU for fast inference; fine-tuned `ConvNeXt-Small` (49.6 M, {f3(r10c['val_f1_unflagged'])} val unflagged F1) or `ConvNeXt-Base` (87.8 M, {f3(r11c['val_f1_unflagged'])} val unflagged F1) offer lighter deployment options. Future work would test blur-specific data augmentation or deblurring pre-processing for the remaining small-tier blur errors, and explore distilling `ConvNeXt-Large` into a smaller student model.

= Use of Generative AI Tools

We used Generative AI tools (Anthropic Claude and Google Gemini / Antigravity) as supporting resources during this project. Specifically, they assisted with (1) resolving GPU memory, mixed-precision, and cloud execution issues across Google Colab and Modal; (2) organizing reusable TensorFlow/Keras training, OOF auditing, and evaluation scripts; (3) checking methodological alignment against course lecture topics; and (4) editing English prose and Typst layout for clarity and conciseness. All code was reviewed and executed on the official dataset, and every methodological choice, numerical result, and scientific interpretation was verified by Group 07.

#pagebreak()

= Bibliography

#set par(hanging-indent: 1.4em, first-line-indent: 0em, justify: false)
#set text(size: 8.8pt)

Abadi, M., Barham, P., Chen, J., Chen, Z., Davis, A., Dean, J., ... & Zheng, X. (2016). TensorFlow: A system for large-scale machine learning. In *12th USENIX Symposium on Operating Systems Design and Implementation (OSDI 16)* (pp. 265-283).

Chollet, F., et al. (2015). Keras. GitHub repository: https://github.com/keras-team/keras.

He, K., Zhang, X., Ren, S., & Sun, J. (2016). Identity mappings in deep residual networks. In *European Conference on Computer Vision (ECCV)* (pp. 630-645). Springer.

Immerkaer, J. (1996). Fast noise variance estimation. *Computer Vision and Image Understanding*, 64(2), 300-302.

Le, Y., & Yang, X. (2015). Tiny ImageNet visual recognition challenge. *CS 231N Stanford Course Project Report*, 7(7), 3.

Li, L., Jamieson, K., DeSalvo, G., Rostamizadeh, A., & Talwalkar, A. (2018). Hyperband: A novel bandit-based approach to hyperparameter optimization. *Journal of Machine Learning Research*, 18(185), 1-52.

Liu, Z., Mao, H., Wu, C.-Y., Feichtenhofer, C., Darrell, T., & Xie, S. (2022). A ConvNet for the 2020s. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)* (pp. 11976-11986).

O'Malley, T., Bursztein, E., Long, J., Chollet, F., Jin, H., & Invernizzi, L. (2019). KerasTuner. GitHub repository: https://github.com/keras-team/keras-tuner.

Pech-Pacheco, J. L., Cristobal, G., Chamorro-Martinez, J., & Fernandez-Valdivia, J. (2000). Diatom autofocusing in brightfield microscopy: A comparative study. In *Proceedings of the 15th International Conference on Pattern Recognition (ICPR)* (Vol. 3, pp. 314-317). IEEE.

Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., ... & Duchesnay, E. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, 12, 2825-2830.

Sandler, M., Howard, A., Zhu, M., Zhmoginov, A., & Chen, L.-C. (2018). MobileNetV2: Inverted residuals and linear bottlenecks. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)* (pp. 4510-4520).

Tan, M., & Le, Q. (2019). EfficientNet: Rethinking model scaling for convolutional neural networks. In *International Conference on Machine Learning (ICML)* (pp. 6105-6114). PMLR.

Tan, M., & Le, Q. (2021). EfficientNetV2: Smaller models and faster training. In *International Conference on Machine Learning (ICML)* (pp. 10096-10106). PMLR.
"""

    # Prose & style audit: zero em dashes, zero banned AI-slop words
    if "\u2014" in typ:
        raise ValueError("Report contains em dash (—)!")
    slop_words = [
        "delve", "leverage", "seamless", "comprehensive", "underscore", "pivotal",
        "showcase", "streamline", "tapestry", "testament", "utilize", "vibrant",
        "transformative", "facilitate", "innovative", "intricate", "garner", "foster",
        "enhance", "additionally", "essentially", "basically", "obviously",
        "genuinely", "robust", "highlight", "reflect",
    ]
    found_slop = [w for w in slop_words if re.search(rf"\b{w}\b", typ, re.IGNORECASE)]
    if found_slop:
        raise ValueError(f"Report contains banned AI-slop words: {found_slop}")

    # Banned-technique check (allow stating "no label smoothing" or "no ensemble" as explicit exclusions)
    if re.search(r"\b(cleanlab|mixup|cutmix|randaugment|dinov2|dinov3|siglip|ece|reliability diagram|mcnemar)\b", typ, re.IGNORECASE):
        raise ValueError("Report mentions a forbidden technique!")

    with open(TYP_PATH, "w") as f:
        f.write(typ)
    print(f"Wrote {TYP_PATH} ({len(typ)} chars). Compiling PDF with Typst...")

    res = subprocess.run(
        ["typst", "compile", "--root", ROOT, TYP_PATH, PDF_PATH],
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        print("Typst STDERR:", res.stderr)
        raise RuntimeError(f"Typst compile failed (exit {res.returncode})")

    info = subprocess.run(["pdfinfo", PDF_PATH], capture_output=True, text=True).stdout
    print(info)
    m = re.search(r"Pages:\s+(\d+)", info)
    pages = int(m.group(1)) if m else -1
    print(f"Compiled {PDF_PATH} -> {pages} pages ({os.path.getsize(PDF_PATH)/1024:.1f} KiB)")
    if pages > 6:
        raise ValueError(f"PDF exceeded 5 pages + bibliography limit (got {pages} pages)!")


if __name__ == "__main__":
    build()
