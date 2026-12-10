// NOVA IMS Deep Learning 2026/27 - Group 07 Scientific Report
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
  fill: (_, row) => if row == 0 { rgb("#FAF7F2") } else { none },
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
  *Abstract.* We classify 60,000 Tiny ImageNet 64#sym.times 64 RGB images across 200 imbalanced, degraded, and partially mislabelled classes using pure TensorFlow/Keras. Starting from scratch convolutional neural networks (CNNs) tuned with KerasTuner (test macro-F1 0.175), we audit image and label quality across 66 controlled ablation runs and scale through 11 pre-trained backbones and two-stage fine-tuning on four architectures. Unfreezing 100% of `ConvNeXt-Large` at 224 px with file-order training relabelling and horizontal-flip test-time augmentation (TTA) yields a single model reaching *76.9% test accuracy* (*83.7%* unflagged, *83.6%* block-adjusted), *0.740 macro-F1* (*0.818* unflagged), and *86.2% top-5 accuracy*, lifting blurred test accuracy by *+27.5 points* over frozen ConvNeXt-Small at 160 px.
]

= Dataset Description and Data-Quality Audit

The project dataset contains 60,000 RGB images at 64#sym.times 64 pixels distributed across 200 Tiny ImageNet object classes, accompanied by `labels.csv` (`filename`, `class_id`, `description`, `label`). Every filename matches a readable 64#sym.times 64 image with zero missing metadata values and a strict 1-to-1 `class_id` to `description` mapping. Our systematic Detect-Investigate-Decide audit uncovered four structural data-quality properties:

- *Class imbalance in four discrete tiers.* Class sizes range from 108 to 549 images (mean 300, ratio 5.08) across four tiers: small (108-149), medium-low (180-249), medium-high (270-360), and large (450-549). Because large classes dominate overall accuracy, *macro-F1* is our primary evaluation metric.
- *Exact duplicates vs. perceptual hash false positives.* MD5 hashing detected 12 exact duplicate images (6 conflicting-label pairs). Difference hashing (dHash) grouped non-identical photos with a mean pixel difference of 74.9/255, so dHash groups were not treated as duplicates.
- *Image corruptions.* Using Immerkaer's fast noise estimator on chromatic channels (`chroma_noise` > 16.0) and Laplacian variance (`laplacian_var` < 65.0), we identified 9,000 heavily colour-noisy images (15.0%) and 9,040 strongly blurred images (15.1%), leaving 41,948 clean images (69.9%). Another 806 images are stored in grayscale mode (`L`), 282 RGB images are visually grayscale, and 81 show borders. Exposure and contrast extremes belong to natural photos (night scenes, bright studio objects) and were retained.
- *Label noise linked to class size.* Sorted by file index (`image_000001` to `image_060000`), classes occur in contiguous runs. Flagging any image whose label differs from both matching immediate neighbours catches *4,846 suspect labels (8.1%)* without using any model. Label noise is 4.4#sym.times higher in the small tier (*20.5%*) than in the large tier (*4.6%*), while noise rates across clean, noisy, and blurred subsets are uniform (8.0%-8.3%). To verify this signal independently on the training split only, we trained 5-fold `StratifiedKFold` out-of-fold (OOF) Logistic Regression on L2-normalized frozen `ConvNeXt-Large` embeddings. On the 3,072 file-order suspect training rows, OOF agrees with the given label only *0.03%* (1/3,072) and agrees with the surrounding block class *79.4%*, while flagging 723 non-isolated OOF-only candidates (1.9% of train).

#figure(
  image("../outputs/figures/fig1_eda_imbalance_noise.png", width: 96%),
  caption: [Class frequency distribution across four discrete tiers (left) and file-order label-noise rate per tier (right). Small classes have both fewer samples and 4.4#sym.times higher label corruption.],
)

= Preprocessing, Experimental Setup, and Data-Quality Ablations

*Cleaning and splitting.* We removed all 12 conflicting MD5 duplicates prior to splitting to eliminate cross-split leakage, converted grayscale `L` images to 3-channel RGB, and kept all noisy, blurred, and framed images. The remaining 59,988 images were split 64% / 16% / 20% (38,392 train / 9,598 validation / 11,998 test) with `train_test_split` stratified jointly by `label_idx` and `degradation` (`clean`, `noisy`, `blurry`). Validation and test labels were never modified.

*Reproducible setup.* All models were implemented in Python 3.11 with TensorFlow 2.22, Keras 3.16, KerasTuner, scikit-learn, pandas, NumPy, Matplotlib, seaborn, and Pillow, fixed at seed 42 (plus seeds 123 and 456 for stability verification). Compute ran on Modal NVIDIA L4 (scratch CNNs and tuning), L40S (feature extraction, ablations, EfficientNetB0 fine-tuning, test evaluation), and H100 GPUs (ConvNeXt fine-tuning and multi-seed checks) using `mixed_bfloat16` with `float32` softmax outputs. All end-to-end training runs applied in-graph Keras augmentation (`RandomFlip("horizontal")`, `RandomRotation(0.05)`, `RandomZoom(0.1)`, `RandomTranslation(0.1, 0.1)`, `RandomContrast(0.1)`), Adam optimization, standard categorical cross-entropy, `EarlyStopping(restore_best_weights=True)`, `ReduceLROnPlateau(factor=0.5, patience=2)`, and `ModelCheckpoint`. Model selection relied exclusively on *validation macro-F1 on unflagged images* (`val_f1_unfl`), leaving the test set completely untouched until final evaluation.

*Callback monitoring under noisy validation labels.* Because 8.1% of validation labels remain uncleaned by design, sharpening probabilities during Stage 2 fine-tuning increases cross-entropy loss (`-log p`) on mislabelled validation examples faster than loss decreases on clean examples. On EfficientNetB0, monitoring `val_loss` in Stage 2 stopped `08b` prematurely at epoch 1 (0.6152 vs. 0.6338), whereas running Stage 1 past its `val_loss` minimum caused the frozen head to memorize training noise and dropped Stage 2 to 0.5959. Stopping Stage 1 on `val_loss` (patience 2) and monitoring `val_accuracy` (`mode="max"`) in Stage 2 avoids both failure modes.

*Data-quality ablations (66 runs).* Before fine-tuning, we ran an 11-configuration, 3-seed (seeds 0, 1, 2) factorial ablation on both `EfficientNetB0` at 160 px and `ConvNeXt-Base` at 224 px (Table 1). Four decisions emerged consistently across both backbones: (1) *relabel file-order training suspects* with their surrounding block class (`relabel_file_order`) gives the highest unflagged validation macro-F1 (0.7431 #sym.plus.minus 0.0033) without discarding scarce small-class images; (2) *extending cleaning to model-based OOF suspects* lowers macro-F1 (0.7399 relabel, 0.7389 drop) because OOF filtering removes true hard blurred examples alongside border errors; (3) *balanced class weights hurt sharply* (-0.0159 on ConvNeXt-Base, -0.0157 on EfficientNetB0) because upweighting small classes multiplies noisy gradients; and (4) *training on clean images only* collapses blurred validation accuracy from 38.1% to 30.1% on ConvNeXt-Base (-8.0 points) and from 30.4% to 19.4% on EfficientNetB0 (-11.0 points). We therefore locked the training recipe to `relabel_file_order`, no class weights, and all degraded images retained.

#figure(
  table(
    columns: (auto, auto, auto, auto, auto, auto, auto),
    align: (left, center, right, right, right, right, right),
    [*Training-set variant*], [*Class wt.*], [*Val F1 (unfl.)*], [*Val Acc*], [*Clean*], [*Noisy*], [*Blurry*],
    [`relabel_file_order` *(selected)*], [No], [*0.7431 #sym.plus.minus 0.0033*], [69.5%], [77.1%], [66.7%], [37.5%],
    [`drop_file_order`], [No], [0.7425 #sym.plus.minus 0.0009], [69.7%], [77.0%], [66.6%], [38.6%],
    [`given` (unmodified)], [No], [0.7407 #sym.plus.minus 0.0009], [69.7%], [77.2%], [66.5%], [38.1%],
    [`relabel_plus_relabel_oof`], [No], [0.7399 #sym.plus.minus 0.0013], [69.2%], [76.8%], [66.4%], [37.2%],
    [`relabel_plus_drop_oof`], [No], [0.7389 #sym.plus.minus 0.0012], [69.2%], [76.8%], [66.1%], [37.3%],
    [`relabel_file_order`], [Yes], [0.7272 #sym.plus.minus 0.0049], [69.4%], [77.0%], [65.9%], [37.8%],
    [`clean_only` (drop noisy/blur)], [No], [0.7261 #sym.plus.minus 0.0018], [67.9%], [76.9%], [63.9%], [30.1%],
  ),
  caption: [3-seed data-quality ablation on frozen `ConvNeXt-Base` at 224 px (standard cross-entropy). The same ranking holds on `EfficientNetB0` at 160 px (class weights -0.0157; `clean_only` blurred accuracy -11.0 points).],
)

= Modelling Progression and Architectural Choices

We conducted 34 validation experiments organized in four stages, motivating every transition from the previous bottleneck.

== Convolutional Neural Networks from Scratch

1. *Baseline CNN (`01_baseline`):* Two Conv-MaxPool blocks (32, 64) + `Flatten` + Dense(128) + Dropout(0.3). Reaches 13.1% val accuracy (0.074 unflagged F1) and overfits by epoch 6 because 98% of its 2.14 M parameters sit in the post-`Flatten` dense layer.
2. *Adding simple augmentation (`02_baseline_aug`):* Eliminates early overfitting and lifts macro-F1 by +28.6% (0.069 to 0.088, 15.7% acc), exposing severe underfitting.
3. *Deeper Conv-BN-GAP architecture (`03_deeper_cnn`):* Four `Conv2D-BatchNorm-ReLU-MaxPool` blocks (32-64-128-256) with `GlobalAveragePooling2D` cut parameters by 76% (to 0.51 M) while lifting validation accuracy to 17.6% (0.115 unflagged F1), still underfitting at epoch 40.
4. *KerasTuner Hyperband vs. Random Search (`04a`, `04b`):* Searching width, convs per block, dense size, dropout, L1/L2, and log-uniform learning rate across 23 Hyperband trials (40% data, max 9 epochs) and 10 Random Search trials (100% data, max 12 epochs), then retraining each winner for 40 epochs on full train, lifts unflagged macro-F1 to 0.173 (`04a`) and *0.201* (`04b_cnn_random`, 64-128-256-512, 1 conv/block, 512 dense, dropout 0.1, 24.3% val acc, 46.1% top-5). Even tuned scratch CNNs saturate near 24% accuracy given only about 192 images per class and 30% degraded inputs.

== Frozen Feature Extraction, Backbone Comparison, and Resolution Scaling

Moving to frozen ImageNet backbones (`keras.applications`) with a single dropout-softmax linear head triples macro-F1 immediately. At 160 px on given labels, `EfficientNetB0` (0.562) outperforms `MobileNetV2` (0.449) and `ResNet50V2` (0.433). Widening the comparison to 11 backbones with the Section 2 recipe reveals two clear patterns:

- *ConvNeXt dominates all other Keras CNN families.* At 160 px, `ConvNeXt-Tiny` (0.652), `ConvNeXt-Small` (0.668), `ConvNeXt-Base` (0.725), and `ConvNeXt-Large` (0.756) outscore `EfficientNetV2-B3` (0.600), `EfficientNetV2-S` (0.570), `EfficientNetB3` (0.567), and `ResNet101V2` (0.472).
- *224 px resolution yields larger gains on ConvNeXt than on EfficientNetB0.* While `EfficientNetB0` gains only +0.0058 from 160 to 224 px (vs. +0.096 from 96 to 160 px), `ConvNeXt-Small`, `Base`, and `Large` gain *+0.0202*, *+0.0150*, and *+0.0114* unflagged macro-F1 at 224 px (`09_fe_convnext_large_224` reaches *0.768*). ConvNeXt's 4#sym.times 4 stride-4 stem and 7#sym.times 7 depthwise kernels benefit directly from operating at their native 224 px grid.

== Two-Stage Fine-Tuning Across Four Architectures

Frozen ConvNeXt representations remain weak on blurred images (37.6% blurred validation accuracy for frozen `ConvNeXt-Base` at 224 px, and 34.3% blurred test accuracy for frozen `ConvNeXt-Small` at 160 px). We hypothesized that two-stage fine-tuning (Stage 1 frozen head at `lr=1e-3`, followed by Stage 2 low-LR unfreezing with `clipnorm=1.0` and frozen BatchNorm) would adapt low-level filters to blur and colour noise while preserving high-level semantic separation. To test partial vs. full unfreezing fairly, we ran *both* top-30% and 100% unfreezing on four backbones (Table 2).

#figure(
  table(
    columns: (auto, auto, auto, auto, auto, auto),
    align: (left, right, right, right, right, right),
    [*Architecture*], [*Params*], [*Stage 1 Head*], [*Stage 2 Top-30%*], [*Stage 2 Full 100%*], [*Gain (100% vs Top-30%)*],
    [`EfficientNetB0` (160 px)], [4.3 M], [0.5483], [0.5906], [*0.6338*], [+0.0432],
    [`ConvNeXt-Small` (224 px)], [49.6 M], [0.6772], [0.7131], [*0.7660*], [+0.0529],
    [`ConvNeXt-Base` (224 px)], [87.8 M], [0.7440], [0.7605], [*0.7942*], [+0.0337],
    [*`ConvNeXt-Large` (224 px)*], [196.5 M], [0.7606], [0.7725], [*0.8145*], [+0.0420],
  ),
  caption: [Validation unflagged macro-F1 across two-stage transfer learning. Full 100% unfreezing beats top-30% unfreezing by +0.034 to +0.053 on every architecture because low-level filters must adapt to 64 px upsampled blur and colour noise.],
)

#figure(
  image("../outputs/figures/fig3_final_training_curves.png", width: 95%),
  caption: [Stage 2 fine-tuning curves of the selected model (`12c_tl_convnext_large_224_ft_all`, `lr=2e-5`). Validation accuracy peaks at epoch 3 (76.6%), while validation cross-entropy rises slightly thereafter due to the 8.1% uncleaned validation labels.],
)

= Final Model Selection, TTA, and Multi-Seed Stability

Based strictly on validation performance across all 34 experiments (Figure 2 shows convergence; the complete 34-run chart appears in the notebook), we selected **`12c_tl_convnext_large_224_ft_all`** (two-stage fully fine-tuned `ConvNeXt-Large` at 224 px trained with `relabel_file_order`, no class weights, and standard cross-entropy) as our *single final model* (no ensemble). It leads every validation metric: 76.6% accuracy (83.5% unflagged), 0.7338 macro-F1 (0.8145 unflagged), and 85.7% top-5 accuracy.

Two validation checks finalized the model before touching the test split:
- *Horizontal-flip TTA:* Averaging probabilities of each image and its horizontal mirror improved every validation metric (`val_acc` 76.6% #sym.arrow.r 76.7%, `val_f1_unfl` 0.8145 #sym.arrow.r *0.8157*, `val_top5` 85.7% #sym.arrow.r 85.9%), so flip TTA was enabled for test inference.
- *3-seed stability check:* Retraining the full Stage 1 + Stage 2 pipeline with seeds 42, 123, and 456 produced validation unflagged macro-F1 of *0.8158 #sym.plus.minus 0.0044* (std = 0.0044), confirming that the gain is stable and reproducible rather than a lucky seed.

= Held-Out Test Evaluation and Cross-Approach Comparison

We evaluated the held-out test set (11,998 images) once across seven milestone models (Table 3). Every approach preserves its exact validation rank on the test set, and the final model’s test metrics are within 0.01 of their validation values, showing no sign of overfitting to the validation set.

#figure(
  table(
    columns: (auto, auto, auto, auto, auto, auto, auto, auto, auto),
    align: (left, right, right, right, right, right, right, right, right),
    [*Milestone Model (Test Set)*], [*Acc*], [*Macro F1*], [*Bal. Acc*], [*Top-5*], [*F1 (unfl.)*], [*Clean*], [*Noisy*], [*Blurry*],
    [Baseline CNN (`01_baseline`)], [12.8%], [0.070], [0.087], [30.9%], [0.075], [13.8%], [12.5%], [8.6%],
    [Best scratch CNN (`04b_cnn_random`)], [24.0%], [0.175], [0.184], [46.4%], [0.191], [25.8%], [19.2%], [20.6%],
    [Frozen EffNetB0 + recipe (`06_fe_recipe`)], [55.2%], [0.510], [0.495], [74.2%], [0.564], [63.6%], [41.4%], [29.8%],
    [Fine-tuned EffNetB0 100% (`08b`)], [61.2%], [0.568], [0.554], [78.7%], [0.627], [66.5%], [53.2%], [44.4%],
    [Frozen ConvNeXt-S 160 px (`09_fe`)], [64.0%], [0.613], [0.596], [78.1%], [0.678], [72.2%], [57.2%], [32.3%],
    [Frozen ConvNeXt-L 224 px (`09_fe`)], [71.5%], [0.691], [0.671], [82.0%], [0.766], [78.9%], [69.0%], [39.8%],
    [Final ConvNeXt-L 224 FT (no TTA)], [76.9%], [0.739], [0.726], [86.1%], [0.817], [81.0%], [75.7%], [59.0%],
    [*Final ConvNeXt-L 224 FT + TTA*], [*76.9%*], [*0.740*], [*0.727*], [*86.2%*], [*0.818*], [*80.9%*], [*75.6%*], [*59.8%*],
  ),
  caption: [Single-pass held-out test results (11,998 images). Across 3 seeds (42, 123, 456) of the final model with TTA, test accuracy is 77.0% #sym.plus.minus 0.20%, macro-F1 is 0.7401 #sym.plus.minus 0.0017, and blurred accuracy is 59.3% #sym.plus.minus 0.68%.],
)

*Why full fine-tuning of ConvNeXt-Large solves the degradation gap.* Comparing frozen `ConvNeXt-Small` at 160 px against fine-tuned `ConvNeXt-Large` at 224 px + TTA shows simultaneous gains across every subset: *+8.7 points* on clean images (72.2% #sym.arrow.r 80.9%), *+18.4 points* on noisy images (57.2% #sym.arrow.r 75.6%), and *+27.5 points* on blurred images (32.3% #sym.arrow.r *59.8%*). Even compared with frozen `ConvNeXt-Large` at 224 px (which uses the exact same backbone and resolution), end-to-end fine-tuning lifts blurred accuracy from 39.8% to *59.8%* (+20.0 points), directly confirming that adapting early filters is what recovers blurred objects. Flip TTA adds +0.0011 unflagged macro-F1 on test.

#figure(
  image("../outputs/figures/fig4_test_robustness_tiers.png", width: 96%),
  caption: [Left: test accuracy by degradation comparing frozen `ConvNeXt-Small` (160 px) and the fine-tuned `ConvNeXt-Large` (224 px + TTA). Right: final model test accuracy and tier macro-F1 across the four class-size tiers.],
)

= Error Analysis, Limitations, and Future Work

Examining all 2,766 errors made by the final model on the 11,998 test images isolates four error sources:

1. *Class-size and noise concentration.* Accuracy rises across tiers from *59.8%* (small, tier F1 0.729) through 69.7% and 78.5% to *82.7%* (large, tier F1 0.867). Per-class test F1 correlates *+0.59* (Spearman) with training count and *-0.52* with file-order suspect rate. Weakest classes (lakeside (0.46), mushroom (0.47), chimpanzee (0.47), cash machine (0.49)) lie in the noisy small tier, while strongest classes (hourglass (0.92), sulphur butterfly (0.92), espresso (0.90), jellyfish (0.89)) combine high sample counts with distinct shapes.
2. *Fine-grained visual look-alikes.* The top confusion pairs are biologically or visually adjacent classes that blur together at 64 px: tabby #sym.arrow.r Egyptian cat (31), Egyptian cat #sym.arrow.r tabby (18), tailed frog #sym.arrow.r bullfrog (14), pop bottle #sym.arrow.r beer bottle (11), water jug #sym.arrow.r teapot (9). Errors are well spread: the top 20 pairs represent only *6.2%* of all errors, and the true label still appears in the top 5 for *40.2%* of errors.
3. *Corrupted test ground truth.* On the 975 file-order suspect test images, the final model predicts the given label only *0.2%* of the time and predicts the surrounding block class *82.0%* of the time. Those *800 predictions (28.9% of all measured test errors)* are very likely corrupted test labels; counting them as correct lifts test accuracy from *76.9%* to *83.6%*. Among the 24 most confident errors, *91.7%* carry a file-order suspect flag.
4. *Confidence separation.* Correct predictions concentrate tightly near 1.0 (mean max softmax *0.928*), whereas errors average *0.676* (Figure 4), with the high-confidence error tail driven primarily by mislabelled test examples.

#figure(
  image("../outputs/figures/fig5_confusions_confidence.png", width: 96%),
  caption: [Row-normalised confusion matrix for the 12 classes most involved in errors (left) and test prediction confidence histograms for correct vs. wrong predictions (right).],
)

#figure(
  image("../outputs/figures/fig6_confident_errors.png", width: 96%),
  caption: [Top 24 highest-confidence test errors (`T`: given label, `P`: model prediction and softmax probability, `[S]`: file-order suspect). Exactly 22 of 24 (91.7%) carry a suspect flag and visually match the model's prediction rather than the given label.],
)

*Limitations and future work.* First, all pre-trained backbones used ImageNet weights, which overlap with Tiny ImageNet categories and likely include source photographs, so absolute metrics measure transfer under degradation rather than zero-overlap generalization. Second, uncleaned validation and test label noise makes raw metrics conservative. Third, `ConvNeXt-Large` (196.5 M parameters) requires a GPU for fast inference; fine-tuned `ConvNeXt-Small` (49.6 M, 0.766 val unflagged F1) or `ConvNeXt-Base` (87.8 M, 0.794 val unflagged F1) offer lighter deployment options. Future work would test blur-specific data augmentation or deblurring pre-processing for the remaining small-tier blur errors, and explore distilling `ConvNeXt-Large` into a smaller student model.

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
