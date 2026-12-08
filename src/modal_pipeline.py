"""End-to-end GPU training and evaluation pipeline for NOVA IMS Deep Learning Group 07.

Runs on Modal GPUs in pure TensorFlow/Keras, following Group 07's course-aligned
scope (no Vision Transformers, no ensembles, no MixUp/CutMix, no cosine warm-up,
no label smoothing, no external noise-cleaning libraries, no ECE).

Usage (from repository root):
  modal run src/modal_pipeline.py --stage <prepare|scratch|features|effb0|convnext_bench|convnext|select_tta|seeds|eval>
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import modal

APP_NAME = "nova-dl-2026-12-pipeline"
app = modal.App(APP_NAME)

vol_data = modal.Volume.from_name("nova-dl", create_if_missing=False)
vol_runs = modal.Volume.from_name("nova-dl-2026-12-runs", create_if_missing=True)

# Exact same pip layer as check_tf_gpu.py so Modal reuses the cached image layer.
tf_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "tensorflow[and-cuda]",
        "keras-tuner>=1.4.7",
        "scikit-learn>=1.5",
        "pandas>=2.2",
        "matplotlib>=3.9",
        "seaborn>=0.13",
        "pillow>=10.4",
        "tqdm>=4.66",
        "nbformat>=5.10",
        "nbclient>=0.10",
        "ipykernel>=6.29",
    )
    .pip_install("tensorboard")
    .add_local_file(
        str(Path(__file__).resolve().parent / "dl_utils.py"),
        remote_path="/root/dl_utils.py",
    )
)

# Live Modal GPU hourly rates (USD/hr, verified 2026-12-07 23:15 UTC via `modal billing rates`)
GPU_RATES_USD_PER_HR = {
    "CPU": 0.0473 * 4,  # 4 cores approx
    "T4": 0.54,
    "L4": 0.74,
    "A10G": 0.99,
    "L40S": 1.99,
    "A100-40GB": 2.19,
    "A100-80GB": 2.69,
    "H100": 4.29,
}

OUT_ROOT = "/runs/outputs"
MODELS_DIR = f"{OUT_ROOT}/models"
FEATURES_DIR = f"{OUT_ROOT}/features"
TUNING_DIR = f"{OUT_ROOT}/tuning"
FIGURES_DIR = f"{OUT_ROOT}/figures"
EXPERIMENTS_CSV = f"{OUT_ROOT}/experiments.csv"
SPEND_JSONL = f"{OUT_ROOT}/spend_log.jsonl"


def _log_spend(stage: str, gpu: str, wall_s: float, notes: str = "") -> dict:
    rate = GPU_RATES_USD_PER_HR.get(gpu, 0.74)
    est_usd = (wall_s / 3600.0) * rate
    entry = {
        "ts_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "stage": stage,
        "gpu": gpu,
        "wall_s": round(wall_s, 1),
        "wall_min": round(wall_s / 60.0, 2),
        "rate_usd_hr": rate,
        "est_usd": round(est_usd, 4),
        "notes": notes,
    }
    os.makedirs(OUT_ROOT, exist_ok=True)
    with open(SPEND_JSONL, "a") as f:
        f.write(json.dumps(entry) + "\n")
    return entry


def _setup_tf(precision: str = "float32"):
    import tensorflow as tf
    from tensorflow import keras

    gpus = tf.config.list_physical_devices("GPU")
    for g in gpus:
        tf.config.experimental.set_memory_growth(g, True)
    keras.mixed_precision.set_global_policy(precision)
    print(f"TF {tf.__version__} | Keras {keras.__version__} | GPUs: {len(gpus)} | Policy: {precision}")
    return tf, keras


def _make_augmentation(keras):
    import inspect
    from tensorflow.keras import layers

    rc_kwargs = {}
    if "value_range" in inspect.signature(layers.RandomContrast.__init__).parameters:
        rc_kwargs["value_range"] = (0, 255)
    return keras.Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.05),
            layers.RandomZoom(0.1),
            layers.RandomTranslation(0.1, 0.1),
            layers.RandomContrast(0.1, **rc_kwargs),
        ],
        name="data_augmentation",
    )


def _get_callbacks(keras, name: str, patience: int = 4, use_plateau: bool = True, monitor: str = "val_loss"):
    from tensorflow.keras.callbacks import (
        CSVLogger,
        EarlyStopping,
        ModelCheckpoint,
        ReduceLROnPlateau,
    )

    mode = "max" if "acc" in monitor else "min"
    cbs = [
        EarlyStopping(
            monitor=monitor,
            patience=patience,
            restore_best_weights=True,
            mode=mode,
        ),
        CSVLogger(os.path.join(MODELS_DIR, f"{name}_log.csv")),
        ModelCheckpoint(
            os.path.join(MODELS_DIR, f"{name}.keras"),
            monitor=monitor,
            save_best_only=True,
            mode=mode,
        ),
    ]
    if use_plateau:
        cbs.insert(
            1,
            ReduceLROnPlateau(
                monitor=monitor,
                factor=0.5,
                patience=2,
                min_lr=1e-6,
                mode=mode,
            ),
        )
    return cbs


def _compile_model(keras, model, lr: float = 1e-3, clipnorm: float | None = None):
    opt_kwargs = {"learning_rate": lr}
    if clipnorm is not None:
        opt_kwargs["clipnorm"] = clipnorm
    model.compile(
        optimizer=keras.optimizers.Adam(**opt_kwargs),
        loss=keras.losses.CategoricalCrossentropy(),
        metrics=["accuracy", keras.metrics.TopKCategoricalAccuracy(k=5, name="top5")],
    )
    return model


def _load_results_dict() -> dict:
    import glob
    import pandas as pd

    merged = {}
    if os.path.exists(EXPERIMENTS_CSV):
        for r in pd.read_csv(EXPERIMENTS_CSV).to_dict("records"):
            merged[r["experiment"]] = r
    for p in sorted(glob.glob(os.path.join(OUT_ROOT, "results_*.json"))):
        try:
            d = json.load(open(p))
            merged.update(d)
        except Exception:
            pass
    return merged


def _save_stage_results(stage_tag: str, stage_results: dict) -> None:
    import pandas as pd

    stage_path = os.path.join(OUT_ROOT, f"results_{stage_tag}.json")
    with open(stage_path, "w") as f:
        json.dump(stage_results, f, indent=2)
    merged = _load_results_dict()
    merged.update(stage_results)
    pd.DataFrame(merged.values()).to_csv(EXPERIMENTS_CSV, index=False)


def _save_results_dict(results: dict) -> None:
    import pandas as pd

    pd.DataFrame(results.values()).to_csv(EXPERIMENTS_CSV, index=False)


def _load_cached_dataset():
    import numpy as np
    import pandas as pd

    cache = np.load(os.path.join(OUT_ROOT, "images_cache.npz"))
    splits = pd.read_csv(os.path.join(OUT_ROOT, "splits.csv"))
    class_mapping = pd.read_csv(os.path.join(OUT_ROOT, "class_mapping.csv"))
    train_df = splits[splits["split"] == "train"].reset_index(drop=True)
    val_df = splits[splits["split"] == "val"].reset_index(drop=True)
    test_df = splits[splits["split"] == "test"].reset_index(drop=True)
    return (
        cache["X_train"],
        cache["y_train"],
        cache["X_val"],
        cache["y_val"],
        cache["X_test"],
        cache["y_test"],
        train_df,
        val_df,
        test_df,
        class_mapping,
    )


def _scale_to_unit_range(keras):
    return keras.layers.Rescaling(1.0 / 127.5, offset=-1.0)


def _get_backbone_registry(keras):
    return {
        "mobilenetv2": (keras.applications.MobileNetV2, lambda: _scale_to_unit_range(keras)),
        "efficientnetb0": (keras.applications.EfficientNetB0, None),
        "resnet50v2": (keras.applications.ResNet50V2, lambda: _scale_to_unit_range(keras)),
        "efficientnetb3": (keras.applications.EfficientNetB3, None),
        "efficientnetv2b3": (keras.applications.EfficientNetV2B3, None),
        "efficientnetv2s": (keras.applications.EfficientNetV2S, None),
        "resnet101v2": (keras.applications.ResNet101V2, lambda: _scale_to_unit_range(keras)),
        "convnext_tiny": (keras.applications.ConvNeXtTiny, None),
        "convnext_small": (keras.applications.ConvNeXtSmall, None),
        "convnext_base": (keras.applications.ConvNeXtBase, None),
        "convnext_large": (keras.applications.ConvNeXtLarge, None),
    }


def _backbone_features_layer(keras, x, name: str, size: int):
    reg = _get_backbone_registry(keras)
    application, prep_fn = reg[name]
    base = application(include_top=False, weights="imagenet", input_shape=(size, size, 3))
    base.trainable = False
    x = keras.layers.Resizing(size, size, interpolation="bilinear")(x)
    if prep_fn is not None:
        x = prep_fn()(x)
    x = base(x, training=False)
    return keras.layers.GlobalAveragePooling2D()(x)


def _build_head(keras, n_features: int, lr: float = 1e-3, dropout: float = 0.3, num_classes: int = 200):
    inputs = keras.Input(shape=(n_features,))
    x = keras.layers.Dropout(dropout)(inputs)
    outputs = keras.layers.Dense(num_classes, activation="softmax", dtype="float32")(x)
    return _compile_model(keras, keras.Model(inputs, outputs, name="linear_head"), lr=lr)


def _build_transfer_model(keras, name: str, size: int, dropout: float = 0.3, img_size: int = 64, num_classes: int = 200):
    inputs = keras.Input(shape=(img_size, img_size, 3))
    x = _make_augmentation(keras)(inputs)
    x = _backbone_features_layer(keras, x, name, size)
    x = keras.layers.Dropout(dropout)(x)
    outputs = keras.layers.Dense(num_classes, activation="softmax", dtype="float32")(x)
    return keras.Model(inputs, outputs, name=f"transfer_{name}_{size}")


def _unfreeze_top(keras, model, fraction: float):
    import numpy as np

    base = next(
        l for l in model.layers if isinstance(l, keras.Model) and l.name != "data_augmentation"
    )
    base.trainable = True
    first_trainable = int(len(base.layers) * (1.0 - fraction))
    for i, layer in enumerate(base.layers):
        is_bn = isinstance(layer, keras.layers.BatchNormalization)
        layer.trainable = (i >= first_trainable) and (not is_bn)
    n_trainable = sum(int(np.prod(w.shape)) for w in model.trainable_weights)
    print(f"Unfrozen top {fraction:.0%} of {len(base.layers)} base layers | trainable params: {n_trainable:,}")
    return model


def _load_training_recipe(train_df, y_train, class_mapping):
    """Build final training subset & labels from saved Section 22 recipe JSON."""
    import numpy as np
    import pandas as pd

    recipe_path = os.path.join(OUT_ROOT, "selected_recipe.json")
    recipe = json.load(open(recipe_path))
    id_to_idx = dict(zip(class_mapping["class_id"], class_mapping["label_idx"]))

    suspect_fo = train_df["suspect_label"].values.astype(bool)
    block_label = train_df["neighbour_class"].map(id_to_idx).fillna(-1).values.astype("int32")
    y_relabel_fo = np.where(suspect_fo, block_label, y_train).astype("int32")

    oof_csv = os.path.join(OUT_ROOT, "oof_label_audit.csv")
    oof_df = pd.read_csv(oof_csv) if os.path.exists(oof_csv) else None
    if oof_df is not None:
        oof_only = oof_df["oof_only_suspect"].values.astype(bool)
        oof_pred = oof_df["oof_pred"].values.astype("int32")
    else:
        oof_only = np.zeros(len(y_train), dtype=bool)
        oof_pred = y_train.copy()

    ts = recipe["train_set"]
    if ts == "given":
        rows, y_use = np.ones(len(y_train), bool), y_train
    elif ts == "drop_file_order":
        rows, y_use = ~suspect_fo, y_train
    elif ts == "relabel_file_order":
        rows, y_use = np.ones(len(y_train), bool), y_relabel_fo
    elif ts == "relabel_plus_drop_oof":
        rows, y_use = ~oof_only, y_relabel_fo
    elif ts == "relabel_plus_relabel_oof":
        y_both = np.where(oof_only, oof_pred, y_relabel_fo).astype("int32")
        rows, y_use = np.ones(len(y_train), bool), y_both
    else:
        raise ValueError(f"Unknown train_set: {ts}")
    return recipe, rows, y_use[rows]


# =====================================================================
# STAGE 1: Data Preparation, EDA Stats, Exact Stratified Splits (CPU)
# =====================================================================
@app.function(
    image=tf_image,
    cpu=4,
    memory=8192,
    timeout=600,
    volumes={"/data": vol_data, "/runs": vol_runs},
)
def stage_prepare(force: bool = False):
    import sys, zipfile
    import numpy as np
    import pandas as pd

    sys.path.insert(0, "/root")
    import dl_utils

    t0 = time.time()
    os.makedirs(OUT_ROOT, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(FEATURES_DIR, exist_ok=True)
    os.makedirs(TUNING_DIR, exist_ok=True)
    os.makedirs(FIGURES_DIR, exist_ok=True)

    cache_path = os.path.join(OUT_ROOT, "images_cache.npz")
    if (not force) and os.path.exists(cache_path) and os.path.exists(os.path.join(OUT_ROOT, "splits.csv")):
        print("Stage 1 already cached on volume; skipping.")
        return {"status": "cached"}

    local_dir = "/tmp/tiny_data"
    os.makedirs(local_dir, exist_ok=True)
    with zipfile.ZipFile("/data/tiny.zip") as zf:
        zf.extractall(local_dir)
    img_dir = os.path.join(local_dir, "images")
    labels = pd.read_csv(os.path.join(local_dir, "labels.csv"))
    print(f"Extracted {len(labels)} rows from tiny.zip in {time.time() - t0:.1f}s")

    df = dl_utils.build_image_stats_df(labels, img_dir)
    df.to_csv(os.path.join(OUT_ROOT, "image_stats.csv"), index=False)

    data, clean, class_mapping, id_to_idx, train, val, test = dl_utils.clean_and_split(df, seed=dl_utils.SEED)
    class_mapping.to_csv(os.path.join(OUT_ROOT, "class_mapping.csv"), index=False)

    keep_cols = [
        "filename", "class_id", "description", "label_idx", "size_tier",
        "degradation", "suspect_label", "neighbour_class", "file_no",
        "is_gray_mode", "is_gray_rgb", "has_frame", "md5",
    ]
    splits = pd.concat(
        [train.assign(split="train"), val.assign(split="val"), test.assign(split="test")]
    )
    splits[keep_cols + ["split"]].to_csv(os.path.join(OUT_ROOT, "splits.csv"), index=False)

    X_train, y_train = dl_utils.load_partition_arrays(train, img_dir)
    X_val, y_val = dl_utils.load_partition_arrays(val, img_dir)
    X_test, y_test = dl_utils.load_partition_arrays(test, img_dir)
    np.savez(
        cache_path,
        X_train=X_train, y_train=y_train,
        X_val=X_val, y_val=y_val,
        X_test=X_test, y_test=y_test,
    )

    exact = df[df.duplicated("md5", keep=False)]
    exact_conflicting = exact.groupby("md5")["class_id"].nunique()
    exact_conflicting = exact_conflicting[exact_conflicting > 1]

    eda_summary = {
        "n_raw": int(len(df)),
        "n_classes": int(class_mapping["class_id"].nunique()),
        "min_class_size": int(df["class_size"].min()),
        "max_class_size": int(df["class_size"].max()),
        "median_class_size": float(df["description"].value_counts().median()),
        "mean_class_size": float(df["description"].value_counts().mean()),
        "imbalance_ratio": round(float(df["class_size"].max() / df["class_size"].min()), 3),
        "n_exact_dup_images": int(len(exact)),
        "n_exact_dup_conflicting_groups": int(len(exact_conflicting)),
        "n_noisy": int(df["is_noisy"].sum()),
        "n_blurry": int(df["is_blurry"].sum()),
        "n_gray_mode": int(df["is_gray_mode"].sum()),
        "n_gray_rgb": int(df["is_gray_rgb"].sum()),
        "n_frame": int(df["has_frame"].sum()),
        "n_blank": int(df["is_blank"].sum()),
        "n_exposure_outlier": int(df["is_exposure_outlier"].sum()),
        "n_file_order_suspect": int(df["suspect_label"].sum()),
        "file_order_suspect_by_tier": df.groupby("size_tier", observed=True)["suspect_label"].mean().round(4).to_dict(),
        "n_clean_total": int(len(clean)),
        "n_removed": int(len(df) - len(clean)),
        "split_counts": {"train": int(len(train)), "val": int(len(val)), "test": int(len(test))},
        "degradation_counts": clean["degradation"].value_counts().to_dict(),
    }
    with open(os.path.join(OUT_ROOT, "eda_summary.json"), "w") as f:
        json.dump(eda_summary, f, indent=2)

    wall_s = time.time() - t0
    spend = _log_spend("stage_prepare", "CPU", wall_s, "EDA + image_stats + 64/16/20 split + images_cache.npz")
    vol_runs.commit()
    print("Stage 1 complete:", eda_summary)
    return {"eda": eda_summary, "spend": spend}


# =====================================================================
# STAGE 2: CNNs from Scratch + KerasTuner Hyperband & RandomSearch (L4)
# =====================================================================
@app.function(
    image=tf_image,
    gpu="L4",
    cpu=4,
    memory=16384,
    timeout=3600,
    volumes={"/runs": vol_runs},
)
def stage_scratch_cnns(retrain: bool = False):
    import sys
    import keras_tuner as kt
    import numpy as np
    import pandas as pd
    from sklearn.model_selection import train_test_split
    from tensorflow.keras import layers, regularizers
    from tensorflow.keras.callbacks import EarlyStopping
    from tensorflow.keras.utils import to_categorical

    sys.path.insert(0, "/root")
    import dl_utils

    t0 = time.time()
    vol_runs.reload()
    tf, keras = _setup_tf("float32")
    dl_utils.set_all_seeds(dl_utils.SEED)

    X_train, y_train, X_val, y_val, _, _, train_df, val_df, _, _ = _load_cached_dataset()
    y_train_oh = to_categorical(y_train, dl_utils.NUM_CLASSES)
    y_val_oh = to_categorical(y_val, dl_utils.NUM_CLASSES)
    val_unflagged = ~val_df["suspect_label"].values.astype(bool)

    results = _load_results_dict()
    stage_res = {}
    BATCH_SIZE = 64
    MAX_EPOCHS = 40

    def run_exp(name, model, epochs=MAX_EPOCHS, patience=4, notes=""):
        m_path = os.path.join(MODELS_DIR, f"{name}.keras")
        l_path = os.path.join(MODELS_DIR, f"{name}_log.csv")
        if (not retrain) and os.path.exists(m_path) and os.path.exists(l_path) and (name in results):
            print(f"{name}: cached, loading.")
            stage_res[name] = results[name]
            return keras.models.load_model(m_path)
        s = time.time()
        hist = model.fit(
            X_train, y_train_oh,
            validation_data=(X_val, y_val_oh),
            epochs=epochs, batch_size=BATCH_SIZE,
            callbacks=_get_callbacks(keras, name, patience=patience),
            verbose=2,
        ).history
        mins = (time.time() - s) / 60.0
        probs = model.predict(X_val, batch_size=256, verbose=0)
        met = dl_utils.evaluate_probs(probs, y_val, val_unflagged)
        row = {
            "experiment": name,
            **{f"val_{k}": v for k, v in met.items()},
            "best_epoch": int(np.argmin(hist["val_loss"])) + 1,
            "epochs_run": len(hist["loss"]),
            "params": int(model.count_params()),
            "minutes": round(mins, 2),
            "notes": notes,
        }
        results[name] = row
        stage_res[name] = row
        _save_stage_results("scratch", stage_res)
        vol_runs.commit()
        print(f"  -> {name}: val_acc={met['accuracy']:.4f}, val_f1={met['macro_f1']:.4f}, val_f1_unfl={met['f1_unflagged']:.4f} ({mins:.2f} min)")
        return model

    # 01: Baseline CNN (no augmentation)
    keras.backend.clear_session()
    dl_utils.set_all_seeds(dl_utils.SEED)
    m01 = keras.Sequential(
        [
            layers.Input(shape=(dl_utils.IMG_SIZE, dl_utils.IMG_SIZE, 3)),
            layers.Rescaling(1.0 / 255),
            layers.Conv2D(32, (3, 3), padding="same", activation="relu"),
            layers.MaxPooling2D((2, 2)),
            layers.Conv2D(64, (3, 3), padding="same", activation="relu"),
            layers.MaxPooling2D((2, 2)),
            layers.Flatten(),
            layers.Dense(128, activation="relu"),
            layers.Dropout(0.3),
            layers.Dense(dl_utils.NUM_CLASSES, activation="softmax"),
        ],
        name="baseline_cnn",
    )
    run_exp("01_baseline", _compile_model(keras, m01), notes="2-block CNN; no augmentation, no class weights")

    # 02: Baseline + Data Augmentation
    keras.backend.clear_session()
    dl_utils.set_all_seeds(dl_utils.SEED)
    m02 = keras.Sequential(
        [
            layers.Input(shape=(dl_utils.IMG_SIZE, dl_utils.IMG_SIZE, 3)),
            _make_augmentation(keras),
            layers.Rescaling(1.0 / 255),
            layers.Conv2D(32, (3, 3), padding="same", activation="relu"),
            layers.MaxPooling2D((2, 2)),
            layers.Conv2D(64, (3, 3), padding="same", activation="relu"),
            layers.MaxPooling2D((2, 2)),
            layers.Flatten(),
            layers.Dense(128, activation="relu"),
            layers.Dropout(0.3),
            layers.Dense(dl_utils.NUM_CLASSES, activation="softmax"),
        ],
        name="baseline_aug",
    )
    run_exp("02_baseline_aug", _compile_model(keras, m02), notes="Baseline CNN + simple data augmentation")

    # Helper for Deeper CNN with BN + GAP + optional L1/L2
    def build_cnn(cfg):
        reg = regularizers.L1L2(l1=cfg.get("l1", 0.0), l2=cfg.get("l2", 0.0)) if (cfg.get("l1", 0.0) > 0 or cfg.get("l2", 0.0) > 0) else None
        model = keras.Sequential(name="cnn")
        model.add(layers.Input(shape=(dl_utils.IMG_SIZE, dl_utils.IMG_SIZE, 3)))
        if cfg.get("augmentation", True):
            model.add(_make_augmentation(keras))
        model.add(layers.Rescaling(1.0 / 255))
        for f in cfg["filters"]:
            for _ in range(cfg["convs_per_block"]):
                model.add(layers.Conv2D(f, (3, 3), padding="same", use_bias=False, kernel_regularizer=reg))
                model.add(layers.BatchNormalization())
                model.add(layers.Activation("relu"))
            model.add(layers.MaxPooling2D((2, 2)))
        model.add(layers.GlobalAveragePooling2D())
        model.add(layers.Dropout(cfg["dropout"]))
        model.add(layers.Dense(cfg["dense_units"], activation="relu", kernel_regularizer=reg))
        model.add(layers.Dropout(cfg["dropout"]))
        model.add(layers.Dense(dl_utils.NUM_CLASSES, activation="softmax"))
        return _compile_model(keras, model, lr=cfg["learning_rate"])

    # 03: Deeper CNN (4 Conv-BN blocks + GAP)
    keras.backend.clear_session()
    dl_utils.set_all_seeds(dl_utils.SEED)
    default_cfg = {
        "filters": [32, 64, 128, 256],
        "convs_per_block": 1,
        "dense_units": 256,
        "dropout": 0.4,
        "learning_rate": 1e-3,
        "l1": 0.0,
        "l2": 0.0,
        "augmentation": True,
    }
    run_exp("03_deeper_cnn", build_cnn(default_cfg), notes="4 Conv-BN blocks + GAP + augmentation")

    # 04: KerasTuner Hyperband + RandomSearch
    def hypermodel(hp):
        cfg = {
            "filters": [int(f) for f in hp.Choice("filters", ["32-64-128-256", "64-128-256-512"]).split("-")],
            "convs_per_block": hp.Int("convs_per_block", 1, 2),
            "dense_units": hp.Choice("dense_units", [256, 512]),
            "dropout": hp.Float("dropout", 0.1, 0.4, step=0.1),
            "l1": hp.Choice("l1", [0.0, 1e-5]),
            "l2": hp.Choice("l2", [0.0, 1e-5, 1e-4]),
            "learning_rate": hp.Float("learning_rate", 3e-4, 3e-3, sampling="log"),
            "augmentation": True,
        }
        return build_cnn(cfg)

    search_cbs = [EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)]
    idx_sub, _ = train_test_split(np.arange(len(y_train)), train_size=0.4, stratify=y_train, random_state=dl_utils.SEED)
    X_tune, y_tune = X_train[idx_sub], y_train_oh[idx_sub]

    keras.backend.clear_session()
    hb = kt.Hyperband(
        hypermodel, objective="val_accuracy", max_epochs=9, factor=3, hyperband_iterations=1,
        seed=dl_utils.SEED, max_consecutive_failed_trials=10,
        directory=TUNING_DIR, project_name="cnn_hyperband",
        overwrite=(retrain or (not os.path.exists(os.path.join(OUT_ROOT, "tuner_hyperband.csv")))),
    )
    t_hb = time.time()
    hb.search(X_tune, y_tune, validation_data=(X_val, y_val_oh), batch_size=BATCH_SIZE, callbacks=search_cbs, verbose=0)
    hb_min = round((time.time() - t_hb) / 60.0, 2)

    keras.backend.clear_session()
    rs = kt.RandomSearch(
        hypermodel, objective="val_accuracy", max_trials=10, seed=dl_utils.SEED,
        directory=TUNING_DIR, project_name="cnn_random_search",
        overwrite=(retrain or (not os.path.exists(os.path.join(OUT_ROOT, "tuner_random.csv")))),
    )
    t_rs = time.time()
    rs.search(X_train, y_train_oh, validation_data=(X_val, y_val_oh), epochs=12, batch_size=BATCH_SIZE, callbacks=search_cbs, verbose=0)
    rs_min = round((time.time() - t_rs) / 60.0, 2)

    def save_tuner_table(tuner, fname):
        rows = []
        for tr in tuner.oracle.get_best_trials(10):
            row = {k: v for k, v in tr.hyperparameters.values.items() if not k.startswith("tuner/")}
            row["val_accuracy"] = tr.score
            rows.append(row)
        pd.DataFrame(rows).to_csv(os.path.join(OUT_ROOT, fname), index=False)

    save_tuner_table(hb, "tuner_hyperband.csv")
    save_tuner_table(rs, "tuner_random.csv")

    hb_best = hb.get_best_hyperparameters(1)[0]
    rs_best = rs.get_best_hyperparameters(1)[0]
    for name, best_hp in [("04a_cnn_hyperband", hb_best), ("04b_cnn_random", rs_best)]:
        keras.backend.clear_session()
        dl_utils.set_all_seeds(dl_utils.SEED)
        cfg = {k: v for k, v in best_hp.values.items() if not k.startswith("tuner/")}
        run_exp(name, hypermodel(best_hp), notes=f"tuned CNN: {cfg}")

    with open(os.path.join(OUT_ROOT, "tuner_summary.json"), "w") as f:
        json.dump(
            {
                "hyperband_trials": len(hb.oracle.trials),
                "hyperband_minutes": hb_min,
                "hyperband_best": {k: v for k, v in hb_best.values.items() if not k.startswith("tuner/")},
                "random_trials": len(rs.oracle.trials),
                "random_minutes": rs_min,
                "random_best": {k: v for k, v in rs_best.values.items() if not k.startswith("tuner/")},
            },
            f,
            indent=2,
        )

    wall_s = time.time() - t0
    spend = _log_spend("stage_scratch_cnns", "L4", wall_s, "01..04b + Hyperband + RandomSearch")
    vol_runs.commit()
    return {"spend": spend, "results": {k: results[k] for k in ["01_baseline", "02_baseline_aug", "03_deeper_cnn", "04a_cnn_hyperband", "04b_cnn_random"] if k in results}}


# =====================================================================
# STAGE 3: Feature Extraction (11 Backbones + Resolution) + 5-Fold OOF
#          Logistic Regression Label Audit + 3-Seed Ablation (L40S)
# =====================================================================
@app.function(
    image=tf_image,
    gpu="L40S",
    cpu=8,
    memory=32768,
    timeout=3600,
    volumes={"/runs": vol_runs},
)
def stage_features_and_ablation(retrain: bool = False):
    import gc, sys
    import numpy as np
    import pandas as pd
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from sklearn.preprocessing import normalize
    from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
    from tensorflow.keras.utils import to_categorical

    sys.path.insert(0, "/root")
    import dl_utils

    t0 = time.time()
    vol_runs.reload()
    tf, keras = _setup_tf("mixed_bfloat16")
    dl_utils.set_all_seeds(dl_utils.SEED)

    X_train, y_train, X_val, y_val, X_test, y_test, train_df, val_df, test_df, class_mapping = _load_cached_dataset()
    y_train_oh = to_categorical(y_train, dl_utils.NUM_CLASSES)
    y_val_oh = to_categorical(y_val, dl_utils.NUM_CLASSES)
    val_unflagged = ~val_df["suspect_label"].values.astype(bool)
    val_masks = {d: (val_df["degradation"].values == d) for d in ["clean", "noisy", "blurry"]}
    id_to_idx = dict(zip(class_mapping["class_id"], class_mapping["label_idx"]))
    results = _load_results_dict()
    stage_res = {}

    def get_features(name: str, size: int, batch_size: int = 128):
        path = os.path.join(FEATURES_DIR, f"{name}_{size}.npz")
        if os.path.exists(path):
            saved = np.load(path)
            return {s: saved[s] for s in ("train", "val", "test")}
        keras.backend.clear_session()
        gc.collect()
        inputs = keras.Input(shape=(dl_utils.IMG_SIZE, dl_utils.IMG_SIZE, 3))
        extractor = keras.Model(inputs, _backbone_features_layer(keras, inputs, name, size))
        s = time.time()
        feats = {
            split: extractor.predict(X, batch_size=batch_size, verbose=0).astype("float16")
            for split, X in [("train", X_train), ("val", X_val), ("test", X_test)]
        }
        np.savez(path, **feats)
        print(f"Extracted {name} @ {size}px -> dim={feats['train'].shape[1]} in {(time.time() - s):.1f}s")
        del extractor
        keras.backend.clear_session()
        gc.collect()
        vol_runs.commit()
        return feats

    def run_fe_exp(exp_name, feats, y_tr_oh, rows=None, class_weight=None, notes=""):
        m_path = os.path.join(MODELS_DIR, f"{exp_name}.keras")
        l_path = os.path.join(MODELS_DIR, f"{exp_name}_log.csv")
        if (not retrain) and os.path.exists(m_path) and os.path.exists(l_path) and (exp_name in results):
            print(f"{exp_name}: cached.")
            stage_res[exp_name] = results[exp_name]
            return results[exp_name]
        keras.backend.clear_session()
        dl_utils.set_all_seeds(dl_utils.SEED)
        X_tr = feats["train"] if rows is None else feats["train"][rows]
        model = _build_head(keras, feats["train"].shape[1], lr=1e-3, dropout=0.3)
        s = time.time()
        hist = model.fit(
            X_tr, y_tr_oh,
            validation_data=(feats["val"], y_val_oh),
            epochs=40, batch_size=256, class_weight=class_weight,
            callbacks=_get_callbacks(keras, exp_name, patience=4),
            verbose=0,
        ).history
        mins = (time.time() - s) / 60.0
        probs = model.predict(feats["val"], batch_size=512, verbose=0)
        met = dl_utils.evaluate_probs(probs, y_val, val_unflagged)
        row = {
            "experiment": exp_name,
            **{f"val_{k}": v for k, v in met.items()},
            "best_epoch": int(np.argmin(hist["val_loss"])) + 1,
            "epochs_run": len(hist["loss"]),
            "params": int(model.count_params()),
            "minutes": round(mins, 2),
            "notes": notes,
        }
        results[exp_name] = row
        stage_res[exp_name] = row
        _save_stage_results("features", stage_res)
        vol_runs.commit()
        print(f"  -> {exp_name}: val_acc={met['accuracy']:.4f}, val_f1={met['macro_f1']:.4f}, val_f1_unfl={met['f1_unflagged']:.4f}")
        return results[exp_name]

    # 3A. Initial 3 backbones @ 160px + EfficientNetB0 resolution study (96, 160, 224)
    for b in ["mobilenetv2", "efficientnetb0", "resnet50v2"]:
        feats = get_features(b, 160)
        run_fe_exp(f"05_fe_{b}_160", feats, y_train_oh, notes=f"feature extraction: frozen {b} at 160px + linear head")

    for sz in [96, 224]:
        feats = get_features("efficientnetb0", sz)
        run_fe_exp(f"05_fe_efficientnetb0_{sz}", feats, y_train_oh, notes=f"feature extraction: frozen efficientnetb0 at {sz}px + linear head")

    # 3B. Extract extended backbones (including ConvNeXt-Base and ConvNeXt-Large at 160 & 224 px!)
    extra_specs = [
        ("efficientnetb3", 160, 128),
        ("efficientnetv2b3", 160, 128),
        ("efficientnetv2s", 160, 128),
        ("resnet101v2", 160, 128),
        ("convnext_tiny", 160, 128),
        ("convnext_small", 160, 128),
        ("convnext_small", 224, 96),
        ("convnext_base", 160, 96),
        ("convnext_base", 224, 64),
        ("convnext_large", 160, 64),
        ("convnext_large", 224, 48),
    ]
    for b, sz, bs in extra_specs:
        get_features(b, sz, batch_size=bs)

    # 3C. 5-fold StratifiedKFold OOF Logistic Regression on frozen ConvNeXt-Large@224 embeddings (train ONLY!)
    # Explicitly implements Tabela_tecnicas_Grupo7.pdf p.2:
    # "Regressao logistica out-of-fold em embeddings ConvNeXt + ordem dos ficheiros"
    oof_csv = os.path.join(OUT_ROOT, "oof_label_audit.csv")
    if (not retrain) and os.path.exists(oof_csv):
        oof_df = pd.read_csv(oof_csv)
        print("Loaded cached OOF label audit.")
    else:
        print("Running 5-fold StratifiedKFold OOF LogisticRegression on ConvNeXt-Large@224 train embeddings...")
        t_oof = time.time()
        f_cnx = get_features("convnext_large", 224, batch_size=48)
        X_emb = normalize(f_cnx["train"].astype("float32"), norm="l2")
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=dl_utils.SEED)
        oof_probs = np.zeros((len(y_train), dl_utils.NUM_CLASSES), dtype=np.float32)
        for fold, (tr_i, va_i) in enumerate(skf.split(X_emb, y_train), 1):
            clf = LogisticRegression(C=5.0, max_iter=300, solver="lbfgs")
            clf.fit(X_emb[tr_i], y_train[tr_i])
            oof_probs[va_i] = clf.predict_proba(X_emb[va_i]).astype(np.float32)
            fold_acc = (oof_probs[va_i].argmax(axis=1) == y_train[va_i]).mean()
            print(f"  OOF fold {fold}/5 acc={fold_acc:.4f}")
        p_given = oof_probs[np.arange(len(y_train)), y_train]
        oof_pred = oof_probs.argmax(axis=1)
        p_max = oof_probs.max(axis=1)

        fo_suspect = train_df["suspect_label"].values.astype(bool)
        block_idx = train_df["neighbour_class"].map(id_to_idx).fillna(-1).values.astype("int32")
        # High-confidence OOF-only suspect: not caught by file-order, model gives <0.05 to given label & >=0.65 to another
        oof_only_suspect = (~fo_suspect) & (oof_pred != y_train) & (p_given < 0.05) & (p_max >= 0.65)

        oof_df = pd.DataFrame(
            {
                "filename": train_df["filename"].values,
                "given_idx": y_train,
                "file_order_suspect": fo_suspect,
                "neighbour_idx": block_idx,
                "oof_pred": oof_pred,
                "p_given": np.round(p_given, 5),
                "p_max": np.round(p_max, 5),
                "oof_only_suspect": oof_only_suspect,
            }
        )
        oof_df.to_csv(oof_csv, index=False)

        # Cross-check OOF agreement on file-order suspects
        fo_mask = fo_suspect
        oof_audit_summary = {
            "elapsed_s": round(time.time() - t_oof, 1),
            "n_train": int(len(y_train)),
            "oof_overall_acc_on_given": round(float((oof_pred == y_train).mean()), 4),
            "n_file_order_suspect_train": int(fo_mask.sum()),
            "fo_suspect_oof_agrees_given": round(float((oof_pred[fo_mask] == y_train[fo_mask]).mean()), 4),
            "fo_suspect_oof_agrees_block": round(float((oof_pred[fo_mask] == block_idx[fo_mask]).mean()), 4),
            "n_oof_only_suspect_train": int(oof_only_suspect.sum()),
            "oof_only_share_of_train": round(float(oof_only_suspect.mean()), 4),
            "total_flagged_train": int((fo_mask | oof_only_suspect).sum()),
            "total_flagged_share": round(float((fo_mask | oof_only_suspect).mean()), 4),
        }
        with open(os.path.join(OUT_ROOT, "oof_audit_summary.json"), "w") as f:
            json.dump(oof_audit_summary, f, indent=2)
        print("OOF Label Audit Summary:", oof_audit_summary)
        vol_runs.commit()

    # 3D. Section 22: 3-Seed Data-Quality Ablation (strictly NO label smoothing per Tabela_tecnicas_Grupo7.pdf!)
    # Run on BOTH EfficientNetB0@160 (comparable to Group 07) AND ConvNeXt-Base@224!
    suspect_fo = train_df["suspect_label"].values.astype(bool)
    block_idx = train_df["neighbour_class"].map(id_to_idx).fillna(-1).values.astype("int32")
    y_relabel_fo = np.where(suspect_fo, block_idx, y_train).astype("int32")
    oof_only = oof_df["oof_only_suspect"].values.astype(bool)
    oof_pred = oof_df["oof_pred"].values.astype("int32")
    y_relabel_both = np.where(oof_only, oof_pred, y_relabel_fo).astype("int32")

    train_sets = {
        "given": (np.ones(len(y_train), bool), y_train),
        "drop_file_order": (~suspect_fo, y_train),
        "relabel_file_order": (np.ones(len(y_train), bool), y_relabel_fo),
        "relabel_plus_drop_oof": (~oof_only, y_relabel_fo),
        "relabel_plus_relabel_oof": (np.ones(len(y_train), bool), y_relabel_both),
        "clean_only": (train_df["degradation"].values == "clean", y_train),
    }

    ablation_configs = [
        (ts, cw)
        for ts in ["given", "drop_file_order", "relabel_file_order", "relabel_plus_drop_oof", "relabel_plus_relabel_oof"]
        for cw in [False, True]
    ] + [("clean_only", False)]

    def run_ablation_suite(backbone_name: str, size: int):
        csv_path = os.path.join(OUT_ROOT, f"ablation_{backbone_name}_{size}.csv")
        if (not retrain) and os.path.exists(csv_path):
            return pd.read_csv(csv_path)
        F = get_features(backbone_name, size)
        rows = []
        for ts, cw in ablation_configs:
            mask, y_arr = train_sets[ts]
            y_sub = y_arr[mask]
            y_sub_oh = to_categorical(y_sub, dl_utils.NUM_CLASSES)
            cw_dict = dl_utils.balanced_class_weights(y_sub) if cw else None
            for seed in [0, 1, 2]:
                keras.backend.clear_session()
                dl_utils.set_all_seeds(seed)
                m = _build_head(keras, F["train"].shape[1], lr=1e-3, dropout=0.3)
                m.fit(
                    F["train"][mask], y_sub_oh,
                    validation_data=(F["val"], y_val_oh),
                    epochs=40, batch_size=256, class_weight=cw_dict, verbose=0,
                    callbacks=[
                        EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True),
                        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6),
                    ],
                )
                probs = m.predict(F["val"], batch_size=1024, verbose=0)
                pred = probs.argmax(axis=1)
                row = {"train_set": ts, "class_weights": cw, "seed": seed}
                row.update({f"val_{k}": v for k, v in dl_utils.evaluate_probs(probs, y_val, val_unflagged).items()})
                row.update({f"val_acc_{d}": float((pred[mk] == y_val[mk]).mean()) for d, mk in val_masks.items()})
                rows.append(row)
        ab_df = pd.DataFrame(rows)
        ab_df.to_csv(csv_path, index=False)
        vol_runs.commit()
        return ab_df

    ab_eff = run_ablation_suite("efficientnetb0", 160)
    ab_cnx = run_ablation_suite("convnext_base", 224)

    # Select winning recipe from ConvNeXt-Base@224 3-seed ablation (and print both!)
    for label, ab_df in [("EfficientNetB0@160", ab_eff), ("ConvNeXt-Base@224", ab_cnx)]:
        agg = ab_df.groupby(["train_set", "class_weights"])["val_f1_unflagged"].agg(["mean", "std"]).sort_values("mean", ascending=False)
        print(f"\n=== 3-Seed Ablation ({label}) ===")
        print(agg.round(4).to_string())

    agg_cnx = ab_cnx.groupby(["train_set", "class_weights"])["val_f1_unflagged"].mean().sort_values(ascending=False)
    best_ts, best_cw = agg_cnx.index[0]
    selected_recipe = {"train_set": str(best_ts), "class_weights": bool(best_cw), "label_smoothing": 0.0}
    with open(os.path.join(OUT_ROOT, "selected_recipe.json"), "w") as f:
        json.dump(selected_recipe, f, indent=2)
    print("\nSelected Section 22 Recipe:", selected_recipe)

    # Apply recipe to EfficientNetB0@160 (`06_fe_recipe`) and all extended backbones (`09_fe_*`)
    rows_r, y_arr_r = train_sets[best_ts]
    y_tr_r_oh = to_categorical(y_arr_r[rows_r], dl_utils.NUM_CLASSES)
    cw_r = dl_utils.balanced_class_weights(y_arr_r[rows_r]) if best_cw else None

    run_fe_exp(
        "06_fe_recipe",
        get_features("efficientnetb0", 160),
        y_tr_r_oh,
        rows=rows_r,
        class_weight=cw_r,
        notes=f"feature extraction efficientnetb0 160px + {selected_recipe}",
    )

    for b, sz, bs in extra_specs:
        feats = get_features(b, sz, batch_size=bs)
        run_fe_exp(
            f"09_fe_{b}_{sz}",
            feats,
            y_tr_r_oh,
            rows=rows_r,
            class_weight=cw_r,
            notes=f"feature extraction (recipe): frozen {b} at {sz}px + linear head",
        )

    wall_s = time.time() - t0
    spend = _log_spend("stage_features_and_ablation", "L40S", wall_s, "11 backbones FE + 5-fold OOF LR + 3-seed ablations")
    vol_runs.commit()
    return {"spend": spend, "selected_recipe": selected_recipe}


# =====================================================================
# STAGE 4: EfficientNetB0 Two-Stage Fine-Tuning (Completing 08a & 08b) (L40S)
# =====================================================================
@app.function(
    image=tf_image,
    gpu="L40S",
    cpu=4,
    memory=24576,
    timeout=3600,
    volumes={"/runs": vol_runs},
)
def stage_finetune_effb0(retrain: bool = False):
    import sys
    import numpy as np
    from tensorflow.keras.utils import to_categorical

    sys.path.insert(0, "/root")
    import dl_utils

    t0 = time.time()
    vol_runs.reload()
    tf, keras = _setup_tf("mixed_bfloat16")
    dl_utils.set_all_seeds(dl_utils.SEED)

    X_train, y_train, X_val, y_val, _, _, train_df, val_df, _, class_mapping = _load_cached_dataset()
    recipe, rows_r, y_tr_r = _load_training_recipe(train_df, y_train, class_mapping)
    X_tr_r = X_train[rows_r]
    y_tr_r_oh = to_categorical(y_tr_r, dl_utils.NUM_CLASSES)
    y_val_oh = to_categorical(y_val, dl_utils.NUM_CLASSES)
    cw_r = dl_utils.balanced_class_weights(y_tr_r) if recipe["class_weights"] else None
    val_unflagged = ~val_df["suspect_label"].values.astype(bool)
    results = _load_results_dict()
    stage_res = {}

    def run_tl(name, model, epochs, patience, notes, monitor="val_accuracy"):
        m_path = os.path.join(MODELS_DIR, f"{name}.keras")
        l_path = os.path.join(MODELS_DIR, f"{name}_log.csv")
        if (not retrain) and os.path.exists(m_path) and os.path.exists(l_path) and (name in results):
            print(f"{name}: cached.")
            stage_res[name] = results[name]
            return keras.models.load_model(m_path)
        s = time.time()
        hist = model.fit(
            X_tr_r, y_tr_r_oh,
            validation_data=(X_val, y_val_oh),
            epochs=epochs, batch_size=64, class_weight=cw_r,
            callbacks=_get_callbacks(keras, name, patience=patience, monitor=monitor),
            verbose=2,
        ).history
        mins = (time.time() - s) / 60.0
        probs = model.predict(X_val, batch_size=256, verbose=0)
        met = dl_utils.evaluate_probs(probs, y_val, val_unflagged)
        best_ep = int(np.argmax(hist["val_accuracy"])) + 1 if "acc" in monitor else int(np.argmin(hist["val_loss"])) + 1
        row = {
            "experiment": name,
            **{f"val_{k}": v for k, v in met.items()},
            "best_epoch": best_ep,
            "epochs_run": len(hist["loss"]),
            "params": int(model.count_params()),
            "minutes": round(mins, 2),
            "notes": notes,
        }
        results[name] = row
        stage_res[name] = row
        _save_stage_results("effb0", stage_res)
        vol_runs.commit()
        print(f"  -> {name}: val_acc={met['accuracy']:.4f}, val_f1={met['macro_f1']:.4f}, val_f1_unfl={met['f1_unflagged']:.4f} ({mins:.2f} min)")
        return model

    # Stage 1: Frozen head (stop on val_loss so head aligns without memorizing label noise)
    keras.backend.clear_session()
    dl_utils.set_all_seeds(dl_utils.SEED)
    m_head = _compile_model(keras, _build_transfer_model(keras, "efficientnetb0", 160), lr=1e-3)
    run_tl("07_tl_effb0_head", m_head, epochs=10, patience=2,
           notes="stage 1: frozen efficientnetb0 160px + augmentation + new head (stop on val_loss)",
           monitor="val_loss")

    # Stage 2A & 2B: Top 30% (Lecture 17) vs 100% (full base), monitor val_accuracy on noisy val labels
    for name, frac, lr in [
        ("08a_tl_effb0_finetune_top30", 0.30, 1e-4),
        ("08b_tl_effb0_finetune_all", 1.00, 5e-5),
    ]:
        keras.backend.clear_session()
        dl_utils.set_all_seeds(dl_utils.SEED)
        m = keras.models.load_model(os.path.join(MODELS_DIR, "07_tl_effb0_head.keras"))
        m = _compile_model(keras, _unfreeze_top(keras, m, frac), lr=lr, clipnorm=1.0)
        run_tl(name, m, epochs=20, patience=4,
               notes=f"stage 2: fine-tune top {frac:.0%} efficientnetb0 160px, lr={lr}",
               monitor="val_accuracy")

    wall_s = time.time() - t0
    spend = _log_spend("stage_finetune_effb0", "L40S", wall_s, "07_tl_effb0_head + 08a top30 + 08b all")
    vol_runs.commit()
    return {"spend": spend, "results": {k: results[k] for k in ["07_tl_effb0_head", "08a_tl_effb0_finetune_top30", "08b_tl_effb0_finetune_all"] if k in results}}


# =====================================================================
# STAGE 5A: 1-Epoch H100 Benchmark for ConvNeXt Fine-Tuning (Rule #4!)
# =====================================================================
@app.function(
    image=tf_image,
    gpu="H100",
    cpu=8,
    memory=32768,
    timeout=900,
    volumes={"/runs": vol_runs},
)
def stage_convnext_bench():
    import sys
    import numpy as np
    from tensorflow.keras.utils import to_categorical

    sys.path.insert(0, "/root")
    import dl_utils

    t0 = time.time()
    vol_runs.reload()
    tf, keras = _setup_tf("mixed_bfloat16")
    dl_utils.set_all_seeds(dl_utils.SEED)

    X_train, y_train, X_val, y_val, _, _, train_df, val_df, _, class_mapping = _load_cached_dataset()
    _, rows_r, y_tr_r = _load_training_recipe(train_df, y_train, class_mapping)
    # 5% subset (~1,920 imgs) to benchmark exact throughput per epoch on H100
    n_bench = 1920
    Xb = X_train[rows_r][:n_bench]
    yb = to_categorical(y_tr_r[:n_bench], dl_utils.NUM_CLASSES)

    bench = {}
    for bname, bs in [("convnext_small", 64), ("convnext_base", 64), ("convnext_large", 32)]:
        keras.backend.clear_session()
        m = _build_transfer_model(keras, bname, 224)
        m = _unfreeze_top(keras, m, 1.0)
        m = _compile_model(keras, m, lr=2e-5, clipnorm=1.0)
        # Warmup 1 step + measure 1 epoch on n_bench
        s1 = time.time()
        m.fit(Xb[:bs*2], yb[:bs*2], epochs=1, batch_size=bs, verbose=0)
        compile_s = time.time() - s1
        s2 = time.time()
        m.fit(Xb, yb, epochs=1, batch_size=bs, verbose=0)
        dt = time.time() - s2
        full_ep_s = dt * (len(y_tr_r) / n_bench)
        bench[bname] = {
            "batch_size": bs,
            "compile_s": round(compile_s, 1),
            "bench_s": round(dt, 2),
            "est_full_epoch_s": round(full_ep_s, 1),
            "est_15ep_min": round(full_ep_s * 15 / 60.0, 2),
            "est_15ep_usd_h100": round((full_ep_s * 15 / 3600.0) * GPU_RATES_USD_PER_HR["H100"], 3),
        }
        print(f"BENCH {bname}@224 full-FT bs={bs}: {bench[bname]}")

    wall_s = time.time() - t0
    spend = _log_spend("stage_convnext_bench", "H100", wall_s, "5% subset 1-epoch H100 benchmark for ConvNeXt S/B/L")
    with open(os.path.join(OUT_ROOT, "convnext_bench.json"), "w") as f:
        json.dump(bench, f, indent=2)
    vol_runs.commit()
    return {"bench": bench, "spend": spend}


# =====================================================================
# STAGE 5B: Two-Stage Fine-Tuning of ConvNeXt-Small / Base / Large (H100)
# =====================================================================
@app.function(
    image=tf_image,
    gpu="H100",
    cpu=8,
    memory=49152,
    timeout=5400,
    volumes={"/runs": vol_runs},
)
def stage_finetune_convnext(
    backbones: str = "convnext_small,convnext_base,convnext_large",
    retrain: bool = False,
):
    import gc, sys
    import numpy as np
    from tensorflow.keras.utils import to_categorical

    sys.path.insert(0, "/root")
    import dl_utils

    t0 = time.time()
    vol_runs.reload()
    tf, keras = _setup_tf("mixed_bfloat16")
    dl_utils.set_all_seeds(dl_utils.SEED)

    X_train, y_train, X_val, y_val, _, _, train_df, val_df, _, class_mapping = _load_cached_dataset()
    recipe, rows_r, y_tr_r = _load_training_recipe(train_df, y_train, class_mapping)
    X_tr_r = X_train[rows_r]
    y_tr_r_oh = to_categorical(y_tr_r, dl_utils.NUM_CLASSES)
    y_val_oh = to_categorical(y_val, dl_utils.NUM_CLASSES)
    cw_r = dl_utils.balanced_class_weights(y_tr_r) if recipe["class_weights"] else None
    val_unflagged = ~val_df["suspect_label"].values.astype(bool)
    results = _load_results_dict()
    stage_tag = "convnext_" + "_".join(b.strip().replace("convnext_", "") for b in backbones.split(",") if b.strip())
    stage_res = {}

    def make_ds(X, y_oh, bs: int, shuffle: bool = False):
        ds = tf.data.Dataset.from_tensor_slices((X, y_oh))
        if shuffle:
            ds = ds.shuffle(8192, seed=dl_utils.SEED, reshuffle_each_iteration=True)
        return ds.batch(bs).prefetch(tf.data.AUTOTUNE)

    def predict_proba_tta(model, X, tta: bool = False, bs: int = 128):
        probs = model.predict(X, batch_size=bs, verbose=0)
        if tta:
            flipped = np.ascontiguousarray(X[:, :, ::-1])
            probs = (probs + model.predict(flipped, batch_size=bs, verbose=0)) / 2.0
        return probs

    def run_tl(name, model, bs, epochs, patience, notes):
        m_path = os.path.join(MODELS_DIR, f"{name}.keras")
        l_path = os.path.join(MODELS_DIR, f"{name}_log.csv")
        if (not retrain) and os.path.exists(m_path) and os.path.exists(l_path) and (name in results):
            print(f"{name}: cached.")
            stage_res[name] = results[name]
            return results[name]
        tr_ds = make_ds(X_tr_r, y_tr_r_oh, bs=bs, shuffle=True)
        va_ds = make_ds(X_val, y_val_oh, bs=max(bs, 64), shuffle=False)
        s = time.time()
        hist = model.fit(
            tr_ds,
            validation_data=va_ds,
            epochs=epochs, class_weight=cw_r,
            callbacks=_get_callbacks(keras, name, patience=patience, monitor="val_accuracy"),
            verbose=2,
        ).history
        mins = (time.time() - s) / 60.0
        probs = predict_proba_tta(model, X_val, tta=False, bs=max(bs, 64))
        met = dl_utils.evaluate_probs(probs, y_val, val_unflagged)
        row = {
            "experiment": name,
            **{f"val_{k}": v for k, v in met.items()},
            "best_epoch": int(np.argmax(hist["val_accuracy"])) + 1,
            "epochs_run": len(hist["loss"]),
            "params": int(model.count_params()),
            "minutes": round(mins, 2),
            "notes": notes,
        }
        results[name] = row
        stage_res[name] = row
        _save_stage_results(stage_tag, stage_res)
        vol_runs.commit()
        print(f"  -> {name}: val_acc={met['accuracy']:.4f}, val_f1={met['macro_f1']:.4f}, val_f1_unfl={met['f1_unflagged']:.4f} ({mins:.2f} min)")
        return results[name]

    cfg_map = {
        "convnext_small": {"prefix": "10", "size": 224, "bs_head": 128, "bs_ft": 128, "lr_top": 1e-4, "lr_all": 3e-5},
        "convnext_base":  {"prefix": "11", "size": 224, "bs_head": 128, "bs_ft": 128, "lr_top": 8e-5, "lr_all": 2.5e-5},
        "convnext_large": {"prefix": "12", "size": 224, "bs_head": 96,  "bs_ft": 64,  "lr_top": 5e-5, "lr_all": 2e-5},
    }

    ran = []
    for bname in [b.strip() for b in backbones.split(",") if b.strip()]:
        c = cfg_map[bname]
        p, sz = c["prefix"], c["size"]

        # Stage 1: Frozen head with simple augmentation (up to 8 epochs, patience 2)
        head_name = f"{p}a_tl_{bname}_{sz}_head"
        keras.backend.clear_session()
        gc.collect()
        dl_utils.set_all_seeds(dl_utils.SEED)
        m_head = _compile_model(keras, _build_transfer_model(keras, bname, sz), lr=1e-3)
        run_tl(head_name, m_head, c["bs_head"], epochs=8, patience=2,
               notes=f"stage 1: frozen {bname} {sz}px + augmentation + new head")
        ran.append(head_name)
        del m_head

        # Stage 2A (top 30% - Lecture 17) & Stage 2B (100% full base - H4)
        for tag, frac, lr in [
            (f"{p}b_tl_{bname}_{sz}_ft_top30", 0.30, c["lr_top"]),
            (f"{p}c_tl_{bname}_{sz}_ft_all",   1.00, c["lr_all"]),
        ]:
            keras.backend.clear_session()
            gc.collect()
            dl_utils.set_all_seeds(dl_utils.SEED)
            m = keras.models.load_model(os.path.join(MODELS_DIR, f"{head_name}.keras"))
            m = _compile_model(keras, _unfreeze_top(keras, m, frac), lr=lr, clipnorm=1.0)
            run_tl(tag, m, c["bs_ft"], epochs=15, patience=3,
                   notes=f"stage 2: fine-tune top {frac:.0%} {bname} {sz}px, lr={lr}")
            ran.append(tag)
            del m

    wall_s = time.time() - t0
    spend = _log_spend(f"stage_{stage_tag}", "H100", wall_s, f"ConvNeXt fine-tuning ({backbones})")
    vol_runs.commit()
    return {"spend": spend, "ran": ran, "results": stage_res}


# =====================================================================
# STAGE 5B-2: Select Overall Best Model + Validation Flip-TTA Check (L40S)
# =====================================================================
@app.function(
    image=tf_image,
    gpu="L40S",
    cpu=4,
    memory=24576,
    timeout=900,
    volumes={"/runs": vol_runs},
)
def stage_select_tta():
    import sys
    import numpy as np

    sys.path.insert(0, "/root")
    import dl_utils

    t0 = time.time()
    vol_runs.reload()
    tf, keras = _setup_tf("mixed_bfloat16")

    _, _, X_val, y_val, _, _, _, val_df, _, _ = _load_cached_dataset()
    val_unflagged = ~val_df["suspect_label"].values.astype(bool)
    results = _load_results_dict()

    best_row = max(results.values(), key=lambda r: r["val_f1_unflagged"])
    best_exp = best_row["experiment"]
    print(f"Best validation model overall: {best_exp} (val_f1_unflagged={best_row['val_f1_unflagged']:.4f})")

    m = keras.models.load_model(os.path.join(MODELS_DIR, f"{best_exp}.keras"))
    p_no = m.predict(X_val, batch_size=64, verbose=0)
    p_fl = m.predict(np.ascontiguousarray(X_val[:, :, ::-1]), batch_size=64, verbose=0)
    p_tta = (p_no + p_fl) / 2.0

    m_no = dl_utils.evaluate_probs(p_no, y_val, val_unflagged)
    m_tta = dl_utils.evaluate_probs(p_tta, y_val, val_unflagged)
    use_tta = bool(m_tta["f1_unflagged"] > m_no["f1_unflagged"])
    tta_info = {
        "best_experiment": best_exp,
        "val_no_tta": m_no,
        "val_with_tta": m_tta,
        "use_tta": use_tta,
        "delta_f1_unflagged": round(m_tta["f1_unflagged"] - m_no["f1_unflagged"], 5),
    }
    with open(os.path.join(OUT_ROOT, "tta_val_summary.json"), "w") as f:
        json.dump(tta_info, f, indent=2)
    print("TTA validation summary:", tta_info)

    wall_s = time.time() - t0
    spend = _log_spend("stage_select_tta", "L40S", wall_s, f"Select best val model ({best_exp}) + flip TTA check")
    vol_runs.commit()
    return {"spend": spend, "tta_info": tta_info}


# =====================================================================
# STAGE 5C: Multi-Seed Stability Check on Winning Single Model (H100)
# =====================================================================
@app.function(
    image=tf_image,
    gpu="H100",
    cpu=8,
    memory=49152,
    timeout=5400,
    volumes={"/runs": vol_runs},
)
def stage_multiseed(seeds_str: str = "123,456", retrain: bool = False):
    import gc, glob, sys
    import numpy as np
    import pandas as pd
    from tensorflow.keras.utils import to_categorical

    sys.path.insert(0, "/root")
    import dl_utils

    t0 = time.time()
    vol_runs.reload()
    tf, keras = _setup_tf("mixed_bfloat16")

    X_train, y_train, X_val, y_val, _, _, train_df, val_df, _, class_mapping = _load_cached_dataset()
    recipe, rows_r, y_tr_r = _load_training_recipe(train_df, y_train, class_mapping)
    X_tr_r = X_train[rows_r]
    y_tr_r_oh = to_categorical(y_tr_r, dl_utils.NUM_CLASSES)
    y_val_oh = to_categorical(y_val, dl_utils.NUM_CLASSES)
    cw_r = dl_utils.balanced_class_weights(y_tr_r) if recipe["class_weights"] else None
    val_unflagged = ~val_df["suspect_label"].values.astype(bool)

    tta_info = json.load(open(os.path.join(OUT_ROOT, "tta_val_summary.json")))
    best_exp = tta_info["best_experiment"]
    results = _load_results_dict()

    # Exact hyperparameter match to stage_finetune_convnext
    if "convnext_large" in best_exp:
        bname, sz, bs_h, bs_f = "convnext_large", 224, 96, 64
        lr = 5e-5 if "top30" in best_exp else 2e-5
    elif "convnext_base" in best_exp:
        bname, sz, bs_h, bs_f = "convnext_base", 224, 128, 128
        lr = 8e-5 if "top30" in best_exp else 2.5e-5
    else:
        bname, sz, bs_h, bs_f = "convnext_small", 224, 128, 128
        lr = 1e-4 if "top30" in best_exp else 3e-5
    frac = 0.30 if "top30" in best_exp else 1.00

    def make_ds(X, y_oh, bs: int, seed: int, shuffle: bool = False):
        ds = tf.data.Dataset.from_tensor_slices((X, y_oh))
        if shuffle:
            ds = ds.shuffle(8192, seed=seed, reshuffle_each_iteration=True)
        return ds.batch(bs).prefetch(tf.data.AUTOTUNE)

    seed_rows = [
        {
            "seed": 42,
            "experiment": best_exp,
            "val_accuracy": results[best_exp]["val_accuracy"],
            "val_macro_f1": results[best_exp]["val_macro_f1"],
            "val_top5": results[best_exp]["val_top5"],
            "val_acc_unflagged": results[best_exp]["val_acc_unflagged"],
            "val_f1_unflagged": results[best_exp]["val_f1_unflagged"],
        }
    ]

    for seed in [int(x.strip()) for x in seeds_str.split(",") if x.strip()]:
        head_name = f"seed{seed}_{best_exp}_head"
        ft_name = f"seed{seed}_{best_exp}"
        m_path = os.path.join(MODELS_DIR, f"{ft_name}.keras")
        if (not retrain) and os.path.exists(m_path):
            m = keras.models.load_model(m_path)
            probs = m.predict(X_val, batch_size=64, verbose=0)
            met = dl_utils.evaluate_probs(probs, y_val, val_unflagged)
        else:
            keras.backend.clear_session()
            gc.collect()
            dl_utils.set_all_seeds(seed)
            m_h = _compile_model(keras, _build_transfer_model(keras, bname, sz), lr=1e-3)
            m_h.fit(
                make_ds(X_tr_r, y_tr_r_oh, bs=bs_h, seed=seed, shuffle=True),
                validation_data=make_ds(X_val, y_val_oh, bs=bs_h, seed=seed, shuffle=False),
                epochs=8, class_weight=cw_r,
                callbacks=_get_callbacks(keras, head_name, patience=2, monitor="val_accuracy"),
                verbose=2,
            )
            del m_h
            keras.backend.clear_session()
            gc.collect()
            dl_utils.set_all_seeds(seed)
            m = keras.models.load_model(os.path.join(MODELS_DIR, f"{head_name}.keras"))
            m = _compile_model(keras, _unfreeze_top(keras, m, frac), lr=lr, clipnorm=1.0)
            m.fit(
                make_ds(X_tr_r, y_tr_r_oh, bs=bs_f, seed=seed, shuffle=True),
                validation_data=make_ds(X_val, y_val_oh, bs=max(bs_f, 64), seed=seed, shuffle=False),
                epochs=15, class_weight=cw_r,
                callbacks=_get_callbacks(keras, ft_name, patience=3, monitor="val_accuracy"),
                verbose=2,
            )
            probs = m.predict(X_val, batch_size=64, verbose=0)
            met = dl_utils.evaluate_probs(probs, y_val, val_unflagged)
            del m
            vol_runs.commit()
        seed_row = {
            "seed": seed,
            "experiment": ft_name,
            **{f"val_{k}": v for k, v in met.items()},
        }
        with open(os.path.join(OUT_ROOT, f"multiseed_val_seed{seed}.json"), "w") as f:
            json.dump(seed_row, f, indent=2)
        vol_runs.commit()
        print(f"  Seed {seed}: val_acc={met['accuracy']:.4f}, val_f1={met['macro_f1']:.4f}, val_f1_unfl={met['f1_unflagged']:.4f}")

    # Merge seed 42 + all persisted per-seed JSONs cleanly (safe for parallel seed runs)
    vol_runs.reload()
    by_seed = {42: seed_rows[0]}
    for p in sorted(glob.glob(os.path.join(OUT_ROOT, "multiseed_val_seed*.json"))):
        r = json.load(open(p))
        by_seed[int(r["seed"])] = r
    sdf = pd.DataFrame([by_seed[s] for s in sorted(by_seed)])
    sdf.to_csv(os.path.join(OUT_ROOT, "multiseed_val.csv"), index=False)
    wall_s = time.time() - t0
    spend = _log_spend(f"stage_multiseed_{seeds_str}", "H100", wall_s, f"Multi-seed stability for {best_exp} (seeds {seeds_str})")
    vol_runs.commit()
    return {"spend": spend, "multiseed": sdf.to_dict("records")}


# =====================================================================
# STAGE 6: Final Held-Out Test Evaluation + Error Analysis + Figures (L40S)
# =====================================================================
@app.function(
    image=tf_image,
    gpu="L40S",
    cpu=4,
    memory=24576,
    timeout=1800,
    volumes={"/runs": vol_runs},
)
def stage_final_eval():
    import gc, sys
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import seaborn as sns
    from sklearn.metrics import classification_report, confusion_matrix, f1_score

    sys.path.insert(0, "/root")
    import dl_utils

    t0 = time.time()
    vol_runs.reload()
    tf, keras = _setup_tf("mixed_bfloat16")

    X_train, y_train, X_val, y_val, X_test, y_test, train_df, val_df, test_df, class_mapping = _load_cached_dataset()
    results = _load_results_dict()
    tta_info = json.load(open(os.path.join(OUT_ROOT, "tta_val_summary.json")))
    FINAL_NAME = tta_info["best_experiment"]
    USE_TTA = bool(tta_info["use_tta"])

    test_unflagged = ~test_df["suspect_label"].values.astype(bool)
    test_tiers = test_df["size_tier"].astype(str).values
    test_masks = {d: (test_df["degradation"].values == d) for d in ["clean", "noisy", "blurry"]}
    id_to_idx = dict(zip(class_mapping["class_id"], class_mapping["label_idx"]))
    short_name = class_mapping["description"].str.split(",").str[0].values

    def is_fe(name):
        return name.startswith(("05_fe_", "06_fe_", "09_fe_"))

    def inputs_for_test(name):
        if is_fe(name):
            if name == "06_fe_recipe":
                b, sz = "efficientnetb0", 160
            else:
                b, sz_s = name.split("_", 2)[2].rsplit("_", 1)
                sz = int(sz_s)
            return np.load(os.path.join(FEATURES_DIR, f"{b}_{sz}.npz"))["test"]
        return X_test

    def predict_proba(model, X, tta=False, bs=64):
        probs = model.predict(X, batch_size=bs, verbose=0)
        if tta:
            flipped = np.ascontiguousarray(X[:, :, ::-1])
            probs = (probs + model.predict(flipped, batch_size=bs, verbose=0)) / 2.0
        return probs

    # Milestone models to evaluate ONCE on held-out test set
    best_cnn = max(["04a_cnn_hyperband", "04b_cnn_random"], key=lambda n: results[n]["val_f1_unflagged"])
    best_eff_ft = max(["08a_tl_effb0_finetune_top30", "08b_tl_effb0_finetune_all"], key=lambda n: results[n]["val_f1_unflagged"])
    best_fe_cnx = max([k for k in results if k.startswith("09_fe_convnext")], key=lambda n: results[n]["val_f1_unflagged"])

    main_models = [
        ("Baseline CNN", "01_baseline"),
        ("Best CNN from scratch", best_cnn),
        ("Feature extraction (EffNetB0 + recipe)", "06_fe_recipe"),
        ("Fine-tuned EfficientNetB0", best_eff_ft),
        ("Frozen ConvNeXt-Small (160px, Group baseline)", "09_fe_convnext_small_160"),
        (f"Best frozen ConvNeXt ({best_fe_cnx})", best_fe_cnx),
        (f"Final model ({FINAL_NAME})", FINAL_NAME),
    ]
    # Deduplicate by experiment name while preserving order
    seen_e = set()
    eval_list = []
    for lbl, exp in main_models:
        if exp in results and exp not in seen_e:
            seen_e.add(exp)
            eval_list.append((lbl, exp))

    test_rows = []
    final_probs = None
    for lbl, exp in eval_list:
        keras.backend.clear_session()
        gc.collect()
        m = keras.models.load_model(os.path.join(MODELS_DIR, f"{exp}.keras"))
        use_t = USE_TTA and (exp == FINAL_NAME) and (not is_fe(exp))
        probs = predict_proba(m, inputs_for_test(exp), tta=use_t, bs=256 if is_fe(exp) else 64)
        met = dl_utils.full_test_metrics(probs, y_test, test_unflagged, test_masks)
        test_rows.append({"model": lbl, "experiment": exp, "tta": use_t, **met})
        if exp == FINAL_NAME:
            final_probs = probs
            np.save(os.path.join(OUT_ROOT, "final_test_probs.npy"), probs.astype("float32"))
            # Also evaluate without TTA for exact ablation table
            if use_t:
                probs_no = predict_proba(m, inputs_for_test(exp), tta=False, bs=64)
                met_no = dl_utils.full_test_metrics(probs_no, y_test, test_unflagged, test_masks)
                test_rows.append({"model": f"Final model without TTA ({FINAL_NAME})", "experiment": f"{FINAL_NAME}_no_tta", "tta": False, **met_no})
        del m

    # Also evaluate multi-seed models on test for mean +/- std stability reporting!
    multiseed_test = []
    ms_csv = os.path.join(OUT_ROOT, "multiseed_val.csv")
    if os.path.exists(ms_csv):
        ms_df = pd.read_csv(ms_csv)
        for _, r in ms_df.iterrows():
            exp_s = r["experiment"]
            if exp_s == FINAL_NAME:
                probs_s = final_probs
            else:
                keras.backend.clear_session()
                gc.collect()
                ms_m = keras.models.load_model(os.path.join(MODELS_DIR, f"{exp_s}.keras"))
                probs_s = predict_proba(ms_m, X_test, tta=USE_TTA, bs=64)
                del ms_m
            met_s = dl_utils.full_test_metrics(probs_s, y_test, test_unflagged, test_masks)
            multiseed_test.append({"seed": int(r["seed"]), "experiment": exp_s, **met_s})
        pd.DataFrame(multiseed_test).to_csv(os.path.join(OUT_ROOT, "multiseed_test.csv"), index=False)

    test_df_res = pd.DataFrame(test_rows)
    test_df_res.to_csv(os.path.join(OUT_ROOT, "test_results.csv"), index=False)
    print("\n=== HELD-OUT TEST RESULTS ===")
    print(test_df_res[["experiment", "accuracy", "macro_f1", "top5", "acc_unflagged", "f1_unflagged", "acc_clean", "acc_noisy", "acc_blurry"]].round(4).to_string())

    # Detailed Error Analysis on Final Model
    final_pred = final_probs.argmax(axis=1)
    correct = final_pred == y_test
    errors = ~correct

    # Per-tier test metrics
    tier_rows = {}
    for t in dl_utils.TIER_NAMES:
        mk = test_tiers == t
        tier_rows[t] = {
            "test_images": int(mk.sum()),
            "accuracy": round(float(correct[mk].mean()), 4),
            "macro_f1": round(float(f1_score(y_test[mk], final_pred[mk], labels=np.unique(y_test[mk]), average="macro")), 4),
        }

    # Per-class test metrics & Spearman correlations
    rep = classification_report(y_test, final_pred, labels=np.arange(dl_utils.NUM_CLASSES), output_dict=True, zero_division=0)
    per_class = pd.DataFrame({i: rep[str(i)] for i in range(dl_utils.NUM_CLASSES)}).T
    per_class.index = short_name
    per_class["train_images"] = np.bincount(y_train, minlength=dl_utils.NUM_CLASSES)
    per_class["suspect_rate"] = train_df.groupby("label_idx")["suspect_label"].mean().reindex(range(dl_utils.NUM_CLASSES)).values
    per_class["tier"] = train_df.drop_duplicates("label_idx").set_index("label_idx")["size_tier"].reindex(range(dl_utils.NUM_CLASSES)).astype(str).values
    per_class.to_csv(os.path.join(OUT_ROOT, "per_class_test.csv"))

    spearman_size = float(per_class["f1-score"].corr(per_class["train_images"], method="spearman"))
    spearman_suspect = float(per_class["f1-score"].corr(per_class["suspect_rate"], method="spearman"))

    # Confusions
    cm = confusion_matrix(y_test, final_pred, labels=np.arange(dl_utils.NUM_CLASSES))
    off_diag = cm.copy()
    np.fill_diagonal(off_diag, 0)
    i_idx, j_idx = np.nonzero(off_diag)
    pairs = pd.DataFrame(
        {
            "true_class": short_name[i_idx],
            "predicted_as": short_name[j_idx],
            "errors": off_diag[i_idx, j_idx],
            "share_of_true": off_diag[i_idx, j_idx] / cm[i_idx].sum(axis=1),
        }
    ).sort_values("errors", ascending=False)
    pairs.head(30).to_csv(os.path.join(OUT_ROOT, "top_confusions.csv"), index=False)

    in_top5 = (np.argsort(final_probs, axis=1)[:, -5:] == y_test[:, None]).any(axis=1)
    flagged = ~test_unflagged
    block_test = test_df["neighbour_class"].map(id_to_idx).fillna(-1).values.astype("int32")
    n_block = int((flagged & (final_pred == block_test)).sum())
    corrected_acc = float((correct | (flagged & (final_pred == block_test))).mean())
    confident_errors = np.flatnonzero(errors)[np.argsort(-final_probs[errors].max(axis=1))][:24]

    error_summary = {
        "final_model": FINAL_NAME,
        "use_tta": USE_TTA,
        "total_test": int(len(y_test)),
        "total_errors": int(errors.sum()),
        "pct_errors_in_top5": round(float(in_top5[errors].mean()), 4),
        "top20_confusions_share_of_errors": round(float(pairs.head(20)["errors"].sum() / errors.sum()), 4),
        "spearman_f1_vs_train_images": round(spearman_size, 4),
        "spearman_f1_vs_suspect_rate": round(spearman_suspect, 4),
        "n_test_suspect": int(flagged.sum()),
        "suspect_pred_given": round(float((final_pred[flagged] == y_test[flagged]).mean()), 4),
        "suspect_pred_block": round(float((final_pred[flagged] == block_test[flagged]).mean()), 4),
        "n_errors_matching_block_class": n_block,
        "share_errors_matching_block_class": round(float(n_block / errors.sum()), 4),
        "measured_test_acc": round(float(correct.mean()), 4),
        "block_adjusted_test_acc": round(corrected_acc, 4),
        "suspect_share_in_top24_confident_errors": round(float(flagged[confident_errors].mean()), 4),
        "tier_breakdown": tier_rows,
        "mean_conf_correct": round(float(final_probs.max(axis=1)[correct].mean()), 4),
        "mean_conf_wrong": round(float(final_probs.max(axis=1)[errors].mean()), 4),
    }
    with open(os.path.join(OUT_ROOT, "error_analysis_summary.json"), "w") as f:
        json.dump(error_summary, f, indent=2)

    # ---- Generate high-DPI publication figures for report & notebook ----
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

    # Fig 1: Class distribution & tier/suspect overview
    img_stats = pd.read_csv(os.path.join(OUT_ROOT, "image_stats.csv"))
    cc = img_stats["description"].value_counts()
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4))
    axes[0].bar(range(len(cc)), cc.values, color=dl_utils.GOLD, width=1.0)
    axes[0].axhline(cc.mean(), color=dl_utils.BROWN, linestyle="--", linewidth=1.2, label=f"Mean = {cc.mean():.0f}")
    axes[0].set_xlabel("Classes (sorted by frequency)")
    axes[0].set_ylabel("Images per class")
    axes[0].set_title("Class-size distribution (4 discrete tiers)")
    axes[0].legend(frameon=False)
    rate = img_stats.groupby("size_tier", observed=True)["suspect_label"].mean().reindex(dl_utils.TIER_NAMES)
    axes[1].bar(rate.index, rate.values * 100, color=dl_utils.BROWN, width=0.55)
    for i, v in enumerate(rate.values * 100):
        axes[1].text(i, v + 0.6, f"{v:.1f}%", ha="center", fontsize=9)
    axes[1].set_ylim(0, 25)
    axes[1].set_ylabel("File-order suspect labels (%)")
    axes[1].set_title("Label-noise rate by class-size tier")
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "fig1_eda_imbalance_noise.png"), dpi=300)
    plt.close()

    # Fig 2: Progression across all validation experiments
    res_df = pd.DataFrame(results.values()).sort_values("val_f1_unflagged", ascending=True)
    fig, ax = plt.subplots(figsize=(9.5, max(4.2, 0.28 * len(res_df) + 0.8)))
    colors = [dl_utils.BROWN if n == FINAL_NAME else dl_utils.GOLD for n in res_df["experiment"]]
    ax.barh(res_df["experiment"], res_df["val_f1_unflagged"], color=colors)
    for i, v in enumerate(res_df["val_f1_unflagged"]):
        ax.text(v + 0.008, i, f"{v:.3f}", va="center", fontsize=8)
    ax.set_xlim(0, min(1.0, res_df["val_f1_unflagged"].max() + 0.09))
    ax.set_xlabel("Validation Macro-F1 (unflagged images)")
    ax.set_title("Validation progression across all models (selected final model in brown)")
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "fig2_model_progression.png"), dpi=300)
    plt.close()

    # Fig 3: Training curves of final model (Stage 2 fine-tuning)
    log_path = os.path.join(MODELS_DIR, f"{FINAL_NAME}_log.csv")
    if os.path.exists(log_path):
        h = pd.read_csv(log_path)
        ep = np.arange(1, len(h) + 1)
        best_ep = int(h["val_accuracy"].idxmax()) + 1 if "val_accuracy" in h.columns else int(h["val_loss"].idxmin()) + 1
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.4))
        for ax, metric, title in zip(axes, ["loss", "accuracy"], ["Cross-entropy loss", "Accuracy"]):
            ax.plot(ep, h[metric], color=dl_utils.GOLD, linewidth=2, label=f"Train {metric}")
            ax.plot(ep, h[f"val_{metric}"], color=dl_utils.BROWN, linewidth=2, label=f"Val {metric}")
            ax.axvline(best_ep, color="#444444", linestyle="--", linewidth=1, label=f"Best epoch ({best_ep})")
            ax.set_xlabel("Epoch")
            ax.set_title(f"{FINAL_NAME}: {title}")
            ax.legend(frameon=False, fontsize=8.5)
        plt.tight_layout()
        plt.savefig(os.path.join(FIGURES_DIR, "fig3_final_training_curves.png"), dpi=300)
        plt.close()

    # Fig 4: Test breakdown (Degradation comparison: frozen ConvNeXt-Small vs Final Fine-tuned + Tier breakdown)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.5))
    deg_labels = ["Clean", "Noisy", "Blurry"]
    fin_row = test_df_res[test_df_res["experiment"] == FINAL_NAME].iloc[0]
    frz_row = test_df_res[test_df_res["experiment"] == "09_fe_convnext_small_160"].iloc[0]
    x = np.arange(3)
    w = 0.34
    v_frz = [frz_row["acc_clean"] * 100, frz_row["acc_noisy"] * 100, frz_row["acc_blurry"] * 100]
    v_fin = [fin_row["acc_clean"] * 100, fin_row["acc_noisy"] * 100, fin_row["acc_blurry"] * 100]
    axes[0].bar(x - w / 2, v_frz, w, color=dl_utils.GOLD, label="Frozen ConvNeXt-S (160px)")
    axes[0].bar(x + w / 2, v_fin, w, color=dl_utils.BROWN, label="Final fine-tuned model")
    for xi, (a, b) in enumerate(zip(v_frz, v_fin)):
        axes[0].text(xi - w / 2, a + 1.2, f"{a:.1f}%", ha="center", fontsize=8)
        axes[0].text(xi + w / 2, b + 1.2, f"{b:.1f}%", ha="center", fontsize=8)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(deg_labels)
    axes[0].set_ylim(0, 100)
    axes[0].set_ylabel("Test accuracy (%)")
    axes[0].set_title("Test accuracy by image degradation")
    axes[0].legend(frameon=False, fontsize=8.5)

    t_accs = [tier_rows[t]["accuracy"] * 100 for t in dl_utils.TIER_NAMES]
    t_f1s = [tier_rows[t]["macro_f1"] * 100 for t in dl_utils.TIER_NAMES]
    xt = np.arange(len(dl_utils.TIER_NAMES))
    axes[1].bar(xt - w / 2, t_accs, w, color=dl_utils.GOLD, label="Accuracy (%)")
    axes[1].bar(xt + w / 2, t_f1s, w, color=dl_utils.BROWN, label="Tier Macro-F1 (×100)")
    for xi, (a, b) in enumerate(zip(t_accs, t_f1s)):
        axes[1].text(xi - w / 2, a + 1.2, f"{a:.1f}", ha="center", fontsize=8)
        axes[1].text(xi + w / 2, b + 1.2, f"{b:.1f}", ha="center", fontsize=8)
    axes[1].set_xticks(xt)
    axes[1].set_xticklabels(dl_utils.TIER_NAMES, fontsize=9)
    axes[1].set_ylim(0, 100)
    axes[1].set_ylabel("Score (%)")
    axes[1].set_title("Final model test performance by class-size tier")
    axes[1].legend(frameon=False, fontsize=8.5)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "fig4_test_robustness_tiers.png"), dpi=300)
    plt.close()

    # Fig 5: Confusion matrix of top-12 error-involved classes + Confidence distribution
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), gridspec_kw={"width_ratios": [1.35, 1.0]})
    involved = np.argsort(off_diag.sum(axis=0) + off_diag.sum(axis=1))[-12:]
    sub = cm[np.ix_(involved, involved)] / cm[involved].sum(axis=1, keepdims=True)
    sns.heatmap(
        sub, annot=True, fmt=".2f", cmap="YlOrBr", ax=axes[0], cbar=False,
        xticklabels=short_name[involved], yticklabels=short_name[involved], annot_kws={"size": 7.5},
    )
    axes[0].set_xlabel("Predicted class")
    axes[0].set_ylabel("True class")
    axes[0].set_title("Row-normalised confusions (top 12 error classes)")
    axes[0].tick_params(axis="x", rotation=45, labelsize=8)
    axes[0].tick_params(axis="y", labelsize=8)

    conf = final_probs.max(axis=1)
    axes[1].hist(conf[correct], bins=25, alpha=0.75, color=dl_utils.GOLD, label="Correct")
    axes[1].hist(conf[errors], bins=25, alpha=0.75, color=dl_utils.BROWN, label="Wrong")
    axes[1].set_xlabel("Max softmax probability")
    axes[1].set_ylabel("Number of test images")
    axes[1].set_title("Prediction confidence distribution (test set)")
    axes[1].legend(frameon=False, fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "fig5_confusions_confidence.png"), dpi=300)
    plt.close()

    # Fig 6: 24 most confident errors grid (showing label noise vs real mistakes)
    fig, axes = plt.subplots(3, 8, figsize=(14, 5.8))
    for ax, idx in zip(axes.ravel(), confident_errors):
        ax.imshow(X_test[idx])
        tag = " [S]" if flagged[idx] else ""
        ax.set_title(
            f"T: {short_name[y_test[idx]][:11]}\nP: {short_name[final_pred[idx]][:11]} ({final_probs[idx].max():.2f}){tag}",
            fontsize=7,
        )
        ax.axis("off")
    fig.suptitle("Top 24 most confident test errors ([S] = file-order suspect label)", fontsize=11)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "fig6_confident_errors.png"), dpi=220)
    plt.close()

    wall_s = time.time() - t0
    spend = _log_spend("stage_final_eval", "L40S", wall_s, "Held-out test evaluation + error analysis + 6 figures")
    vol_runs.commit()
    return {"spend": spend, "error_summary": error_summary}


@app.local_entrypoint()
def main(
    stage: str = "prepare",
    retrain: bool = False,
    backbones: str = "convnext_small,convnext_base,convnext_large",
    seeds: str = "123,456",
):
    stages = [s.strip() for s in stage.split(",")]
    for st in stages:
        if st == "prepare":
            print("PREPARE:", stage_prepare.remote(force=retrain))
        elif st == "scratch":
            print("SCRATCH:", stage_scratch_cnns.remote(retrain=retrain))
        elif st == "features":
            print("FEATURES:", stage_features_and_ablation.remote(retrain=retrain))
        elif st == "effb0":
            print("EFFB0:", stage_finetune_effb0.remote(retrain=retrain))
        elif st == "convnext_bench":
            print("BENCH:", stage_convnext_bench.remote())
        elif st == "convnext":
            print("CONVNEXT:", stage_finetune_convnext.remote(backbones=backbones, retrain=retrain))
        elif st == "select_tta":
            print("SELECT_TTA:", stage_select_tta.remote())
        elif st == "seeds":
            print("SEEDS:", stage_multiseed.remote(seeds_str=seeds, retrain=retrain))
        elif st == "eval":
            print("EVAL:", stage_final_eval.remote())
        else:
            raise ValueError(f"Unknown stage: {st}")
