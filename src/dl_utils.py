"""Shared utilities for NOVA IMS Deep Learning Group 07 (Tiny ImageNet Classification).

Matches Group 07's exact EDA thresholds, split protocol (SEED=42, 64/16/20 stratified
by class and degradation), and visual palette (#D4A017 gold / #8B4513 brown).
"""
from __future__ import annotations

import hashlib
import os
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from PIL import Image
from sklearn.metrics import (
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

SEED = 42
IMG_SIZE = 64
NUM_CLASSES = 200
GOLD = "#D4A017"
BROWN = "#8B4513"
CREAM = "#FAF7F2"
CHARCOAL = "#2B2B2B"

TIER_BINS = [0, 160, 260, 430, 10_000]
TIER_NAMES = ["small", "medium-low", "medium-high", "large"]

THRESHOLDS = {
    "chroma_noise_min": 7.5,
    "laplacian_var_max": 100.0,
    "channel_diff_max": 1.0,
    "frame_sides_min": 3,
    "pixel_std_max": 5.0,
}


def set_all_seeds(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import tensorflow as tf
        tf.random.set_seed(seed)
        tf.keras.utils.set_random_seed(seed)
    except Exception:
        pass


def dhash(img: Image.Image, hash_size: int = 8) -> str:
    """64-bit difference hash as a hex string."""
    small = np.asarray(
        img.convert("L").resize((hash_size + 1, hash_size), Image.BILINEAR),
        dtype=np.int16,
    )
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return np.packbits(bits).tobytes().hex()


def immerkaer_noise(channel: np.ndarray) -> float:
    """Fast noise variance estimator (Immerkaer, 1996)."""
    c = channel
    k = (
        c[:-2, :-2] - 2 * c[:-2, 1:-1] + c[:-2, 2:]
        - 2 * c[1:-1, :-2] + 4 * c[1:-1, 1:-1] - 2 * c[1:-1, 2:]
        + c[2:, :-2] - 2 * c[2:, 1:-1] + c[2:, 2:]
    )
    h, w = c.shape
    return float(np.sqrt(np.pi / 2) * np.abs(k).sum() / (6 * (w - 2) * (h - 2)))


def frame_sides(
    rgb: np.ndarray,
    strip: int = 2,
    gap: int = 4,
    max_std: float = 8.0,
    min_diff: float = 25.0,
) -> int:
    """Count image borders (0-4) with a uniform strip distinct from adjacent content."""
    sides = [
        (rgb[:strip], rgb[strip + gap : strip + 2 * gap]),
        (rgb[-strip:], rgb[-strip - 2 * gap : -strip - gap]),
        (rgb[:, :strip], rgb[:, strip + gap : strip + 2 * gap]),
        (rgb[:, -strip:], rgb[:, -strip - 2 * gap : -strip - gap]),
    ]
    n = 0
    for edge, inner in sides:
        edge_f, inner_f = edge.reshape(-1, 3), inner.reshape(-1, 3)
        uniform = edge_f.std(axis=0).mean() < max_std
        different = np.abs(edge_f.mean(axis=0) - inner_f.mean(axis=0)).mean() > min_diff
        n += int(uniform and different)
    return n


def inspect_and_featurize_image(path: str) -> dict:
    """Single-pass decode, technical metadata, hashes, and quality metrics."""
    info = {
        "readable": False,
        "width": None,
        "height": None,
        "mode": None,
        "format": None,
        "error": None,
    }
    try:
        with Image.open(path) as raw:
            raw.load()
            info.update(
                readable=True,
                width=raw.width,
                height=raw.height,
                mode=raw.mode,
                format=raw.format,
            )
            img = raw.convert("RGB")
        arr_u8 = np.asarray(img)
        rgb = arr_u8.astype(np.float32)
        gray = rgb @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
        ycbcr = np.asarray(img.convert("YCbCr"), dtype=np.float32)
        laplacian = (
            -4 * gray[1:-1, 1:-1]
            + gray[:-2, 1:-1]
            + gray[2:, 1:-1]
            + gray[1:-1, :-2]
            + gray[1:-1, 2:]
        )
        ch_means = rgb.reshape(-1, 3).mean(axis=0)
        info.update(
            md5=hashlib.md5(arr_u8.tobytes()).hexdigest(),
            dhash=dhash(img),
            laplacian_var=float(laplacian.var()),
            chroma_noise=float(
                (immerkaer_noise(ycbcr[..., 1]) + immerkaer_noise(ycbcr[..., 2])) / 2
            ),
            luma_noise=immerkaer_noise(ycbcr[..., 0]),
            channel_diff=float(
                max(
                    np.abs(rgb[..., 0] - rgb[..., 1]).mean(),
                    np.abs(rgb[..., 1] - rgb[..., 2]).mean(),
                    np.abs(rgb[..., 0] - rgb[..., 2]).mean(),
                )
            ),
            frame_sides=frame_sides(rgb),
            pixel_std=float(gray.std()),
            brightness=float(gray.mean()),
            mean_r=float(ch_means[0]),
            mean_g=float(ch_means[1]),
            mean_b=float(ch_means[2]),
            colour_cast=float(ch_means.max() - ch_means.min()),
        )
    except Exception as exc:
        info["error"] = str(exc)
    return info


def iqr_bounds(values: pd.Series) -> tuple[float, float]:
    q1, q3 = np.percentile(values, [25, 75])
    iqr = q3 - q1
    return float(q1 - 1.5 * iqr), float(q3 + 1.5 * iqr)


def build_image_stats_df(labels: pd.DataFrame, img_dir: str) -> pd.DataFrame:
    """Compute exact Part I data-quality table matching Group 07's notebook."""
    df = labels.copy()
    class_counts = df["description"].value_counts()
    df["class_size"] = df["description"].map(class_counts)
    df["size_tier"] = pd.cut(df["class_size"], bins=TIER_BINS, labels=TIER_NAMES)

    records = []
    for fname in df["filename"]:
        rec = inspect_and_featurize_image(os.path.join(img_dir, fname))
        rec["filename"] = fname
        records.append(rec)
    stats = pd.DataFrame(records)
    df = df.merge(stats, on="filename")

    trivial_hashes = {"0" * 16, "f" * 16}
    df["dup_group"] = np.where(df["dhash"].isin(trivial_hashes), None, df["dhash"])
    df["is_noisy"] = df["chroma_noise"] > THRESHOLDS["chroma_noise_min"]
    df["is_blurry"] = df["laplacian_var"] < THRESHOLDS["laplacian_var_max"]
    df["is_gray_mode"] = df["mode"] == "L"
    df["is_gray_rgb"] = (~df["is_gray_mode"]) & (df["channel_diff"] < THRESHOLDS["channel_diff_max"])
    df["has_frame"] = df["frame_sides"] >= THRESHOLDS["frame_sides_min"]
    df["is_blank"] = df["pixel_std"] < THRESHOLDS["pixel_std_max"]
    df["is_degraded"] = df["is_noisy"] | df["is_blurry"]

    for col in ["brightness", "pixel_std", "colour_cast"]:
        low, high = iqr_bounds(df[col])
        df[f"{col}_outlier"] = (df[col] < low) | (df[col] > high)
    df["is_exposure_outlier"] = df[
        ["brightness_outlier", "pixel_std_outlier", "colour_cast_outlier"]
    ].any(axis=1)

    # File-order suspect label detection (Section 8.2)
    file_no = df["filename"].str.extract(r"(\d+)", expand=False).astype(int)
    order = df.assign(file_no=file_no).sort_values("file_no")
    prev_cls = order["class_id"].shift(1)
    next_cls = order["class_id"].shift(-1)
    order["neighbour_class"] = prev_cls.where(prev_cls == next_cls)
    order["suspect_label"] = order["neighbour_class"].notna() & (
        order["class_id"] != order["neighbour_class"]
    )
    idx_map = order.set_index("filename")
    df["file_no"] = df["filename"].map(idx_map["file_no"])
    df["neighbour_class"] = df["filename"].map(idx_map["neighbour_class"])
    df["suspect_label"] = df["filename"].map(idx_map["suspect_label"]).astype(bool)
    return df


def clean_and_split(df: pd.DataFrame, seed: int = SEED):
    """Apply Part II exclusion rules and exact 64/16/20 stratified split."""
    data = df.copy()
    data["exclude_reason"] = None

    def set_reason(mask, reason):
        data.loc[mask & data["exclude_reason"].isna(), "exclude_reason"] = reason

    set_reason(~data["readable"], "unreadable")
    set_reason(data["is_blank"], "near_constant")

    data["dup_key"] = data["md5"]
    group_n_labels = data.groupby("dup_key")["class_id"].transform("nunique")
    group_size = data.groupby("dup_key")["filename"].transform("count")
    set_reason((group_size > 1) & (group_n_labels > 1), "duplicate_conflicting_labels")
    is_extra_copy = data.duplicated("dup_key", keep="first") & (group_n_labels == 1)
    set_reason(is_extra_copy, "duplicate_copy")

    clean = data[data["exclude_reason"].isna()].copy()
    clean["degradation"] = np.select(
        [clean["is_noisy"], clean["is_blurry"]], ["noisy", "blurry"], "clean"
    )

    class_mapping = (
        df[["class_id", "description"]]
        .drop_duplicates()
        .sort_values("class_id")
        .reset_index(drop=True)
    )
    class_mapping["label_idx"] = class_mapping.index
    id_to_idx = dict(zip(class_mapping["class_id"], class_mapping["label_idx"]))
    clean["label_idx"] = clean["class_id"].map(id_to_idx)

    strat_key = clean["label_idx"].astype(str) + "_" + clean["degradation"]
    gsize = strat_key.map(strat_key.value_counts())
    strat_key = strat_key.where(gsize >= 10, clean["label_idx"].astype(str) + "_clean")

    train_val, test = train_test_split(
        clean, test_size=0.20, stratify=strat_key, random_state=seed
    )
    train, val = train_test_split(
        train_val,
        test_size=0.20,
        stratify=strat_key.loc[train_val.index],
        random_state=seed,
    )

    assert not (set(train["filename"]) & set(val["filename"]))
    assert not (set(train["filename"]) & set(test["filename"]))
    assert not (set(val["filename"]) & set(test["filename"]))
    assert not (set(train["md5"]) & set(test["md5"]))
    return data, clean, class_mapping, id_to_idx, train, val, test


def load_partition_arrays(frame: pd.DataFrame, img_dir: str) -> tuple[np.ndarray, np.ndarray]:
    """Load RGB uint8 images (N, 64, 64, 3) and int32 labels."""
    X = np.empty((len(frame), IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
    for i, fname in enumerate(frame["filename"]):
        with Image.open(os.path.join(img_dir, fname)) as im:
            X[i] = np.asarray(im.convert("RGB"))
    y = frame["label_idx"].values.astype("int32")
    return X, y


def top_k_accuracy(probs: np.ndarray, y: np.ndarray, k: int = 5) -> float:
    return float((np.argsort(probs, axis=1)[:, -k:] == y[:, None]).any(axis=1).mean())


def evaluate_probs(probs: np.ndarray, y: np.ndarray, unflagged: np.ndarray) -> dict:
    pred = probs.argmax(axis=1)
    return {
        "accuracy": float((pred == y).mean()),
        "macro_f1": float(f1_score(y, pred, average="macro")),
        "top5": top_k_accuracy(probs, y, k=5),
        "acc_unflagged": float((pred[unflagged] == y[unflagged]).mean()),
        "f1_unflagged": float(f1_score(y[unflagged], pred[unflagged], average="macro")),
    }


def full_test_metrics(
    probs: np.ndarray,
    y: np.ndarray,
    unflagged: np.ndarray,
    deg_masks: dict[str, np.ndarray],
) -> dict:
    pred = probs.argmax(axis=1)
    row = {
        "accuracy": float((pred == y).mean()),
        "macro_f1": float(f1_score(y, pred, average="macro")),
        "balanced_acc": float(balanced_accuracy_score(y, pred)),
        "weighted_f1": float(f1_score(y, pred, average="weighted")),
        "top5": top_k_accuracy(probs, y, k=5),
        "acc_unflagged": float((pred[unflagged] == y[unflagged]).mean()),
        "f1_unflagged": float(f1_score(y[unflagged], pred[unflagged], average="macro")),
    }
    for d, mask in deg_masks.items():
        row[f"acc_{d}"] = float((pred[mask] == y[mask]).mean())
    return row


def balanced_class_weights(y: np.ndarray, num_classes: int = NUM_CLASSES) -> dict[int, float]:
    w = compute_class_weight("balanced", classes=np.arange(num_classes), y=y)
    return {int(i): float(val) for i, val in enumerate(w)}
