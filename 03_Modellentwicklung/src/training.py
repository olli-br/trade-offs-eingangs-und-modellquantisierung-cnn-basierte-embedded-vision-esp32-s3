# =============================================================================
# Bachelorarbeit | Embedded Vision auf dem ESP32-S3
# =============================================================================
#
# Arbeit:
#   Systematische Analyse der Trade-offs zwischen Eingangs- und
#   Modellquantisierung in einer CNN-basierten Embedded-Vision-Pipeline
#   auf einem ESP32-S3-Mikrocontroller
#
# Teilbereich:
#   Modellentwicklung
#
# Projektpfad:
#   03_Modellentwicklung/src/training.py
#
# Autor:    Oliver Braun
# GitHub:   https://github.com/olli-br
# Webseite: http://olli-br.de
# Jahr:     2026
#
# Copyright (c) 2026 Oliver Braun
# SPDX-License-Identifier: MIT
# Lizenztext: LICENSE im Hauptordner des Repositorys
# =============================================================================



from __future__ import annotations
import hashlib
import os
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
import numpy as np
import tensorflow as tf
from sklearn.metrics import f1_score
from .dataset import state_to_labels
from .preprocess import real_input_from_u8, split_image_u8
from .modeling import (
    build_grayscale_mobilenetv2,
    compile_model,
    set_finetune,
    set_head_only,
    verify_gray_projection,
)
from .utils import ensure_dir, json_dump, save_keras_model_atomic

def build_arrays(df, bit_depth, split, cfg):
    subset = df[df.split == split].sort_values("image_id").reset_index(drop=True)
    original_x, original_y, augmented_x, augmented_y = [], [], [], []
    seed = int(cfg["experiment"]["seed"])
    augmentation_cfg = cfg["augmentation"]
    for row in subset.itertuples(index=False):
        original = split_image_u8(row, bit_depth, split, seed, augmentation_cfg)
        labels = state_to_labels(row.state)
        original_x.append(real_input_from_u8(original)[..., None])
        original_y.append(labels)
        if split == "training":
            augmented = split_image_u8(
                row, bit_depth, split, seed, augmentation_cfg,
                training_view="augmented",
            )
            augmented_x.append(real_input_from_u8(augmented)[..., None])
            augmented_y.append(labels.copy())
    if split == "training":
        xs = original_x + augmented_x
        ys = original_y + augmented_y
    else:
        xs, ys = original_x, original_y
    return (
        np.stack(xs).astype(np.float32),
        np.stack(ys).astype(np.float32),
        subset,
    )

def make_tf_dataset(x, y, batch_size, shuffle, seed, reshuffle_each_epoch=True):
    dataset = tf.data.Dataset.from_tensor_slices((x, y))
    if shuffle:
        dataset = dataset.shuffle(
            len(x),
            seed=seed,
            reshuffle_each_iteration=bool(reshuffle_each_epoch),
        )
    return dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)

def shuffle_fingerprint(n_samples, seed, reshuffle_each_epoch=True, epochs=2):
    order = tf.data.Dataset.range(int(n_samples)).shuffle(
        int(n_samples), seed=seed, reshuffle_each_iteration=bool(reshuffle_each_epoch)
    )
    sequence = np.concatenate([
        np.fromiter(order.as_numpy_iterator(), dtype=np.int64) for _ in range(int(epochs))
    ])
    return hashlib.sha256(sequence.tobytes()).hexdigest()[:16]

def _input_shape(cfg):
    return (
        int(cfg["input"]["height"]),
        int(cfg["input"]["width"]),
        int(cfg["input"]["channels"]),
    )

def _new_model(cfg, seed):
    if cfg["model"]["backbone"] != "MobileNetV2":
        raise ValueError("Der eingefrorene Hauptversuch erwartet MobileNetV2")
    return build_grayscale_mobilenetv2(
        float(cfg["model"]["alpha"]),
        float(cfg["model"]["dropout"]),
        seed,
        input_shape=_input_shape(cfg),
        imagenet_weights=bool(cfg["model"]["imagenet_weights"]),
    )

def create_initial_weights(cfg, run_dir):
    seed = int(cfg["experiment"]["seed"])
    model, gray, rgb = _new_model(cfg, seed)
    check = verify_gray_projection(gray, rgb, seed + 1)
    if check["max_abs_diff"] > 1e-4:
        raise RuntimeError(f"Grauprojektion fehlgeschlagen: {check}")
    path = run_dir / "initial_grayscale_mobilenetv2.weights.h5"
    save_keras_model_atomic(model, path, weights_only=True)
    json_dump(check, run_dir / "gray_projection_check.json")
    return path

def _history_to_dict(history):
    return {key: [float(v) for v in values] for key, values in history.history.items()}

def history_epoch_report(history):
    values = np.asarray(history.get("val_loss", []), dtype=np.float64)
    if values.ndim != 1 or len(values) == 0 or not np.isfinite(values).all():
        raise ValueError("Training besitzt keinen gueltigen val_loss-Verlauf")
    if any(len(series) != len(values) for series in history.values()):
        raise ValueError("Inkonsistente Epochenzahl im Trainingsverlauf")
    return {
        "epochs_run": int(len(values)),
        "min_val_loss_epoch": int(np.argmin(values) + 1),
        "min_val_loss": float(np.min(values)),
    }

def expected_optimizer_steps(n_samples, batch_size, epochs):
    if int(n_samples) <= 0 or int(batch_size) <= 0 or int(epochs) <= 0:
        raise ValueError("Ungueltiges Trainingsbudget")
    return ((int(n_samples) + int(batch_size) - 1) // int(batch_size)) * int(epochs)

def train_fp32_for_bitdepth(df, bit_depth, cfg, run_dir, init_weights):
    output_name = f"{bit_depth}bit" if isinstance(bit_depth, int) else str(bit_depth)
    out = ensure_dir(run_dir / output_name)
    training_cfg = cfg["training"]
    seed = int(cfg["experiment"]["seed"])
    x_train, y_train, _ = build_arrays(df, bit_depth, "training", cfg)
    x_val, y_val, _ = build_arrays(df, bit_depth, "validation", cfg)
    model, _, _ = _new_model(cfg, seed)
    model.load_weights(init_weights)
    set_head_only(model)
    compile_model(model, float(training_cfg["learning_rate_head"]))
    reshuffle = bool(training_cfg.get("reshuffle_each_epoch", True))
    tf.keras.utils.set_random_seed(seed + 110)
    train_ds = make_tf_dataset(
        x_train, y_train, int(training_cfg["batch_size"]), True, seed, reshuffle,
    )
    fingerprint_head = shuffle_fingerprint(len(x_train), seed, reshuffle)
    val_ds = make_tf_dataset(
        x_val, y_val, int(training_cfg["batch_size"]), False, seed, False,
    )
    history_stage1 = model.fit(
        train_ds, validation_data=val_ds,
        epochs=int(training_cfg["head_epochs"]), verbose=2,
    )
    stage1_steps = expected_optimizer_steps(len(x_train), training_cfg["batch_size"], training_cfg["head_epochs"])
    if int(model.optimizer.iterations.numpy()) != stage1_steps:
        raise RuntimeError("FP32-Kopftraining: tatsaechliche Optimizer-Updates ungleich Soll")
    stage1_val_loss = float(model.evaluate(val_ds, verbose=0)[0])
    set_finetune(model, str(training_cfg["fine_tune_from_layer"]))
    compile_model(model, float(training_cfg["learning_rate_finetune"]))
    tf.keras.utils.set_random_seed(seed + 120)
    train_ds = make_tf_dataset(
        x_train, y_train, int(training_cfg["batch_size"]), True, seed, reshuffle,
    )
    fingerprint_finetune = shuffle_fingerprint(len(x_train), seed, reshuffle)
    history_stage2 = model.fit(
        train_ds, validation_data=val_ds,
        epochs=int(training_cfg["finetune_epochs"]), verbose=2,
    )
    stage2_steps = expected_optimizer_steps(len(x_train), training_cfg["batch_size"], training_cfg["finetune_epochs"])
    if int(model.optimizer.iterations.numpy()) != stage2_steps:
        raise RuntimeError("FP32-Fine-Tuning: tatsaechliche Optimizer-Updates ungleich Soll")
    stage2_val_loss = float(model.evaluate(val_ds, verbose=0)[0])

    if (len(history_stage1.history["loss"]) != int(training_cfg["head_epochs"]) or
            len(history_stage2.history["loss"]) != int(training_cfg["finetune_epochs"])):
        raise RuntimeError("FP32-Training verletzte das fixe Epochenbudget")
    base_path = out / "fp32_base.keras"
    save_keras_model_atomic(model, base_path)
    val_prob = model.predict(
        x_val,
        batch_size=int(training_cfg["batch_size"]),
        verbose=0,
    )
    val_macro_f1 = float(
        f1_score(
            y_val.astype(int),
            (val_prob >= float(cfg["experiment"]["threshold"])).astype(int),
            average="macro",
            zero_division=0,
        )
    )
    summary = {
        "bit_depth": int(bit_depth) if isinstance(bit_depth, int) else 4,
        "input_variant": output_name,
        "training_samples": len(x_train),
        "original_training_samples": len(x_train) // 2,
        "augmented_training_samples": len(x_train) // 2,
        "validation_samples": len(x_val),
        "stage1_val_loss": stage1_val_loss,
        "stage2_val_loss": stage2_val_loss,
        "head_optimizer_steps": stage1_steps,
        "finetune_optimizer_steps": stage2_steps,
        "base_val_macro_f1_keras": val_macro_f1,
        "shuffle_fingerprint_head": fingerprint_head,
        "shuffle_fingerprint_finetune": fingerprint_finetune,
        "history_stage1": _history_to_dict(history_stage1),
        "history_stage2": _history_to_dict(history_stage2),
    }
    json_dump(summary, out / "training_history.json")
    return base_path, summary