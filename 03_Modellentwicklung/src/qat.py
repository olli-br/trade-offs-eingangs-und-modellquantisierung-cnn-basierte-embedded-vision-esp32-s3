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
#   03_Modellentwicklung/src/qat.py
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
import os
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
import tempfile
from pathlib import Path
import numpy as np
import tensorflow as tf
import tensorflow_model_optimization as tfmot
from . import eingang
from .dataset import load_variant_u8, select_representative_320
from .modeling import build_grayscale_mobilenetv2, compile_model
from .preprocess import real_input_from_u8
from .training import (build_arrays, expected_optimizer_steps, make_tf_dataset,
                       shuffle_fingerprint)
from .utils import json_dump

FINAL_PHASE_MODES = ("FP32", "QAT")
INPUT_RANGE_MIN = -1.0
INPUT_RANGE_MAX = 127.0 / 128.0

def _flatten_nested_mobilenet_model(model: tf.keras.Model, seed: int) -> tf.keras.Model:
    nested_models = [layer for layer in model.layers if isinstance(layer, tf.keras.Model)]
    if not nested_models:
        flat = model
    else:
        if len(nested_models) != 1:
            raise ValueError(f"Unerwartete Zahl verschachtelter Modelle: {len(nested_models)}")
        backbone = nested_models[0]
        for layer in backbone.layers:
            if isinstance(layer, tf.keras.layers.BatchNormalization):
                layer.trainable = False
        old_dropout = model.get_layer("dropout")
        old_dense = model.get_layer("presence")
        x = backbone.output
        x = tf.keras.layers.GlobalAveragePooling2D(name="global_average_pool")(x)
        x = tf.keras.layers.Dropout(
            float(old_dropout.rate),
            seed=seed,
            name="dropout",
        )(x)
        new_dense = tf.keras.layers.Dense(3, activation="sigmoid", name="presence")
        y = new_dense(x)
        flat = tf.keras.Model(
            inputs=backbone.input,
            outputs=y,
            name="mobilenetv2_gray_multilabel_flat_qat_source",
        )
        new_dense.set_weights(old_dense.get_weights())
    remaining_nested = [
        layer.name for layer in flat.layers if isinstance(layer, tf.keras.Model) and layer is not flat
    ]
    if remaining_nested:
        raise RuntimeError(
            "QAT-Flattening fehlgeschlagen; verschachtelte Modelle verbleiben: "
            + ", ".join(remaining_nested)
        )
    return flat

def _set_qat_trainability(model, from_name):
    seen_boundary = False
    boundary_found = False
    head_layers = {"global_average_pool", "dropout", "presence"}
    plan = {}
    for layer in model.layers:
        if layer.name == from_name:
            seen_boundary = True
            boundary_found = True
        if layer.name in head_layers:
            trainable = True
        elif isinstance(layer, (tf.keras.layers.InputLayer, tf.keras.layers.BatchNormalization)):
            trainable = False
        else:
            trainable = bool(seen_boundary)
        layer.trainable = trainable
        plan[layer.name] = trainable
    if not boundary_found:
        raise ValueError(f"QAT-Fine-Tune-Layer fehlt: {from_name}")
    return plan

def _apply_and_verify_quantized_trainability(qmodel, plan, weighted_source_layers):
    rows = []
    unexpected = []
    matched = set()
    for layer in qmodel.layers:
        inner = getattr(layer, "layer", None)
        source_name = inner.name if inner is not None else layer.name
        if source_name not in plan:
            if layer.trainable_weights:
                raise RuntimeError(
                    f"Unkontrollierte trainierbare QAT-Schicht: {layer.name} ({source_name})"
                )
            rows.append(
                {
                    "quantized_layer": layer.name,
                    "source_layer": source_name,
                    "expected_trainable": None,
                    "actual_trainable": bool(layer.trainable),
                }
            )
            continue
        matched.add(source_name)
        expected = bool(plan[source_name])
        layer.trainable = expected
        if inner is not None:
            inner.trainable = expected
        actual = bool(layer.trainable)
        if actual != expected:
            unexpected.append((layer.name, source_name, expected, actual))
        rows.append(
            {
                "quantized_layer": layer.name,
                "source_layer": source_name,
                "expected_trainable": expected,
                "actual_trainable": actual,
            }
        )
    if unexpected:
        raise RuntimeError(f"QAT-Trainierbarkeit weicht vom Freeze-Plan ab: {unexpected}")
    missing_weighted = sorted(set(weighted_source_layers) - matched)
    if missing_weighted:
        raise RuntimeError(
            "QAT: FP32-Gewichtsschichten nicht kontrollierbar zugeordnet: "
            + ", ".join(missing_weighted)
        )
    return rows

def _pin_input_quantizer_range(qmodel):
    layers = [layer for layer in qmodel.layers if type(layer).__name__ == "QuantizeLayer"]
    if len(layers) != 1:
        raise RuntimeError(f"QAT: genau ein Eingangs-QuantizeLayer erwartet, gefunden: {len(layers)}")
    def short(weight):
        return weight.name.split("/")[-1].split(":")[0]
    minimum = [w for w in layers[0].weights if short(w).endswith("_min")]
    maximum = [w for w in layers[0].weights if short(w).endswith("_max")]
    if len(minimum) != 1 or len(maximum) != 1:
        raise RuntimeError("QAT: Eingangs-Quantisierungsbereich nicht eindeutig: "
                           + ", ".join(w.name for w in layers[0].weights))
    minimum[0].assign(INPUT_RANGE_MIN)
    maximum[0].assign(INPUT_RANGE_MAX)
    return minimum[0], maximum[0]

ACTIVATION_RANGE_SUFFIXES = ("pre_activation_min", "post_activation_min", "output_min")

def _short_name(weight):
    return weight.name.split("/")[-1].split(":")[0]

def _activation_range_variables(qmodel):
    pairs = {}
    for layer in qmodel.layers:
        for weight in layer.weights:
            name = _short_name(weight)
            for suffix in ACTIVATION_RANGE_SUFFIXES:
                if name.endswith(suffix):
                    pairs.setdefault((layer.name, name[: -len("_min")]), {})["min"] = weight
                elif name.endswith(suffix.replace("_min", "_max")):
                    pairs.setdefault((layer.name, name[: -len("_max")]), {})["max"] = weight
    incomplete = [k for k, v in pairs.items() if set(v) != {"min", "max"}]
    if incomplete:
        raise RuntimeError(f"QAT: Aktivierungsbereiche unvollständig: {incomplete[:5]}")
    return pairs

def _initialize_activation_ranges(qmodel, x_calibration, batch_size=32):
    from tensorflow_model_optimization.python.core.quantization.keras import quantizers as tfmot_quantizers
    observed_ranges = {}
    @tf.autograph.experimental.do_not_convert
    def record_activation_range(self, inputs, training, weights, **kwargs):
        if not tf.executing_eagerly():
            raise RuntimeError("QAT-Bereichsinitialisierung erwartet eine eager Ausführung")
        range_key = weights["min_var"].ref()
        lo = float(tf.reduce_min(inputs).numpy())
        hi = float(tf.reduce_max(inputs).numpy())
        previous = observed_ranges.get(range_key)
        observed_ranges[range_key] = (weights["min_var"], weights["max_var"],
                                      lo if previous is None else min(previous[2], lo),
                                      hi if previous is None else max(previous[3], hi))
        return inputs

    @tf.autograph.experimental.do_not_convert
    def pass_float_weights(self, inputs, training, weights, **kwargs):
        return tf.identity(inputs)

    original_activation_call = tfmot_quantizers.MovingAverageQuantizer.__call__
    original_weight_call = tfmot_quantizers.LastValueQuantizer.__call__
    tfmot_quantizers.MovingAverageQuantizer.__call__ = record_activation_range
    tfmot_quantizers.LastValueQuantizer.__call__ = pass_float_weights
    try:
        for start in range(0, len(x_calibration), batch_size):
            qmodel(x_calibration[start:start + batch_size], training=False)
    finally:
        tfmot_quantizers.MovingAverageQuantizer.__call__ = original_activation_call
        tfmot_quantizers.LastValueQuantizer.__call__ = original_weight_call

    expected_vars = _activation_range_variables(qmodel)
    expected_refs = {v["min"].ref() for v in expected_vars.values()}
    if not observed_ranges or set(observed_ranges) != expected_refs:
        raise RuntimeError(f"QAT-Bereichsinitialisierung unvollständig: {len(observed_ranges)} gemessen, "
                           f"{len(expected_refs)} Aktivierungsquantisierer im Modell")
    degenerate, widths = 0, []
    for min_var, max_var, lo, hi in observed_ranges.values():
        if min_var.shape.rank != 0 or max_var.shape.rank != 0:
            raise RuntimeError("QAT-Bereichsinitialisierung: nur Bereiche je Tensor erwartet")
        lo, hi = min(lo, 0.0), max(hi, 0.0)
        if not (np.isfinite(lo) and np.isfinite(hi)):
            raise RuntimeError("QAT-Bereichsinitialisierung: nicht-endlicher Bereich")
        if hi - lo < 1e-6:
            hi, degenerate = lo + 1e-3, degenerate + 1
        min_var.assign(lo)
        max_var.assign(hi)
        widths.append(hi - lo)
    return {"method": "calibration_minmax", "images": int(len(x_calibration)),
            "quantizers": len(observed_ranges), "degenerate_ranges": degenerate,
            "range_width_min": float(min(widths)), "range_width_max": float(max(widths))}

def qat_calibration_inputs(df, bit_depth, cfg):
    quant = cfg["quantization"]
    selection = select_representative_320(df, int(quant["calibration_selection_seed"]),
                                          int(quant["representative_images_total"]))
    images = [real_input_from_u8(load_variant_u8(row, bit_depth))[..., None]
              for row in selection.itertuples(index=False)]
    x = np.stack(images).astype(np.float32)
    if x.shape != (int(quant["representative_images_total"]), *eingang.form_hwc()) or not np.isfinite(x).all():
        raise RuntimeError(f"QAT-Kalibrierbilder unvollständig: {x.shape}")
    return x

def check_qat_calibration_inputs(df, cfg, bit_depths=(8, "4bit_round", "4bit_cut")):
    if str(cfg["quantization"].get("qat_activation_range_init", "none")) != "calibration_minmax":
        return {"method": "none"}
    return {"method": "calibration_minmax",
            "images": {str(b): int(len(qat_calibration_inputs(df, b, cfg))) for b in bit_depths}}

def _check_pinned_range(min_var, max_var):
    observed = (float(min_var.numpy()), float(max_var.numpy()))
    if observed != (INPUT_RANGE_MIN, INPUT_RANGE_MAX):
        raise RuntimeError(f"QAT: Eingangsbereich veraendert: {observed}")

def run_final_phase(base_path, df, bit_depth, cfg, mode, out_dir):
    if mode not in FINAL_PHASE_MODES:
        raise ValueError(f"Unbekannte Abschlussphase: {mode}")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seed = int(cfg["experiment"]["seed"])
    training = cfg["training"]
    batch_size = int(training["batch_size"])
    epochs = int(training["final_epochs"])
    learning_rate = float(training["learning_rate_finetune"])
    reshuffle = bool(training.get("reshuffle_each_epoch", True))
    base = tf.keras.models.load_model(base_path, compile=False)
    flat = _flatten_nested_mobilenet_model(base, seed)
    x_train, y_train, _ = build_arrays(df, bit_depth, "training", cfg)
    x_val, y_val, _ = build_arrays(df, bit_depth, "validation", cfg)
    base_out = base.predict(x_val, batch_size=batch_size, verbose=0)
    flat_out = flat.predict(x_val, batch_size=batch_size, verbose=0)
    difference = np.abs(base_out - flat_out)
    tolerance = float(cfg.get("verification", {}).get("qat_flatten_max_abs_diff", 1e-5))
    threshold = float(cfg["experiment"]["threshold"])
    disagreements = int(((base_out >= threshold) != (flat_out >= threshold)).sum())
    flatten_check = {
        "max_abs_diff": float(difference.max()), "mean_abs_diff": float(difference.mean()),
        "tolerance": tolerance, "decision_disagreement_count": disagreements,
        "passed": bool(float(difference.max()) <= tolerance and disagreements == 0),
    }
    if not flatten_check["passed"]:
        raise RuntimeError(f"Abflachung nicht funktional aequivalent: {flatten_check}")
    del base
    plan = _set_qat_trainability(flat, str(training["fine_tune_from_layer"]))
    pinned = None
    range_init = None
    if mode == "QAT":
        range_init = {"method": "none"}
        weighted_source_layers = {layer.name for layer in flat.layers if layer.trainable_weights}
        model = tfmot.quantization.keras.quantize_model(flat)
        pinned = _pin_input_quantizer_range(model)
        _apply_and_verify_quantized_trainability(model, plan, weighted_source_layers)
        range_init_method = str(cfg["quantization"].get("qat_activation_range_init", "none"))
        if range_init_method == "calibration_minmax":
            range_init = _initialize_activation_ranges(model, qat_calibration_inputs(df, bit_depth, cfg), batch_size)
            _check_pinned_range(*pinned)
        elif range_init_method != "none":
            raise ValueError(f"Unbekannte QAT-Bereichsinitialisierung: {range_init_method}")
    else:
        model = flat
    compile_model(model, learning_rate)
    tf.keras.utils.set_random_seed(seed + 130)
    train_ds = make_tf_dataset(x_train, y_train, batch_size, True, seed, reshuffle)
    fingerprint = shuffle_fingerprint(len(x_train), seed, reshuffle)
    val_ds = make_tf_dataset(x_val, y_val, batch_size, False, seed, False)
    history = model.fit(train_ds, validation_data=val_ds, epochs=epochs, verbose=2)
    history = {key: [float(v) for v in values] for key, values in history.history.items()}
    if len(history["loss"]) != epochs:
        raise RuntimeError(f"{mode}-Abschlussphase verletzte das fixe Epochenbudget")
    steps = expected_optimizer_steps(len(x_train), batch_size, epochs)
    if int(model.optimizer.iterations.numpy()) != steps:
        raise RuntimeError(f"{mode}-Abschlussphase: Optimizer-Updates ungleich Soll")
    if not all(np.isfinite(weight.numpy()).all() for weight in model.weights):
        raise RuntimeError(f"{mode}-Abschlussphase: nicht-endliche Gewichte")
    if pinned is not None:
        _check_pinned_range(*pinned)
    protocol = {
        "mode": mode, "epochs": epochs, "optimizer_steps": steps,
        "learning_rate": learning_rate, "batch_size": batch_size,
        "fine_tune_from_layer": str(training["fine_tune_from_layer"]),
        "trainable_layers": {name: bool(value) for name, value in plan.items()},
        "shuffle_fingerprint": fingerprint, "flatten_check": flatten_check,
        "input_range_pinned": pinned is not None,
        "activation_range_init": range_init,
    }
    json_dump(history, out_dir / f"{mode.lower()}_final_history.json")
    json_dump(protocol, out_dir / f"{mode.lower()}_final_protocol.json")
    return model, history, protocol

def verify_final_phase_pair(fp32_protocol, qat_protocol):
    for key in ("epochs", "optimizer_steps", "learning_rate", "batch_size",
                "fine_tune_from_layer", "trainable_layers", "shuffle_fingerprint"):
        if fp32_protocol[key] != qat_protocol[key]:
            raise RuntimeError(f"FP32-/QAT-Abschlussphase unterscheiden sich in {key}")
    if not qat_protocol["input_range_pinned"]:
        raise RuntimeError("QAT-Eingangsbereich wurde nicht festgelegt")
    init = qat_protocol.get("activation_range_init") or {}
    if init.get("method") not in ("none", "calibration_minmax"):
        raise RuntimeError("QAT-Protokoll: Bereichsinitialisierung fehlt")
    if init["method"] == "calibration_minmax" and int(init.get("quantizers", 0)) <= 0:
        raise RuntimeError("QAT-Aktivierungsbereiche wurden nicht initialisiert")
    return True

def verify_qat_toolchain(cfg):
    from .tflite_tools import check_exact_input_quantization, inspect_tflite_model
    model, _, _ = build_grayscale_mobilenetv2(
        float(cfg["model"]["alpha"]), float(cfg["model"]["dropout"]), 1,
        imagenet_weights=bool(cfg["model"]["imagenet_weights"]),
    )
    flat = _flatten_nested_mobilenet_model(model, 1)
    _set_qat_trainability(flat, str(cfg["training"]["fine_tune_from_layer"]))
    qmodel = tfmot.quantization.keras.quantize_model(flat)
    pinned = _pin_input_quantizer_range(qmodel)
    rng = np.random.default_rng(0)
    x = rng.uniform(-0.5, 0.5, (32, *eingang.form_hwc())).astype(np.float32)
    y = (rng.random((32, 3)) > 0.5).astype(np.float32)
    range_init = None
    if str(cfg["quantization"].get("qat_activation_range_init", "none")) == "calibration_minmax":
        before = {k: (float(v["min"].numpy()), float(v["max"].numpy()))
                  for k, v in _activation_range_variables(qmodel).items()}
        range_init = _initialize_activation_ranges(qmodel, x, 16)
        after = {k: (float(v["min"].numpy()), float(v["max"].numpy()))
                   for k, v in _activation_range_variables(qmodel).items()}
        unchanged = [k for k in before if before[k] == after[k]]
        if unchanged or any(lo > 0 or hi < 0 for lo, hi in after.values()):
            raise RuntimeError(f"QAT-Vorabprüfung: Bereichsinitialisierung wirkungslos/ungültig: {unchanged[:5]}")
        _check_pinned_range(*pinned)
    compile_model(qmodel, 1e-5)
    qmodel.fit(x, y, batch_size=32, epochs=1, verbose=0)
    _check_pinned_range(*pinned)
    converter = tf.lite.TFLiteConverter.from_keras_model(qmodel)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = lambda: ([sample[None]] for sample in x[:4])
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    path = Path(tempfile.mkdtemp()) / "qat_toolchain_check.tflite"
    path.write_bytes(converter.convert())
    inspection = inspect_tflite_model(path)
    if not inspection["integer_only_ok"]:
        raise RuntimeError(f"QAT-Vorabpruefung: Modell nicht integer-only: {inspection}")
    check_exact_input_quantization(inspection, "QAT-Vorabpruefung")
    path.unlink()
    del qmodel, flat, model
    tf.keras.backend.clear_session()
    return {"passed": True, "input_quantization": inspection["input_quantization"],
            "activation_range_init": range_init}