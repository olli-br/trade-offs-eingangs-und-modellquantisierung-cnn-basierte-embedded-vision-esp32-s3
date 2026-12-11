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
#   03_Modellentwicklung/src/tflite_tools.py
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
import re
from pathlib import Path
import numpy as np
import tensorflow as tf
from . import eingang
from .dataset import (STATE_ORDER, effective_bit_depth, load_variant_u8,
                      state_to_labels, quantize_4bit_cut_u8, pack_4bit_u8)
from .preprocess import real_input_from_u8
from .tflite_bias import find_saturated_biases, repair_saturated_biases
from .utils import atomic_write_bytes, savez_compressed_atomic

QAT_TFLITE_MAX_ACCURACY_DIFF_PP = 1.0
QAT_TFLITE_MAX_DECISION_DISAGREEMENT = 0.03

def _basic_artifact_meta(path):
    path = Path(path)
    return {
        "path": str(path),
        "bytes": int(path.stat().st_size),
        "kib": float(path.stat().st_size / 1024.0),
    }

def export_fp32_tflite(model, path):
    data = tf.lite.TFLiteConverter.from_keras_model(model).convert()
    atomic_write_bytes(data, path)
    return {**_basic_artifact_meta(path), **inspect_tflite_model(path)}

def _representative_dataset(df, bit_depth):
    for index, row in enumerate(df.itertuples(index=False)):
        image = load_variant_u8(row, bit_depth)
        if index == 0:
            image = image.copy()
            image[0, 0] = 0
            image[0, 1] = 255
        yield [real_input_from_u8(image)[None, ..., None].astype(np.float32)]

def input_codebook(model_input_quantization):
    scale, zero = model_input_quantization
    if scale <= 0:
        raise ValueError(f"Ungültige TFLite-Eingangsquantisierung: {(scale, zero)}")
    u8 = np.arange(256, dtype=np.uint8)
    normalized = real_input_from_u8(u8)
    encoded = np.clip(np.round(normalized / scale + zero), -128, 127).astype(np.int16)
    return {
        "distinct_codes": int(np.unique(encoded).size),
        "all_256_distinguishable": bool(np.unique(encoded).size == 256),
        "exact_u8_minus_128": bool(np.array_equal(encoded, np.arange(-128, 128))),
        "first_code": int(encoded[0]),
        "last_code": int(encoded[-1]),
    }

def _check_8bit_input_resolution(inspection, bit_depth, method):
    if bit_depth != 8:
        return
    codebook = inspection["input_codebook_8bit"]
    distinct = codebook["distinct_codes"]
    if distinct != 256:
        raise RuntimeError(
            f"{method}: Eingabecodebuch ist nicht bijektiv: {distinct}/256 Codes. "
            f"TFLite-Eingangsquantisierung={inspection['input_quantization']}. "
            "Der Lauf wird verworfen, statt 8-Bit-Verluste stillschweigend zu tolerieren."
        )

def check_exact_input_quantization(inspection, method):
    scale, zero = inspection["input_quantization"]
    if abs(float(scale) - 1.0 / 128.0) > 1e-9 or int(round(float(zero))) != 0:
        raise RuntimeError(
            f"{method}: INT8-Eingangsquantisierung {inspection['input_quantization']} "
            "statt (1/128, 0)"
        )

def verify_model_signature(inp, out):
    expected_in = eingang.form_tensor()
    expected_out = (1, 3)
    got_in = tuple(int(v) for v in inp['shape'])
    got_out = tuple(int(v) for v in out['shape'])
    if got_in != expected_in or got_out != expected_out:
        raise RuntimeError(
            f'TFLite-Schnittstelle ungueltig: {got_in} -> {got_out}; '
            f'erwartet {expected_in} -> {expected_out}'
        )
    if inp['dtype'] != out['dtype'] or inp['dtype'] not in (np.int8, np.float32):
        raise RuntimeError(
            f'TFLite-Ein-/Ausgabetypen ungueltig: {inp["dtype"]} -> {out["dtype"]}'
        )
    if inp['dtype'] == np.int8:
        for detail in (inp, out):
            scale, zero = detail['quantization']
            if (not np.isfinite(scale) or scale <= 0 or not -128 <= zero <= 127):
                raise RuntimeError(f'INT8-TFLite-Quantisierungsparameter ungueltig: {(scale, zero)}')
    return True

def inspect_tflite_model(path):
    interpreter = tf.lite.Interpreter(model_path=str(path))
    interpreter.allocate_tensors()
    inp = interpreter.get_input_details()[0]
    out = interpreter.get_output_details()[0]
    verify_model_signature(inp, out)
    float_tensors = [
        detail["name"]
        for detail in interpreter.get_tensor_details()
        if detail["dtype"] in (np.float16, np.float32, np.float64)
    ]
    runtime_operators = []
    if hasattr(interpreter, "_get_ops_details"):
        runtime_operators = [
            str(detail.get("op_name", "UNKNOWN"))
            for detail in interpreter._get_ops_details()
        ]
    operators = [name for name in runtime_operators if name != "DELEGATE"]
    return {
        "input_dtype": str(inp["dtype"]),
        "output_dtype": str(out["dtype"]),
        "input_shape": [int(x) for x in inp["shape"]],
        "output_shape": [int(x) for x in out["shape"]],
        "float_tensor_count": len(float_tensors),
        "float_tensors": float_tensors[:20],
        "integer_only_ok": bool(
            inp["dtype"] == np.int8 and out["dtype"] == np.int8 and not float_tensors
        ),
        "input_quantization": tuple(float(x) for x in inp["quantization"]),
        "input_codebook_8bit": (
            input_codebook(inp["quantization"]) if inp["dtype"] == np.int8 else None
        ),
        "output_quantization": tuple(float(x) for x in out["quantization"]),
        "operators": operators,
        "operator_counts": {
            name: int(operators.count(name)) for name in sorted(set(operators))
        },
        "runtime_delegate_node_count": int(runtime_operators.count("DELEGATE")),
    }

def inspect_int8_model(path):
    return inspect_tflite_model(path)

def export_int8(model, representative_df, bit_depth, path):
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = lambda: _representative_dataset(
        representative_df, bit_depth
    )
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    data = converter.convert()
    saturated = find_saturated_biases(bytearray(data))
    if saturated:
        raise RuntimeError(f"PTQ-Export: gekappte int32-Bias-Werte: {saturated}")
    atomic_write_bytes(data, path)
    inspection = inspect_int8_model(path)
    if not inspection["integer_only_ok"]:
        raise RuntimeError(f"INT8-Prüfung fehlgeschlagen: {inspection}")
    _check_8bit_input_resolution(inspection, bit_depth, "PTQ")
    check_exact_input_quantization(inspection, "PTQ")
    return {**_basic_artifact_meta(path), **inspection}

_LAYER_PATTERN = re.compile(r"/(quant_[^/;]+)/(?:Conv2D|depthwise|MatMul)(?:[;:]|$)")
_BN_PATTERN = re.compile(r"/(quant_[^/;]+)/FusedBatchNormV3(?:[;:]|$)")

def _inner_layer(layer):
    return getattr(layer, "layer", layer)

def _values(variable):
    return np.asarray(tf.keras.backend.get_value(variable), dtype=np.float64)

def keras_folded_bias(model, item):
    match = _LAYER_PATTERN.search(item["weight_name"]) or _LAYER_PATTERN.search(item["output_name"])
    if match is None:
        raise RuntimeError(f"Bias-Korrektur: Keras-Schicht zu {item['weight_name']} nicht erkennbar")
    try:
        layer = _inner_layer(model.get_layer(match.group(1)))
    except ValueError as error:
        raise RuntimeError(f"Bias-Korrektur: Keras-Schicht {match.group(1)} fehlt im QAT-Modell") from error
    n = int(item["n_channels"])
    bias = _values(layer.bias) if getattr(layer, "use_bias", False) and layer.bias is not None else np.zeros(n)
    bn_match = _BN_PATTERN.search(item["output_name"])
    if bn_match is not None:
        try:
            bn = _inner_layer(model.get_layer(bn_match.group(1)))
        except ValueError as error:
            raise RuntimeError(f"Bias-Korrektur: Batch-Normalisierung {bn_match.group(1)} fehlt") from error
        gamma = _values(bn.gamma) if getattr(bn, "scale", True) else np.ones(n)
        beta = _values(bn.beta) if getattr(bn, "center", True) else np.zeros(n)
        mean, variance = _values(bn.moving_mean), _values(bn.moving_variance)
        bias = beta + gamma * (bias - mean) / np.sqrt(variance + float(bn.epsilon))
    if bias.shape != (n,):
        raise RuntimeError(f"Bias-Korrektur: {match.group(1)} hat {bias.shape[0]} statt {n} Kanäle")
    return bias

def export_qat_int8(model, representative_df, bit_depth, path):
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = lambda: _representative_dataset(
        representative_df, bit_depth
    )
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    data = bytearray(converter.convert())
    bias_repair = repair_saturated_biases(data, lambda item: keras_folded_bias(model, item))
    atomic_write_bytes(bytes(data), path)
    inspection = inspect_int8_model(path)
    if not inspection["integer_only_ok"]:
        raise RuntimeError(f"QAT-INT8-Prüfung fehlgeschlagen: {inspection}")
    _check_8bit_input_resolution(inspection, bit_depth, "QAT")
    check_exact_input_quantization(inspection, "QAT")
    return {**_basic_artifact_meta(path), **inspection, "bias_repair": bias_repair}

def keras_predict_df(model, df, bit_depth, batch_size=64):
    images = [real_input_from_u8(load_variant_u8(row, bit_depth))[..., None] for row in df.itertuples(index=False)]
    return np.asarray(model.predict(np.stack(images).astype(np.float32), batch_size=batch_size, verbose=0),
                      dtype=np.float64)

def verify_qat_tflite_consistency(keras_probs, tflite_probs, df, threshold):
    keras_probs = np.asarray(keras_probs, dtype=np.float64)
    tflite_probs = np.asarray(tflite_probs, dtype=np.float64)
    labels = np.stack([state_to_labels(state) for state in df["state"]]).astype(int)
    if keras_probs.shape != tflite_probs.shape or keras_probs.shape != labels.shape:
        raise RuntimeError(f"QAT-Prüfung: Formen verschieden {keras_probs.shape}/{tflite_probs.shape}/{labels.shape}")
    if not np.isfinite(keras_probs).all() or not np.isfinite(tflite_probs).all():
        raise RuntimeError("QAT-Prüfung: Ausgaben enthalten NaN oder Inf")
    keras_dec = keras_probs >= float(threshold)
    tflite_dec = tflite_probs >= float(threshold)
    keras_acc = float((keras_dec == labels).mean() * 100)
    tflite_acc = float((tflite_dec == labels).mean() * 100)
    disagreement = float((keras_dec != tflite_dec).mean())
    result = {
        "n_images": int(len(labels)),
        "keras_label_accuracy_percent": keras_acc,
        "tflite_label_accuracy_percent": tflite_acc,
        "accuracy_difference_pp": tflite_acc - keras_acc,
        "decision_disagreement_rate": disagreement,
        "decision_disagreement_count": int((keras_dec != tflite_dec).sum()),
        "mean_abs_probability_difference": float(np.abs(keras_probs - tflite_probs).mean()),
        "max_accuracy_difference_pp": QAT_TFLITE_MAX_ACCURACY_DIFF_PP,
        "max_decision_disagreement_rate": QAT_TFLITE_MAX_DECISION_DISAGREEMENT,
    }
    result["passed"] = bool(abs(result["accuracy_difference_pp"]) <= QAT_TFLITE_MAX_ACCURACY_DIFF_PP
                            and disagreement <= QAT_TFLITE_MAX_DECISION_DISAGREEMENT)
    if not result["passed"]:
        raise RuntimeError(f"QAT-Prüfung Keras gegen TFLite fehlgeschlagen: {result}")
    return result

def verify_ptq_qat_pair(ptq_meta, qat_meta, variant, bit_depth):
    expected_input_shape = list(eingang.form_tensor())
    expected_output_shape = [1, 3]
    mandatory_ops = {"CONV_2D", "DEPTHWISE_CONV_2D", "FULLY_CONNECTED", "LOGISTIC"}
    codebooks = {}
    quantizations = {}
    for method, meta in (("PTQ", ptq_meta), ("QAT", qat_meta)):
        label = f"{variant}/{method}"
        if not meta.get("integer_only_ok"):
            raise RuntimeError(f"{label}: INT8-Modell enthaelt Float-Tensoren oder falsche Ein-/Ausgaben")
        if (str(meta.get("input_dtype")) != str(np.int8)
                or str(meta.get("output_dtype")) != str(np.int8)):
            raise RuntimeError(f"{label}: Modell-Ein- und Ausgabe muessen int8 sein")
        if list(meta.get("input_shape", [])) != expected_input_shape:
            raise RuntimeError(f"{label}: falsche Eingabeform: {meta.get('input_shape')}")
        if list(meta.get("output_shape", [])) != expected_output_shape:
            raise RuntimeError(f"{label}: falsche Ausgabeform: {meta.get('output_shape')}")
        for tensor_name in ("input", "output"):
            quant = meta.get(f"{tensor_name}_quantization")
            if quant is None or len(quant) != 2:
                raise RuntimeError(f"{label}: {tensor_name}-Quantisierungsparameter fehlen")
            scale, zero = map(float, quant)
            if (not np.isfinite(scale) or scale <= 0 or not np.isfinite(zero)
                    or zero != round(zero) or not -128 <= zero <= 127):
                raise RuntimeError(f"{label}: ungueltige {tensor_name}-Quantisierung: {quant}")
            quantizations[f"{method}_{tensor_name}"] = [scale, int(zero)]
        ops = meta.get("operator_counts", {})
        if (not isinstance(ops, dict)
                or not mandatory_ops.issubset({name for name, n in ops.items() if int(n) > 0})):
            raise RuntimeError(f"{label}: benoetigte MobileNetV2-Operatoren fehlen: {ops}")
        invalid_ops = [name for name in ops if name.upper().startswith(("FLEX", "CUSTOM"))]
        if invalid_ops:
            raise RuntimeError(f"{label}: unzulaessige Custom-/Flex-Operatoren: {invalid_ops}")
        scale, zero = quantizations[f"{method}_input"]
        if bit_depth == 8:
            u8 = np.arange(256, dtype=np.uint8)
        elif bit_depth in ('4bit_cut', '4bit_cut_dithered'):
            u8 = quantize_4bit_cut_u8(np.arange(16, dtype=np.uint8) * 16)
        else:
            u8 = np.arange(16, dtype=np.uint8) * 17
        encoded = np.clip(np.round(real_input_from_u8(u8) / scale + zero), -128, 127)
        distinct = int(np.unique(encoded).size)
        minimum = 256 if bit_depth == 8 else 16
        if distinct < minimum:
            raise RuntimeError(
                f"{label}: {distinct}/{len(u8)} moegliche Eingabestufen nach "
                f"TFLite-Eingangsquantisierung; erwartet mindestens {minimum}"
            )
        codebooks[method] = distinct
    return {
        "passed": True,
        "input_shape": expected_input_shape,
        "output_shape": expected_output_shape,
        "input_levels_checked": 256 if bit_depth == 8 else 16,
        "distinct_input_codes_ptq": codebooks["PTQ"],
        "distinct_input_codes_qat": codebooks["QAT"],
        "ptq_and_qat_input_quantization_equal": (
            quantizations["PTQ_input"] == quantizations["QAT_input"]
        ),
        "operator_counts_equal": (
            ptq_meta["operator_counts"] == qat_meta["operator_counts"]
        ),
        "note": "Unterschiedliche gueltige Skalierungsfaktoren und Operatoranzahlen sind kein Vergleichsfehler.",
    }

class TFLiteRunner:
    def __init__(self, path, reference_kernels=False):
        kwargs = {"model_path": str(path)}
        if reference_kernels:
            try:
                kwargs["experimental_op_resolver_type"] = (
                    tf.lite.experimental.OpResolverType.BUILTIN_REF
                )
            except AttributeError as exc:
                raise RuntimeError("TensorFlow bietet keine BUILTIN_REF-Kernel") from exc
        self.interpreter = tf.lite.Interpreter(**kwargs)
        self.reference_kernels = bool(reference_kernels)
        self.interpreter.allocate_tensors()
        self.inp = self.interpreter.get_input_details()[0]
        self.out = self.interpreter.get_output_details()[0]
        verify_model_signature(self.inp, self.out)

    def prepare_input(self, x):
        x = np.asarray(x, dtype=np.float32)
        if x.shape != eingang.form_hw() or not np.isfinite(x).all():
            raise ValueError(f'Inferenz erwartet endliches normiertes {eingang.text()}-Bild; erhalten {x.shape}')
        x = x[None, ..., None]
        if self.inp["dtype"] == np.int8:
            scale, zero_point = self.inp["quantization"]
            if scale <= 0:
                raise RuntimeError(f"Ungültige Eingangsquantisierung: {self.inp['quantization']}")
            x = np.clip(np.round(x / scale + zero_point), -128, 127).astype(np.int8)
        else:
            x = x.astype(self.inp["dtype"])
        return x

    def invoke_prepared(self, input_tensor):
        self.interpreter.set_tensor(self.inp["index"], input_tensor)
        self.interpreter.invoke()
        raw = self.interpreter.get_tensor(self.out["index"])[0]
        probabilities = raw

        if self.out["dtype"] == np.int8:
            scale, zero_point = self.out["quantization"]
            if scale <= 0:
                raise RuntimeError(f"Ungültige Ausgangsquantisierung: {self.out['quantization']}")
            probabilities = (raw.astype(np.float32) - zero_point) * scale
        probabilities = probabilities.astype(np.float32)
        if probabilities.shape != (3,) or not np.isfinite(probabilities).all():
            raise RuntimeError('TFLite-Inferenz ergab keine endlichen drei Klassenwahrscheinlichkeiten')
        return raw, probabilities

    def one(self, x):
        _, probabilities = self.invoke_prepared(self.prepare_input(x))
        return probabilities

    def predict_df(self, df, bit_depth):
        output = []
        for row in df.itertuples(index=False):
            image = load_variant_u8(row, bit_depth)
            output.append(self.one(real_input_from_u8(image)))
        return np.stack(output)

def _equivalence_subset(df, per_state):
    rows = []
    for state in STATE_ORDER:
        subset = df[df.state == state].sort_values("image_id").head(per_state)
        if len(subset) != per_state:
            raise ValueError(
                f"Für den Konvertierungscheck fehlen Bilder: {state}, "
                f"{len(subset)} statt {per_state}"
            )
        rows.append(subset)
    import pandas as pd

    return pd.concat(rows, ignore_index=True)

def verify_fp32_tflite_equivalence(
    keras_model,
    tflite_path,
    validation_df,
    bit_depth,
    per_state,
    tolerance,
    decision_threshold=None,
):
    subset = _equivalence_subset(validation_df, int(per_state))
    images = []
    for row in subset.itertuples(index=False):
        image = load_variant_u8(row, bit_depth)
        images.append(real_input_from_u8(image)[..., None])
    array = np.stack(images).astype(np.float32)
    keras_output = keras_model.predict(array, verbose=0)
    tflite_output = TFLiteRunner(tflite_path).predict_df(subset, bit_depth)
    if keras_output.shape != tflite_output.shape:
        raise RuntimeError(
            "Keras/FP32-TFLite-Ausgangsformen stimmen nicht überein: "
            f"{keras_output.shape} gegenüber {tflite_output.shape}"
        )
    if not np.isfinite(keras_output).all() or not np.isfinite(tflite_output).all():
        raise RuntimeError("Keras/FP32-TFLite-Ausgaben enthalten NaN oder Inf")
    difference = np.abs(keras_output - tflite_output)
    decision_disagreement_count = 0
    if decision_threshold is not None:
        decision_disagreement_count = int(
            np.count_nonzero(
                (keras_output >= float(decision_threshold))
                != (tflite_output >= float(decision_threshold))
            )
        )
    max_abs_diff = float(difference.max())
    result = {
        "bit_depth": effective_bit_depth(bit_depth),
        "n_images": int(len(subset)),
        "max_abs_diff": max_abs_diff,
        "mean_abs_diff": float(difference.mean()),
        "tolerance": float(tolerance),
        "decision_threshold": (
            None if decision_threshold is None else float(decision_threshold)
        ),
        "decision_disagreement_count": decision_disagreement_count,
        "passed": bool(
            max_abs_diff <= float(tolerance) and decision_disagreement_count == 0
        ),
        "image_ids": subset.image_id.tolist(),
    }
    if not result["passed"]:
        raise RuntimeError(f"Keras/FP32-TFLite-Äquivalenzprüfung fehlgeschlagen: {result}")
    return result

def write_golden_vectors(
    artifact_name,
    artifact_path,
    reference_df,
    bit_depth,
    per_state,
    output_path,
):
    subset = _equivalence_subset(reference_df, int(per_state))
    runner = TFLiteRunner(artifact_path, reference_kernels=True)
    input_images = []
    input_tensors = []
    output_tensors = []
    output_probabilities = []
    for row in subset.itertuples(index=False):
        image = load_variant_u8(row, bit_depth)
        real = real_input_from_u8(image)
        input_tensor = runner.prepare_input(real)
        raw_output, probabilities = runner.invoke_prepared(input_tensor)
        input_images.append(image)
        input_tensors.append(input_tensor[0])
        output_tensors.append(raw_output)
        output_probabilities.append(probabilities)
    extra = {}
    if effective_bit_depth(bit_depth) == 4:
        extra['input_packed_4bit'] = np.stack([
            np.frombuffer(pack_4bit_u8(im, bit_depth), dtype=np.uint8)
            for im in input_images])
    savez_compressed_atomic(
        output_path,
        **extra,
        artifact_name=np.asarray([artifact_name]),
        image_id=subset.image_id.to_numpy(dtype=str),
        state=subset.state.to_numpy(dtype=str),
        input_u8=np.stack(input_images),
        input_tensor=np.stack(input_tensors),
        output_tensor=np.stack(output_tensors),
        output_probability=np.stack(output_probabilities).astype(np.float32),
    )
    return {
        "artifact": artifact_name,
        "path": str(Path(output_path)),
        "reference_backend": "TFLite BUILTIN_REF (nicht gleich ESP-NN)",
        "n_vectors": int(len(subset)),
        "bit_depth": effective_bit_depth(bit_depth),
        "input_dtype": str(runner.inp["dtype"]),
        "output_dtype": str(runner.out["dtype"]),
        "input_quantization": tuple(float(x) for x in runner.inp["quantization"]),
        "output_quantization": tuple(float(x) for x in runner.out["quantization"]),
    }