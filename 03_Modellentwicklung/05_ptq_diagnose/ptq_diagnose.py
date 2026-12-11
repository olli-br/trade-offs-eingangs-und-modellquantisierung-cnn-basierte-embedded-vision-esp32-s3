#!/usr/bin/env python3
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
#   03_Modellentwicklung/05_ptq_diagnose/ptq_diagnose.py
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
import argparse
import gc
import hashlib
import json
import os
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import tensorflow as tf
from src.dataset import load_experiment_index, load_variant_u8, select_representative_320, state_to_labels
from aktivierungsdiagnose import run_activation_diagnosis
from src.metrics import CLASSES, evaluate_predictions, prediction_table
from src.pilot_protocol import validate_frozen
from src.preprocess import real_input_from_u8
from src.qat import run_final_phase
from src.tflite_bias import find_saturated_biases
from src.tflite_tools import TFLiteRunner, export_fp32_tflite, inspect_int8_model, keras_predict_df
from src.training import create_initial_weights, train_fp32_for_bitdepth
from src.utils import (assert_runtime_versions, ensure_dir, json_dump, load_config,
                       save_keras_model_atomic, set_global_determinism)

VARIANTS = ("4bit_round", "4bit_cut")
CALIBRATIONS = (
    ("320_mit_randpixeln", 320, True),
    ("320_ohne_randpixel", 320, False),
    ("640_mit_randpixeln", 640, True),
)

def arguments():
    parser = argparse.ArgumentParser(description="Gezielte PTQ-Diagnose auf einem Hauptseed, nur Validierung")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference-run", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20262027)
    return parser.parse_args()

def weights_hash(model):
    digest = hashlib.sha256()
    for variable in model.weights:
        values = np.asarray(variable.numpy())
        digest.update(str(variable.name).encode("utf-8"))
        digest.update(str(values.shape).encode("utf-8"))
        digest.update(values.tobytes())
    return digest.hexdigest()

def validation_scores(frame, probabilities, threshold):
    met = evaluate_predictions(frame, probabilities, threshold)
    record = {
        "n_images": met["n_images"],
        "macro_f1_pct": 100.0 * met["macro_f1"],
        "exact_match_pct": 100.0 * met["exact_match_accuracy_8_states"],
    }
    for cls in CLASSES:
        record[f"f1_{cls}_pct"] = 100.0 * met["class_f1"][cls]
        record[f"precision_{cls}_pct"] = 100.0 * met["class_precision"][cls]
        record[f"recall_{cls}_pct"] = 100.0 * met["class_recall"][cls]
        record[f"fp_{cls}"] = met["class_confusion"][cls]["fp"]
        record[f"fn_{cls}"] = met["class_confusion"][cls]["fn"]
        record[f"mean_probability_{cls}"] = met["probability_mean"][cls]
    y = np.stack([state_to_labels(state) for state in frame.state]).astype(np.float64)
    p = np.asarray(probabilities, dtype=np.float64)
    record["binary_crossentropy"] = float(np.mean(-y * np.log(np.clip(p, 1e-7, 1.0)) - (1.0 - y) * np.log(np.clip(1.0-p, 1e-7, 1.0))))
    record["brier_score"] = float(np.mean((p-y)**2))
    return record

def score_drift(reference, result, threshold):
    delta = np.asarray(result, dtype=np.float64) - np.asarray(reference, dtype=np.float64)
    sign_changed = (reference >= threshold) != (result >= threshold)
    return {
        "mean_abs_probability_diff": float(np.abs(delta).mean()),
        "max_abs_probability_diff": float(np.abs(delta).max()),
        "label_disagreement_pct": float(100 * sign_changed.mean()),
        "image_disagreement_pct": float(100 * sign_changed.any(axis=1).mean()),
        **{f"mean_signed_probability_diff_{cls}": float(delta[:, index].mean())
           for index, cls in enumerate(CLASSES)},
    }

def calibration_images(frame, seed, cfg):
    selector = int(cfg["quantization"]["calibration_selection_seed"])
    picked = {
        size: select_representative_320(frame, selector, size)
        for size in (320, 640)
    }
    first = set(picked[320].image_id.astype(str))
    second = set(picked[640].image_id.astype(str))
    if len(first) != 320 or len(second) != 640 or not first.issubset(second):
        raise RuntimeError("Kalibrierbilder 320 nicht vollständig in Auswahl 640 enthalten")
    for size, subset in picked.items():
        if (not subset.split.eq("training").all()
                or not subset.state.value_counts().eq(size // 8).all()):
            raise RuntimeError(f"Kalibrierbilder {size}: Split-/Zustandsverteilung unzulässig")
    return picked

def representative_generator(frame, variant, add_edges, audit):
    for index, row in enumerate(frame.itertuples(index=False)):
        image = load_variant_u8(row, variant)
        if image.ndim != 2 or image.shape != tuple(audit["expected_shape"]):
            raise ValueError(f"Falsche Kalibrierbildform: {image.shape}")
        if variant == "4bit_cut" and not np.all((image & 0x0F) == 8):
            raise RuntimeError("Cut-Kalibrierbild enthält Werte außerhalb des Cut-Codebuchs")
        if variant == "4bit_round" and not np.all(image % 17 == 0):
            raise RuntimeError("Round-Kalibrierbild enthält Werte außerhalb des Round-Codebuchs")
        if index == 0 and add_edges:
            image = image.copy()
            image[0, 0] = 0
            image[0, 1] = 255
        normalized = real_input_from_u8(image)[None, ..., None].astype(np.float32)
        if index == 0:
            audit["first_sample_min"] = float(normalized.min())
            audit["first_sample_max"] = float(normalized.max())
            audit["first_sample_first_two_u8"] = [int(image[0, 0]), int(image[0, 1])]
        audit["samples_processed"] += 1
        yield [normalized]

def export_ptq_diagnostic(model, frame, variant, add_edges, dest, expected_shape):
    audit = {"samples_processed": 0, "expected_shape": list(expected_shape), "forced_edge_pixels": bool(add_edges)}
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = lambda: representative_generator(frame, variant, add_edges, audit)
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    data = converter.convert()
    if audit["samples_processed"] != len(frame):
        raise RuntimeError(f"PTQ nutzte {audit['samples_processed']} statt {len(frame)} Kalibrierbilder")
    saturated = find_saturated_biases(bytearray(data))
    if saturated:
        raise RuntimeError(f"INT32-Bias-Sättigung im PTQ-Export: {saturated}")
    dest.write_bytes(data)
    metadata = inspect_int8_model(dest)
    if not metadata["integer_only_ok"]:
        raise RuntimeError(f"PTQ-Modell enthält Float-Tensoren: {metadata['float_tensors']}")
    audit.update({"input_quantization": list(metadata["input_quantization"]),
                  "output_quantization": list(metadata["output_quantization"]),
                  "input_codebook_8bit": metadata["input_codebook_8bit"],
                  "integer_only_ok": metadata["integer_only_ok"],
                  "model_sha256": hashlib.sha256(data).hexdigest(),
                  "model_bytes": len(data)})
    return audit

def tensor_quant_details(path, variant, mode):
    interpreter = tf.lite.Interpreter(model_path=str(path))
    interpreter.allocate_tensors()
    rows = []
    for item in interpreter.get_tensor_details():
        params = item.get("quantization_parameters", {})
        scales = np.asarray(params.get("scales", []), dtype=np.float64)
        zero = np.asarray(params.get("zero_points", []), dtype=np.int64)
        if scales.size == 0:
            continue
        if not np.all(np.isfinite(scales)) or np.any(scales <= 0):
            raise RuntimeError(f"Ungültige Tensor-Skalen in {path}: {item['name']}")
        rows.append({
            "variant": variant, "calibration": mode,
            "tensor_name": str(item["name"]), "tensor_index": int(item["index"]),
            "tensor_shape": str(tuple(int(v) for v in item["shape"])),
            "dtype": str(item["dtype"]), "n_scales": int(scales.size),
            "scale_min": float(scales.min()), "scale_max": float(scales.max()),
            "scale_median": float(np.median(scales)),
            "zero_point_min": int(zero.min()) if zero.size else None,
            "zero_point_max": int(zero.max()) if zero.size else None,
            "quantized_dimension": int(params.get("quantized_dimension", 0)),
        })
    return rows

def scale_differences(tensor_rows):
    table = pd.DataFrame(tensor_rows)
    result = []
    columns = ["variant", "calibration", "tensor_index", "tensor_name", "dtype", "n_scales",
               "comparison_status", "baseline_scale_median", "other_scale_median",
               "relative_scale_change_pct"]
    for variant in sorted(table.variant.unique()):
        subset = table[table.variant == variant]
        base = subset[subset.calibration == "320_mit_randpixeln"]
        key = ["tensor_index", "tensor_name", "tensor_shape", "dtype", "n_scales"]
        for label in ("320_ohne_randpixel", "640_mit_randpixeln"):
            other = subset[subset.calibration == label]
            merged = base.merge(other, on=key, suffixes=("_baseline", "_other"),
                                how="outer", indicator=True, validate="one_to_one")
            for row in merged.itertuples(index=False):
                valid = pd.notna(row.scale_median_baseline) and pd.notna(row.scale_median_other)
                s1 = float(row.scale_median_baseline) if valid else np.nan
                s2 = float(row.scale_median_other) if valid else np.nan
                result.append({
                    "variant": variant, "calibration": label,
                    "tensor_index": int(row.tensor_index), "tensor_name": row.tensor_name, "dtype": row.dtype,
                    "n_scales": int(row.n_scales),
                    "comparison_status": "matched" if valid else "not_comparable",
                    "baseline_scale_median": s1, "other_scale_median": s2,
                    "relative_scale_change_pct": float(100 * (s2/s1-1)) if valid else np.nan,
                })
    return pd.DataFrame(result, columns=columns)

def verify_reference_calibration(reference_run, seed, sample_320):
    path = reference_run / "seed_series" / f"seed_{seed}" / "calibration_images.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Original-Kalibrierbildliste fehlt: {path}")
    old = pd.read_csv(path, dtype=str).sort_values(["image_id"]).reset_index(drop=True)
    new = sample_320[["image_id", "state", "group_id"]].astype(str).sort_values(["image_id"]).reset_index(drop=True)
    if not old[["image_id", "state", "group_id"]].equals(new):
        raise RuntimeError("Kalibrierbilder 320 weichen vom ursprünglichen Hauptlauf ab")

def verify_reference_protocol(reference_run, seed, new):
    path = reference_run / "seed_series" / f"seed_{seed}" / "protocol.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Original-Trainingsprotokoll fehlt: {path}")
    existing = pd.read_csv(path)
    row = existing[existing.input_variant == new["variant"]]
    if len(row) != 1:
        raise RuntimeError(f"Referenzprotokoll für {new['variant']} nicht eindeutig")
    ref = row.iloc[0]
    mapping = {
        "head_steps": "head_optimizer_steps",
        "finetune_steps": "finetune_optimizer_steps",
        "final_steps": "final_fp32_optimizer_steps",
        "final_epochs": "final_fp32_epochs_run",
        "shuffle_fingerprint_head": "shuffle_fingerprint_head",
        "shuffle_fingerprint_finetune": "shuffle_fingerprint_finetune",
        "shuffle_fingerprint_final": "shuffle_fingerprint_final",
    }
    for current, old_key in mapping.items():
        if str(new[current]) != str(ref[old_key]):
            raise RuntimeError(f"Trainingsprotokoll {new['variant']} abweichend in {current}: "
                               f"neu={new[current]!r} alt={ref[old_key]!r}")
    return True

def reference_predictions(ref_run, seed, variant, val, target, threshold):
    base = ref_run / "seed_series" / f"seed_{seed}" / "models" / variant
    if not base.is_dir():
        raise FileNotFoundError(f"Hauptlauf-Modell fehlt: {base}")
    results = {}
    for method, filename in (("FP32", "fp32.tflite"), ("PTQ", "int8_ptq.tflite")):
        path = base / filename
        if not path.is_file():
            raise FileNotFoundError(f"Hauptlauf-Modell fehlt: {path}")
        predictions = TFLiteRunner(path, reference_kernels=(method == "PTQ")).predict_df(val, variant)
        results[method] = predictions
        record = {"variant": variant, "calibration": f"hauptlauf_{method.lower()}",
                  "origin": "original_hauptlauf", **validation_scores(val, predictions, threshold)}
        target.append(record)
    return results

def run(args):
    cfg = load_config(args.config)
    if list(map(int, cfg["input"]["bit_depths"])) != [8, 4]:
        raise RuntimeError("Die Diagnose erwartet den 96x96-Hauptplan")
    if (int(cfg["input"]["height"]), int(cfg["input"]["width"])) != (96, 96):
        raise RuntimeError("Die Diagnose ist auf den 96x96-Hauptversuch begrenzt")
    cfg["experiment"]["seed"] = int(args.seed)
    assert_runtime_versions(cfg)
    set_global_determinism(args.seed)
    index = load_experiment_index(args.dataset, cfg)
    validate_frozen(cfg, index.frame)
    expected = int(cfg["quantization"]["representative_images_total"])
    if expected != 320:
        raise RuntimeError(f"Originalvergleich erwartet 320 PTQ-Bilder, nicht {expected}")
    val = index.frame[index.frame.split == "validation"].sort_values("image_id").reset_index(drop=True)
    if len(val) != 480:
        raise RuntimeError(f"480 Validierungsbilder erwartet; vorhanden {len(val)}")
    threshold = float(cfg["experiment"]["threshold"])
    samples = calibration_images(index.frame, args.seed, cfg)
    verify_reference_calibration(args.reference_run, args.seed, samples[320])
    out = args.output
    ensure_dir(out)
    ensure_dir(out / "kalibrierung")
    ensure_dir(out / "modelle")
    ensure_dir(out / "training")
    for size, frame in samples.items():
        frame[["image_id", "state", "group_id", "split"]].to_csv(
            out / "kalibrierung" / f"bilder_{size}.csv", index=False)
    labels = json.loads(json.dumps({"dataset": str(index.dataset_root),
           "original_run": str(args.reference_run), "seed": int(args.seed),
           "frozen_config": str(args.config), "modes": list(CALIBRATIONS),
           "variants": list(VARIANTS),
           "source": "03_Modellentwicklung code", "test_split_used": False}))
    json_dump(labels, out / "laufkonfiguration.json")
    metrics = []
    drift_rows = []
    reproduction = []
    predictions = []
    tensor_rows = []
    variant_names = VARIANTS
    initial = create_initial_weights(cfg, out / "training")
    result_records = {}
    cut_reference = None
    for variant in variant_names:
        print(f"\n===== Diagnose {variant} / Seed {args.seed} =====", flush=True)
        vdir = ensure_dir(out / "modelle" / variant)
        old = reference_predictions(args.reference_run, args.seed, variant, val, metrics, threshold)
        if variant == "4bit_cut":
            cut_reference = old
        base_path, stage_report = train_fp32_for_bitdepth(index.frame, variant, cfg,
                                                         out / "training", initial)
        fp32_model, final_history, final_protocol = run_final_phase(
            base_path, index.frame, variant, cfg, "FP32", out / "training" / variant / "final")
        training_report = {"variant": variant, "head_steps": stage_report["head_optimizer_steps"],
                           "finetune_steps": stage_report["finetune_optimizer_steps"],
                           "final_steps": final_protocol["optimizer_steps"],
                           "final_epochs": final_protocol["epochs"],
                           "shuffle_fingerprint_head": stage_report["shuffle_fingerprint_head"],
                           "shuffle_fingerprint_finetune": stage_report["shuffle_fingerprint_finetune"],
                           "shuffle_fingerprint_final": final_protocol["shuffle_fingerprint"]}
        verify_reference_protocol(args.reference_run, args.seed, training_report)
        json_dump(training_report, vdir / "trainingsprotokoll.json")
        save_keras_model_atomic(fp32_model, vdir / "fp32_reference.keras")
        keras_scores = keras_predict_df(fp32_model, val, variant)
        fp32_path = vdir / "fp32_reference.tflite"
        export_fp32_tflite(fp32_model, fp32_path)
        fp32_scores = TFLiteRunner(fp32_path).predict_df(val, variant)
        fp32_drift = score_drift(keras_scores, fp32_scores, threshold)
        if fp32_drift["max_abs_probability_diff"] > float(cfg["verification"]["fp32_tflite_max_abs_diff"]):
            raise RuntimeError(f"Keras/FP32-TFLite nicht äquivalent: {variant}: {fp32_drift}")
        reference_fp32_drift = score_drift(old["FP32"], fp32_scores, threshold)
        reproduction.append({"variant": variant, "model": "FP32", **reference_fp32_drift})
        metrics.append({"variant": variant, "calibration": "neu_fp32_keras",
                        "origin": "neues_training", **validation_scores(val, keras_scores, threshold)})
        metrics.append({"variant": variant, "calibration": "neu_fp32_tflite",
                        "origin": "neues_training", **validation_scores(val, fp32_scores, threshold)})
        drift_rows.append({"variant": variant, "calibration": "fp32_keras_zu_tflite", **fp32_drift})
        drift_rows.append({"variant": variant, "calibration": "hauptlauf_fp32_zu_neu", **reference_fp32_drift})
        frames = {}
        before_hash = weights_hash(fp32_model)
        for name, count, add_edges in CALIBRATIONS:
            print(f"----- PTQ {variant}: {name} -----", flush=True)
            path = vdir / f"ptq_{name}.tflite"
            audit = export_ptq_diagnostic(fp32_model, samples[count], variant, add_edges,
                                          path, (96, 96))
            if before_hash != weights_hash(fp32_model):
                raise RuntimeError("Das FP32-Modell wurde durch den PTQ-Export verändert")
            json_dump(audit, vdir / f"ptq_{name}.json")
            scores = TFLiteRunner(path, reference_kernels=True).predict_df(val, variant)
            frames[name] = scores
            meta = {"variant": variant, "calibration": name,
                    "origin": "neue_ptq_konvertierung", **validation_scores(val, scores, threshold),
                    "input_scale": float(audit["input_quantization"][0]),
                    "input_zero_point": int(audit["input_quantization"][1]),
                    "output_scale": float(audit["output_quantization"][0]),
                    "output_zero_point": int(audit["output_quantization"][1]),
                    "input_exact_1_over_128": bool(abs(float(audit["input_quantization"][0]) - 1/128) <= 1e-9
                                                  and int(audit["input_quantization"][1]) == 0)}
            metrics.append(meta)
            drift_rows.append({"variant": variant, "calibration": name,
                               **score_drift(fp32_scores, scores, threshold)})
            tensor_rows.extend(tensor_quant_details(path, variant, name))
            table = prediction_table(val, scores, f"{variant}_{name}", threshold)
            table.insert(0, "calibration", name)
            table.insert(0, "input_variant", variant)
            predictions.append(table)
        reproduction.append({"variant": variant, "model": "PTQ_320_mit_randpixeln",
                             **score_drift(old["PTQ"], frames["320_mit_randpixeln"], threshold)})
        baseline = frames["320_mit_randpixeln"]
        for name in ("320_ohne_randpixel", "640_mit_randpixeln"):
            drift_rows.append({"variant": variant, "calibration": name + "_gegen_320_mit_randpixeln",
                               **score_drift(baseline, frames[name], threshold)})
        result_records[variant] = {"reproduction_fp32": reference_fp32_drift,
                                   "standard_ptq": score_drift(old["PTQ"], baseline, threshold),
                                   "fp32_keras_tflite_max_diff": fp32_drift["max_abs_probability_diff"]}
        del fp32_model
        tf.keras.backend.clear_session()
        gc.collect()
    score_frame = pd.DataFrame(metrics)
    score_frame.to_csv(out / "vergleich_validierung.csv", index=False)
    pd.DataFrame(drift_rows).to_csv(out / "vorhersageabweichungen.csv", index=False)
    pd.DataFrame(reproduction).to_csv(out / "reproduktion_hauptlauf.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_csv(out / "einzelvorhersagen_validierung.csv", index=False)
    pd.DataFrame(tensor_rows).to_csv(out / "tensor_quantisierung.csv", index=False)
    scale_frame = scale_differences(tensor_rows)
    scale_frame.to_csv(out / "tensor_skalenvergleich.csv", index=False)
    interpretation(out, score_frame, pd.DataFrame(reproduction), scale_frame,
                   result_records, variant_names)
    if cut_reference is None:
        raise RuntimeError("Cut-Referenzvorhersagen fehlen für Aktivierungsanalyse")
    result_records["aktivierungen"] = run_activation_diagnosis(
        out, val, cut_reference["FP32"], cut_reference["PTQ"], threshold)
    json_dump({"status": "completed", "seed": args.seed, "results": result_records,
               "test_split_used": False, "completed_utc": datetime.now(timezone.utc).isoformat()},
              out / "COMPLETED.json")
    print(f"\nFERTIG: {out / 'befund.md'}", flush=True)

def interpretation(out, scores, reproduce, scales, records, variants):
    sections = [
        "# PTQ-Diagnose – Validierung auf einem Hauptseed",
        "",
        "Alle PTQ-Kalibrierungen pro Eingangsvariante wurden aus exakt denselben neu trainierten FP32-Gewichten erzeugt.",
        "Alle Kalibrierbilder stammen aus dem Training. Sämtliche Metriken stammen ausschließlich aus der Validierung; Testbilder wurden nicht ausgewertet.",
        "",
        "## Einordnung der Kalibrierbedingungen",
        "",
        "- `320_mit_randpixeln`: identisch zur PTQ-Konvertierungslogik der Hauptserie (320 Originalbilder, im ersten Bild Pixel 0 und 255).",
        "- `320_ohne_randpixel`: 320 identische Originalbilder ohne künstliche Randwerte. Die INT8-Eingangsquantisierung kann dadurch abweichen; ein Güteunterschied isoliert **nicht** automatisch den Effekt auf interne Aktivierungsskalen.",
        "- `640_mit_randpixeln`: gleiche Randpixelbehandlung, aber 640 Trainingsbilder. Bei identischer Eingangsquantisierung lässt sich der Einfluss der Repräsentativität der Kalibriermenge besser isolieren.",
        "",
        "## Messungen",
        "",
    ]
    for variant in variants:
        subset = scores[scores.variant == variant]
        expected_labels = ("hauptlauf_ptq", "neu_fp32_tflite", *(mode[0] for mode in CALIBRATIONS))
        counts = subset.calibration.value_counts()
        invalid = {label: int(counts.get(label, 0)) for label in expected_labels if counts.get(label, 0) != 1}
        if invalid:
            raise RuntimeError(f"Unvollständige PTQ-Diagnose für {variant}: erwartete Einzelresultate fehlen oder sind doppelt: {invalid}")
        ref = subset[subset.calibration == "hauptlauf_ptq"].iloc[0]
        original = subset[subset.calibration == "neu_fp32_tflite"].iloc[0]
        standard = subset[subset.calibration == "320_mit_randpixeln"].iloc[0]
        sections.extend([
            f"### {variant}", "",
            "| Export | Makro-F1 (%) | Exact Match (%) | FP Unterlegscheibe | INT8-Eingang |",
            "|---|---:|---:|---:|---|",
        ])
        for label in ("hauptlauf_ptq", "neu_fp32_tflite", *[mode[0] for mode in CALIBRATIONS]):
            row = subset[subset.calibration == label].iloc[0]
            inp = (f"{row['input_scale']:.10f} / {int(row['input_zero_point'])}"
                   if pd.notna(row.get("input_scale", np.nan)) else "–")
            sections.append(f"| {label} | {row['macro_f1_pct']:.3f} | {row['exact_match_pct']:.3f} | {int(row['fp_washer'])} | {inp} |")
        fp32_repro = reproduce[(reproduce.variant == variant) & (reproduce.model == "FP32")].iloc[0]
        ptq_repro = reproduce[(reproduce.variant == variant) & (reproduce.model == "PTQ_320_mit_randpixeln")].iloc[0]
        sections.extend([
            "",
            f"- Hauptlauf ↔ neu FP32: maximale Wahrscheinlichkeitsdifferenz {fp32_repro['max_abs_probability_diff']:.8f}, geänderte Bilder {fp32_repro['image_disagreement_pct']:.3f} %.",
            f"- Hauptlauf ↔ neu Standard-PTQ: maximale Wahrscheinlichkeitsdifferenz {ptq_repro['max_abs_probability_diff']:.8f}, geänderte Bilder {ptq_repro['image_disagreement_pct']:.3f} %.",
            f"- Ausgangseffekt der Standard-Konvertierung: {standard['macro_f1_pct'] - original['macro_f1_pct']:+.3f} pp Makro-F1; Änderung gegenüber Hauptlauf {standard['macro_f1_pct'] - ref['macro_f1_pct']:+.3f} pp.",
            "",
        ])
        natural = subset[subset.calibration == "320_ohne_randpixel"].iloc[0]
        more = subset[subset.calibration == "640_mit_randpixeln"].iloc[0]
        if (abs(float(natural["input_scale"]) - float(standard["input_scale"])) > 1e-9
                or int(natural["input_zero_point"]) != int(standard["input_zero_point"])):
            sections.append("- **Einschränkung:** Ohne Randpixel ändert sich die Eingangsquantisierung. Ein etwaiger Güteunterschied lässt sich nicht allein der internen Aktivierungskalibrierung zuschreiben.")
        else:
            sections.append("- Die Eingangsquantisierung bleibt ohne künstliche Randpixel unverändert; dadurch ist dieser Kontrast besser kontrolliert.")
        if (abs(float(more["input_scale"]) - float(standard["input_scale"])) > 1e-9
                or int(more["input_zero_point"]) != int(standard["input_zero_point"])):
            sections.append("- **Einschränkung:** Auch die 640er-Kalibrierung besitzt eine abweichende Eingangsquantisierung.")
        scale = scales[(scales.variant == variant) & (scales.calibration == "640_mit_randpixeln")]
        if len(scale):
            comparable = scale[scale.comparison_status.eq("matched")]
            sections.append(f"- Tensoren mit mehr als 10 % Änderung der medianen Skala (640 vs. 320): {int((comparable.relative_scale_change_pct.abs() > 10).sum())}/{len(comparable)} vergleichbare Tensoren; {len(scale)-len(comparable)} nicht eindeutig zuordenbar.")
        sections.append(f"- Änderung bei 640 Kalibrierbildern: {more['macro_f1_pct']-standard['macro_f1_pct']:+.3f} pp Makro-F1 gegenüber 320 mit Randpixeln.")
        sections.append(f"- Änderung ohne Randpixel: {natural['macro_f1_pct']-standard['macro_f1_pct']:+.3f} pp Makro-F1 gegenüber 320 mit Randpixeln.")
        sections.append("")
    sections.extend([
        "## Entscheidungshilfe",
        "",
        "1. Falls die neu trainierte FP32-Referenz deutlich vom bisherigen Hauptlauf abweicht, zuerst Reproduzierbarkeit/Umgebung überprüfen. In diesem Fall keinen PTQ-Schluss aus dem Neuvergleich ziehen.",
        "2. Falls die Standard-PTQ-Konvertierung den bisherigen Einbruch reproduziert, ist ein einmaliges Trainings- oder Exportversehen unwahrscheinlicher, aber nicht vollständig ausgeschlossen.",
        "3. Falls 640 Bilder die PTQ-Güte bei stabiler Eingangsquantisierung verbessern, spricht das für eine Empfindlichkeit gegenüber der PTQ-Kalibrierstichprobe. Das beweist keinen spezifischen Softwarefehler.",
        "4. Falls das Weglassen künstlicher Extrempixel hilft, zunächst die Eingangsquantisierung und Tensor-Skalen prüfen. Bei geänderter Eingangsquantisierung ist die Wirkung nicht eindeutig lokalisierbar.",
        "5. Die zusätzliche schichtweise Aktivierungsanalyse in diesem Durchlauf lokalisiert die frühesten gemessenen Abweichungen; sie trennt nicht automatisch Gewichts- von Aktivierungsquantisierungsfehlern.",
        "",
        "**Grenze:** Ein Seed und drei Kalibrierbedingungen können einen Fehler eingrenzen, aber nicht jeden Implementierungsfehler ausschließen oder einen allgemeinen statistischen Zusammenhang beweisen.",
        "",
        "Dateien: `vergleich_validierung.csv`, `vorhersageabweichungen.csv`, `reproduktion_hauptlauf.csv`, `einzelvorhersagen_validierung.csv`, `tensor_quantisierung.csv`, `tensor_skalenvergleich.csv`, Kalibrierbild-IDs und Modellartefakte.",
        "",
    ])
    (out / "befund.md").write_text("\n".join(sections), encoding="utf-8")

if __name__ == "__main__":
    args = arguments()
    try:
        run(args)
    except Exception:
        ensure_dir(args.output)
        (args.output / "FEHLER.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise