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
#   03_Modellentwicklung/scripts/train_seed.py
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
import argparse
import json
import shutil
import sys
import traceback
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd
import tensorflow as tf
from src.dataset import load_experiment_index, verify_dataset, select_representative_320
from src.pilot_protocol import validate_frozen
from src.metrics import evaluate_predictions, prediction_table
from src.qat import (check_qat_calibration_inputs, run_final_phase, verify_final_phase_pair,
                     verify_qat_toolchain)
from src.tflite_tools import (TFLiteRunner, export_fp32_tflite, export_int8, export_qat_int8,
                              keras_predict_df, verify_fp32_tflite_equivalence, verify_ptq_qat_pair,
                              verify_qat_tflite_consistency)
from src.training import (create_initial_weights, train_fp32_for_bitdepth,
                          history_epoch_report, expected_optimizer_steps)
from src.utils import (assert_runtime_versions, create_seed_run_dir,
                       dataframe_to_csv_atomic, ensure_dir, json_dump,
                       load_config, set_global_determinism, write_run_status,
                       configured_variants)

METHODS = ("FP32", "PTQ", "QAT")
MODEL_FILES = {"FP32": "fp32.tflite", "PTQ": "int8_ptq.tflite", "QAT": "int8_qat.tflite"}

def args_parser():
    parser = argparse.ArgumentParser(description="Ein Hauptseed: FP32, PTQ und QAT je Eingangsvariante")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--dataset-prechecked", action="store_true")
    parser.add_argument("--only-variants", nargs="+", default=None)
    parser.add_argument("--allow-environment-mismatch", action="store_true", help="Nur technische Tests")
    return parser.parse_args()

def _prediction_rows(frame, probs, variant, method, threshold):
    table = prediction_table(frame, probs, f"{variant}_{method}", threshold)
    table = table.drop(columns=["configuration"])
    table.insert(0, "method", method)
    table.insert(0, "input_variant", variant)
    return table

def _metric_row(variant, method, split, values, model_bytes):
    out = {
        "input_variant": variant, "method": method, "split": split,
        "n_images": int(values["n_images"]), "macro_f1": values["macro_f1"],
        "micro_f1": values["micro_f1"],
        "exact_match_accuracy_8_states": values["exact_match_accuracy_8_states"],
        "tflite_bytes": model_bytes,
    }
    for field, prefix in (("class_f1", "f1"), ("class_precision", "precision"),
                          ("class_recall", "recall")):
        out.update({f"{prefix}_{name}": value for name, value in values[field].items()})
    for name, cells in values["class_confusion"].items():
        out.update({f"{key}_{name}": int(cells[key]) for key in ("tp", "tn", "fp", "fn")})
    for state, values_state in values["per_state"].items():
        out[f"exact_state_{state}"] = values_state["exact_match_recall"]
    return out

def _add_history(rows, variant, stage, history):
    epochs = max(map(len, history.values()))
    for i in range(epochs):
        row = {"input_variant": variant, "stage": stage, "epoch": i + 1}
        for name, points in history.items():
            row[name] = float(points[i]) if i < len(points) else None
        rows.append(row)

def _quant_meta(meta, run_dir):
    return {
        "file": str(Path(meta["path"]).relative_to(run_dir)),
        "bytes": int(meta["bytes"]),
        "input_dtype": meta["input_dtype"],
        "output_dtype": meta["output_dtype"],
        "integer_only_ok": meta["integer_only_ok"],
        "input_shape": meta["input_shape"],
        "output_shape": meta["output_shape"],
        "input_quantization": meta["input_quantization"],
        "output_quantization": meta["output_quantization"],
        "operator_counts": meta["operator_counts"],
    }

def run(args):
    cfg = load_config(args.config)
    cfg["experiment"]["seed"] = int(args.seed)
    assert_runtime_versions(cfg, allow_mismatch=args.allow_environment_mismatch)
    seed = int(args.seed)
    threshold = float(cfg["experiment"]["threshold"])
    budget = cfg["training"]
    for name in ("head_epochs", "finetune_epochs", "final_epochs"):
        if int(budget[name]) < 1:
            raise ValueError(f"Fixes Trainingsbudget muss positiv sein: {name}")
    if [int(x) for x in cfg["input"]["bit_depths"]] != [8, 4]:
        raise ValueError("Die Hauptmatrix erwartet bit_depths=[8, 4]")
    variants = configured_variants(cfg)
    if args.only_variants is not None:
        allowed = {name for name, _ in variants}
        requested = set(args.only_variants)
        if not requested or len(requested) != len(args.only_variants) or not requested.issubset(allowed):
            raise ValueError(f"Ungueltige Variantenauswahl: {args.only_variants}, erlaubt: {sorted(allowed)}")
        variants = tuple(item for item in variants if item[0] in requested)
    set_global_determinism(seed)
    index = load_experiment_index(args.dataset, cfg)
    validate_frozen(cfg, index.frame)
    validation_report = verify_dataset(index, cfg, verify_4bit=not args.dataset_prechecked)
    if validation_report["hard_failure"]:
        raise RuntimeError("Datensatzvalidierung fehlgeschlagen")
    verify_qat_toolchain(cfg)
    check_qat_calibration_inputs(index.frame, cfg, [bit_depth for _, bit_depth in variants])
    set_global_determinism(seed)

    run_dir = create_seed_run_dir(Path(args.output_root).resolve(), seed)
    (run_dir / "RUNNING.json").write_text(json.dumps({"seed": seed}) + "\n")
    for name in ("models", "predictions"):
        ensure_dir(run_dir / name)
    json_dump({"seed": seed, "dataset_root": str(index.dataset_root)}, run_dir / "run_seed.json")
    rows_pred, rows_metrics, rows_history, rows_protocol = [], [], [], []
    artifacts, pair_checks, equivalence = {}, {}, {}
    qat_checks, qat_repairs = {}, {}
    try:
        initial = create_initial_weights(cfg, run_dir)
        calibration_seed = int(cfg["quantization"]["calibration_selection_seed"])
        expected_rep = int(cfg["quantization"]["representative_images_total"])
        representative = select_representative_320(index.frame, calibration_seed, expected_rep)
        train_groups = int(index.frame[index.frame.split.eq("training")].groupby("state").group_id.nunique().min())
        if (len(representative) != expected_rep
                or representative.image_id.duplicated().any()
                or not representative.split.eq("training").all()
                or not representative.state.value_counts().eq(expected_rep // 8).all()
                or representative.state.nunique() != 8
                or not representative.groupby("state").group_id.nunique().eq(
                    min(expected_rep // 8, train_groups)).all()):
            raise RuntimeError("PTQ-Kalibrierbilder sind unvollstaendig oder nicht trainingsrein")
        dataframe_to_csv_atomic(representative[["image_id", "state", "group_id"]],
                                run_dir / "calibration_images.csv", index=False)
        split_frames = {
            split: index.frame[index.frame.split == split].sort_values("image_id").reset_index(drop=True)
            for split in ("validation", "test")
        }
        for variant, bit_depth in variants:
            print(f"===== Seed {seed}: {variant} =====", flush=True)
            artifact_dir = ensure_dir(run_dir / "models" / variant)
            work_dir = ensure_dir(run_dir / "_work" / variant)
            base_path, training = train_fp32_for_bitdepth(index.frame, bit_depth, cfg, run_dir / "_work", initial)
            _add_history(rows_history, variant, "base_head", training["history_stage1"])
            _add_history(rows_history, variant, "base_finetune", training["history_stage2"])
            model, history_fp32, protocol_fp32 = run_final_phase(
                base_path, index.frame, bit_depth, cfg, "FP32", work_dir)
            _add_history(rows_history, variant, "final_FP32", history_fp32)
            paths = {method: artifact_dir / name for method, name in MODEL_FILES.items()}
            fp32_meta = export_fp32_tflite(model, paths["FP32"])
            ptq_meta = export_int8(model, representative, bit_depth, paths["PTQ"])
            equivalence[variant] = verify_fp32_tflite_equivalence(
                model, paths["FP32"], split_frames["validation"], bit_depth,
                int(cfg["verification"]["equivalence_images_per_state"]),
                float(cfg["verification"]["fp32_tflite_max_abs_diff"]),
                decision_threshold=threshold,
            )
            del model
            tf.keras.backend.clear_session()
            model, history_qat, protocol_qat = run_final_phase(
                base_path, index.frame, bit_depth, cfg, "QAT", work_dir)
            _add_history(rows_history, variant, "final_QAT", history_qat)
            verify_final_phase_pair(protocol_fp32, protocol_qat)
            qat_meta = export_qat_int8(model, representative, bit_depth, paths["QAT"])
            qat_keras_validation = keras_predict_df(model, split_frames["validation"], bit_depth)
            del model
            tf.keras.backend.clear_session()
            qat_repairs[variant] = qat_meta["bias_repair"]
            if qat_meta["bias_repair"]["patched"]:
                print(f"QAT-Export {variant}: {len(qat_meta['bias_repair']['patched'])} gekappte Bias-Werte korrigiert",
                      flush=True)
            cached_scores = {("validation", "QAT"): TFLiteRunner(paths["QAT"], reference_kernels=True)
                             .predict_df(split_frames["validation"], bit_depth)}
            qat_checks[variant] = verify_qat_tflite_consistency(
                qat_keras_validation, cached_scores[("validation", "QAT")], split_frames["validation"], threshold)
            pair_checks[variant] = verify_ptq_qat_pair(ptq_meta, qat_meta, variant, bit_depth)
            for method, meta in (("FP32", fp32_meta), ("PTQ", ptq_meta), ("QAT", qat_meta)):
                artifacts[f"{variant}_{method}"] = _quant_meta(meta, run_dir)
            for split, frame in split_frames.items():
                for method in METHODS:
                    reference_kernels = method != "FP32"
                    score = cached_scores.get((split, method))
                    if score is None:
                        score = TFLiteRunner(paths[method], reference_kernels=reference_kernels).predict_df(frame, bit_depth)
                    metric = _metric_row(variant, method, split, evaluate_predictions(frame, score, threshold),
                                         paths[method].stat().st_size)
                    metric["inference_backend"] = "BUILTIN_REF" if reference_kernels else "TFLite_default"
                    rows_metrics.append(metric)
                    rows_pred.append(_prediction_rows(frame, score, variant, method, threshold))
            rows_protocol.append({
                "input_variant": variant,
                "training_original_images": training["original_training_samples"],
                "training_augmented_images": training["augmented_training_samples"],
                "training_samples_total": training["training_samples"],
                "head_epochs_run": history_epoch_report(training["history_stage1"])["epochs_run"],
                "finetune_epochs_run": history_epoch_report(training["history_stage2"])["epochs_run"],
                "final_fp32_epochs_run": history_epoch_report(history_fp32)["epochs_run"],
                "final_qat_epochs_run": history_epoch_report(history_qat)["epochs_run"],
                "head_optimizer_steps": training["head_optimizer_steps"],
                "finetune_optimizer_steps": training["finetune_optimizer_steps"],
                "final_fp32_optimizer_steps": protocol_fp32["optimizer_steps"],
                "final_qat_optimizer_steps": protocol_qat["optimizer_steps"],
                "shuffle_fingerprint_head": training["shuffle_fingerprint_head"],
                "shuffle_fingerprint_finetune": training["shuffle_fingerprint_finetune"],
                "shuffle_fingerprint_final": protocol_fp32["shuffle_fingerprint"],
                "base_stage2_val_loss": training["stage2_val_loss"],
                "final_fp32_min_val_loss_epoch": history_epoch_report(history_fp32)["min_val_loss_epoch"],
                "final_qat_min_val_loss_epoch": history_epoch_report(history_qat)["min_val_loss_epoch"],
                "fp32_tflite_max_abs_diff": equivalence[variant]["max_abs_diff"],
                "ptq_qat_operator_counts_equal": pair_checks[variant]["operator_counts_equal"],
                "qat_range_init_method": protocol_qat["activation_range_init"]["method"],
                "qat_range_init_quantizers": protocol_qat["activation_range_init"].get("quantizers", 0),
                "qat_range_init_images": protocol_qat["activation_range_init"].get("images", 0),
                "qat_bias_repaired_channels": len(qat_repairs[variant]["patched"]),
                "qat_keras_val_label_accuracy": qat_checks[variant]["keras_label_accuracy_percent"],
                "qat_tflite_val_label_accuracy": qat_checks[variant]["tflite_label_accuracy_percent"],
                "qat_tflite_decision_disagreement": qat_checks[variant]["decision_disagreement_rate"],
            })
            shutil.rmtree(work_dir)
            import gc
            gc.collect()
        protocol = pd.DataFrame(rows_protocol)
        batch_size = int(budget["batch_size"])
        n_train = int(protocol.training_samples_total.iloc[0])
        expected = {
            "head_optimizer_steps": expected_optimizer_steps(n_train, batch_size, budget["head_epochs"]),
            "finetune_optimizer_steps": expected_optimizer_steps(n_train, batch_size, budget["finetune_epochs"]),
            "final_fp32_optimizer_steps": expected_optimizer_steps(n_train, batch_size, budget["final_epochs"]),
            "final_qat_optimizer_steps": expected_optimizer_steps(n_train, batch_size, budget["final_epochs"]),
        }
        identical_columns = [c for c in protocol.columns
                             if c.startswith(("training_", "shuffle_fingerprint_")) or c.endswith(("_epochs_run", "_optimizer_steps"))]
        if protocol[identical_columns].nunique().max() != 1:
            raise RuntimeError("Trainingsprotokoll ist zwischen den Eingangsvarianten nicht identisch")
        for column, value in expected.items():
            if not protocol[column].eq(value).all():
                raise RuntimeError(f"Falsche Optimizer-Schrittzahl: {column}")
        json_dump({
            "passed": True,
            "design": "fp32_ptq_qat_equal_budget",
            "calibration_selection_seed": calibration_seed,
            "calibration_image_count": len(representative),
            "batch_size": batch_size,
            "optimizer_updates": expected,
            "total_optimizer_updates_per_model": (expected["head_optimizer_steps"]
                                                  + expected["finetune_optimizer_steps"]
                                                  + expected["final_fp32_optimizer_steps"]),
            "identical_across_variants": identical_columns,
            "validation_used_for": "nichts in diesem Lauf (INT8-Wahl erst in der Aggregation)",
        }, run_dir / "training_protocol_check.json")
        dataframe_to_csv_atomic(pd.DataFrame(rows_metrics), run_dir / "metrics.csv", index=False)
        dataframe_to_csv_atomic(protocol, run_dir / "protocol.csv", index=False)
        dataframe_to_csv_atomic(pd.DataFrame(rows_history), run_dir / "training_history.csv", index=False)
        for split in split_frames:
            concatenated = pd.concat([t for t in rows_pred if t["split"].iloc[0] == split], ignore_index=True)
            dataframe_to_csv_atomic(concatenated, run_dir / "predictions" / f"{split}.csv", index=False)
        json_dump({
            "seed": seed,
            "models": artifacts,
            "fp32_tflite_equivalence": equivalence,
            "ptq_qat_pair_checks": pair_checks,
            "qat_tflite_consistency": qat_checks,
            "qat_bias_repair": qat_repairs,
            "evaluation_backend": {"FP32": "TFLite_default", "PTQ": "BUILTIN_REF", "QAT": "BUILTIN_REF"},
        }, run_dir / "models" / "models.json")
        shutil.rmtree(run_dir / "_work", ignore_errors=True)
        initial.unlink(missing_ok=True)
        (run_dir / "gray_projection_check.json").unlink(missing_ok=True)
        (run_dir / "RUNNING.json").unlink(missing_ok=True)
        write_run_status(run_dir, "COMPLETED", experiment=cfg["experiment"]["name"])
        print(f"FERTIG: {run_dir}", flush=True)
        return run_dir
    except BaseException as error:
        write_run_status(run_dir, "FAILED", error_type=type(error).__name__, error_message=str(error))
        raise

if __name__ == "__main__":
    try:
        run(args_parser())
    except BaseException:
        traceback.print_exc()
        raise