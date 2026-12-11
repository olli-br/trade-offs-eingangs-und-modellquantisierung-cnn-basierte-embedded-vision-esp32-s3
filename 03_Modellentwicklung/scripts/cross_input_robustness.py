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
#   03_Modellentwicklung/scripts/cross_input_robustness.py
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
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd
from src.dataset import load_experiment_index
from src.metrics import classify_effect, crossed_seed_group_bootstrap, prediction_table
from src.tflite_tools import TFLiteRunner
from src.utils import configured_variants, dataframe_to_csv_atomic, ensure_dir, load_config

MODEL_FILES = {"FP32": "fp32.tflite", "PTQ": "int8_ptq.tflite", "QAT": "int8_qat.tflite"}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-root", required=True)
    ap.add_argument("--dataset", required=True)
    args = ap.parse_args()
    root = Path(args.output_root).resolve()
    cfg = load_config(root / "experiment.yaml")
    threshold = float(cfg["experiment"]["threshold"])
    variants = [name for name, _ in configured_variants(cfg)]
    inputs = [(name, name) for name in ('4bit_round', '4bit_cut')]
    if '4bit_dithered' in variants:
        inputs.append(('4bit_dithered', '4bit_dithered'))
    frame = load_experiment_index(args.dataset, cfg).frame
    test = frame[frame.split == "test"].sort_values("image_id").reset_index(drop=True)
    out = ensure_dir(root / "seed_summary" / "cross_input")
    tables = []
    for status in sorted(root.glob("*/COMPLETED.json")):
        run = status.parent
        seed = int(json.loads((run / "run_seed.json").read_text())["seed"])
        main = pd.read_csv(run / "predictions" / "test.csv",
                           dtype={"image_id": str, "state": str, "group_id": str, "filename": str})
        cross = []
        for input_name, bit_depth in inputs:
            for method, filename in MODEL_FILES.items():
                runner = TFLiteRunner(run / "models" / "8bit" / filename, reference_kernels=method != "FP32")
                probs = runner.predict_df(test, bit_depth)
                table = prediction_table(test, probs, f"8bit_model_on_{input_name}_{method}", threshold)
                table = table.drop(columns=["configuration"])
                table.insert(0, "method", method)
                table.insert(0, "input_variant", f"8bit_model_on_{input_name}")
                cross.append(table)
        for source_variant in ('4bit_round', '4bit_cut'):
            for method, filename in MODEL_FILES.items():
                runner = TFLiteRunner(run / 'models' / source_variant / filename,
                                      reference_kernels=method != 'FP32')
                probs = runner.predict_df(test, 8)
                table = prediction_table(test, probs, f'{source_variant}_model_on_8bit_{method}', threshold)
                table = table.drop(columns=['configuration'])
                table.insert(0, 'method', method)
                table.insert(0, 'input_variant', f'{source_variant}_model_on_8bit')
                cross.append(table)
        cross = pd.concat(cross, ignore_index=True)
        dataframe_to_csv_atomic(cross, run / "predictions" / "test_cross_input.csv", index=False)
        cross = cross.astype({"image_id": str, "group_id": str})
        tables.append((seed, pd.concat([main, cross], ignore_index=True)))
    if len(tables) != 5:
        raise ValueError(f"Fuenf Seeds erwartet, gefunden {len(tables)}")
    contrasts = {}
    for input_name, _ in inputs:
        for method in MODEL_FILES:
            contrasts[f"robustness_loss/{input_name}/{method}"] = [
                (1, f"8bit_model_on_{input_name}", method), (-1, "8bit", method)]
            contrasts[f"retraining_gain/{input_name}/{method}"] = [
                (1, input_name, method), (-1, f"8bit_model_on_{input_name}", method)]
    for source_variant in ('4bit_round', '4bit_cut'):
        for method in MODEL_FILES:
            contrasts[f'robustness_loss/{source_variant}_to_8bit/{method}'] = [
                (1, f'{source_variant}_model_on_8bit', method), (-1, source_variant, method)]
            contrasts[f'retraining_gain/{source_variant}_to_8bit/{method}'] = [
                (1, '8bit', method), (-1, f'{source_variant}_model_on_8bit', method)]
    analysis, ex = cfg["analysis"], cfg["experiment"]
    eq, diff = float(analysis["equivalence_ci_level"]), float(analysis["difference_ci_level"])
    boot = crossed_seed_group_bootstrap(tables, contrasts, int(ex["bootstrap_resamples"]),
                                        int(ex["seed"]) + int(ex["crossed_bootstrap_seed_offset"]) + 1,
                                        threshold, ci_levels=(eq, diff))
    margin = float(analysis["equivalence_margin_pp"]) / 100.0
    eq_tag, diff_tag = f"ci{int(round(100 * eq))}", f"ci{int(round(100 * diff))}"
    rows = []
    for name, b in boot.items():
        rows.append({"contrast": name, "delta_pp": 100 * b["point_estimate"],
                     f"{eq_tag}_low_pp": 100 * b[f"{eq_tag}_low"], f"{eq_tag}_high_pp": 100 * b[f"{eq_tag}_high"],
                     f"{diff_tag}_low_pp": 100 * b[f"{diff_tag}_low"], f"{diff_tag}_high_pp": 100 * b[f"{diff_tag}_high"],
                     "relevance_margin_pp": 100 * margin,
                     "classification": classify_effect((b[f"{eq_tag}_low"], b[f"{eq_tag}_high"]),
                                                       (b[f"{diff_tag}_low"], b[f"{diff_tag}_high"]), margin)})
    summary = pd.DataFrame(rows)
    dataframe_to_csv_atomic(summary, out / "cross_input_effects.csv", index=False)
    with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
        print(summary.to_string(index=False))
    print(f"Geschrieben nach: {out}")

if __name__ == "__main__":
    main()