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
#   03_Modellentwicklung/scripts/generate_golden_vectors.py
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
import json
import shutil
import sys
import numpy as np
import pandas as pd
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.dataset import load_experiment_index
from src.tflite_tools import write_golden_vectors
from src.utils import ensure_dir, json_dump, load_config, configured_variants
CLASSES = ("screw", "nut", "washer")
MODEL_FILES = {"FP32": "fp32.tflite", "PTQ": "int8_ptq.tflite", "QAT": "int8_qat.tflite"}

def _verify_reference_predictions(npz_path, validation_predictions, variant, method,
                                  threshold, fp32_tolerance, expected_total):
    rows = validation_predictions[
        (validation_predictions["input_variant"] == variant)
        & (validation_predictions["method"] == method)
    ]
    if rows.empty or rows["image_id"].duplicated().any():
        raise RuntimeError(f"Fehlende/doppelte Validierungsvorhersagen: {variant}/{method}")
    rows = rows.set_index("image_id", verify_integrity=True)
    with np.load(npz_path, allow_pickle=False) as vectors:
        ids = vectors["image_id"].astype(str).tolist()
        reference = vectors["output_probability"].astype(np.float32)
    if len(ids) != int(expected_total) or len(set(ids)) != len(ids):
        raise RuntimeError(f"Golden Vectors nicht eindeutig/vollständig: {variant}/{method}")
    if reference.shape != (len(ids), len(CLASSES)) or any(i not in rows.index for i in ids):
        raise RuntimeError(f"Golden Vectors/Validierung stimmen nicht überein: {variant}/{method}")
    recorded = rows.loc[ids, [f"p_{name}" for name in CLASSES]].to_numpy(dtype=np.float32)
    if not (np.isfinite(recorded).all() and np.isfinite(reference).all()):
        raise RuntimeError(f"Nicht-endliche Ausgabewerte: {variant}/{method}")
    max_difference = float(np.max(np.abs(recorded - reference)))
    disagreements = int(np.count_nonzero(
        (recorded >= threshold) != (reference >= threshold)
    ))
    tolerance = float(fp32_tolerance) if method == "FP32" else 1e-6
    if max_difference > tolerance or disagreements:
        raise RuntimeError(
            f"Golden Vectors und PC-Validierung widersprechen sich: {variant}/{method}: "
            f"max_diff={max_difference:.8g}, tolerance={tolerance}, "
            f"decision_disagreements={disagreements}"
        )
    return {"max_abs_probability_difference": max_difference,
            "decision_disagreements": disagreements, "tolerance": tolerance,
            "compared_images": len(ids)}

def generate(root, dataset, cfg):
    summary = root / "seed_summary"
    info = json.loads((summary / "selected_seed.json").read_text())
    int8 = json.loads((summary / "int8_selection.json").read_text())["selected_int8_method"]
    chosen = root / info["selected_run_dir"]
    if not (chosen / "COMPLETED.json").is_file():
        raise RuntimeError("Repraesentativer Seed ist nicht abgeschlossen")
    index = load_experiment_index(dataset, cfg)
    vcfg = cfg["verification"]
    reference = index.frame[(index.frame.split == vcfg["required_split"]) &
                            index.frame.verification].sort_values("image_id").reset_index(drop=True)
    if len(reference) != int(vcfg["expected_total"]):
        raise ValueError(f"Unerwartete Zahl Verifikationsbilder: {len(reference)}")
    dest = ensure_dir(summary / "golden_vectors")
    mcu = ensure_dir(summary / "mcu_models")
    validation_predictions = pd.read_csv(chosen / "predictions" / "validation.csv")
    descriptions, deployment, aliases = {}, {}, {}
    selected_seed = int(info["selected_seed"])
    width, height = int(cfg["input"]["width"]), int(cfg["input"]["height"])
    for variant, bit_depth in configured_variants(cfg):
        for method, filename in MODEL_FILES.items():
            model = chosen / "models" / variant / filename
            if not model.is_file():
                raise RuntimeError(f"TFLite-Modell fehlt: {model}")
            key = f"{variant}_{method}"
            ref = write_golden_vectors(key, model, reference, bit_depth,
                                       int(vcfg["golden_vectors_per_state"]), dest / f"{key}.npz")
            consistency = _verify_reference_predictions(
                dest / f"{key}.npz", validation_predictions, variant, method,
                float(cfg["experiment"]["threshold"]), float(vcfg["fp32_output_tolerance"]),
                int(vcfg["expected_total"]))
            descriptions[key] = {
                **ref,
                "validation_consistency": consistency,
                "model_path": (Path("..") / info["selected_run_dir"] / "models" / variant / filename).as_posix(),
                "path": f"golden_vectors/{key}.npz",
            }
        for method, filename in MODEL_FILES.items():
            key = f"{variant}_{method}"
            source = chosen / "models" / variant / filename
            target = mcu / f"{key}.tflite"
            shutil.copy2(source, target)
            deployment[key] = {
                "file": f"mcu_models/{target.name}",
                "source_file": f"{info['selected_run_dir']}/models/{variant}/{filename}",
                "seed": selected_seed, "input_variant": variant, "method": method,
                "width": width, "height": height, "model_bytes": target.stat().st_size,
                "golden_vectors": f"golden_vectors/{key}.npz",
                "exploratory": variant == "4bit_dithered",
            }
        alias = mcu / f"{variant}_INT8.tflite"
        shutil.copy2(mcu / f"{variant}_{int8}.tflite", alias)
        aliases[f"{variant}_INT8"] = {
            "file": f"mcu_models/{alias.name}", "alias_of": f"{variant}_{int8}",
        }
    cross_deployment = {}
    if width == 96 and height == 96:
        for source_variant in ('4bit_round', '4bit_cut'):
            for method, filename in MODEL_FILES.items():
                base_key = f'8bit_{method}'
                cross_key = f'8bit_{method}_on_{source_variant}'
                path = dest / f'{cross_key}.npz'
                ref = write_golden_vectors(cross_key, chosen / 'models' / '8bit' / filename,
                                           reference, source_variant,
                                           int(vcfg['golden_vectors_per_state']), path)
                with np.load(path, allow_pickle=False) as vectors, \
                     np.load(dest / f'{source_variant}_{method}.npz', allow_pickle=False) as regular:
                    for field in ('image_id', 'state', 'input_u8'):
                        if not np.array_equal(vectors[field], regular[field]):
                            raise RuntimeError(f'Kreuzversuch weicht ab: {cross_key}/{field}')
                descriptions[cross_key] = {
                    **ref, 'model_path': descriptions[base_key]['model_path'],
                    'path': f'golden_vectors/{cross_key}.npz',
                    'cross_input': True, 'model_variant': '8bit',
                    'source_variant': source_variant, 'retraining': False, 'recalibration': False,
                }
                cross_deployment[f'8bit_{method}_on_{source_variant}'] = {
                    'model_key': base_key, 'golden_vectors': f'golden_vectors/{cross_key}.npz',
                    'input_bit_depth': 4, 'input_variant': source_variant,
                    'source_model_bits': 8, 'method': method, 'resolution': [width, height],
                    'unchanged_model': True,
                }
                reverse_key = f'{source_variant}_{method}_on_8bit'
                reverse_path = dest / f'{reverse_key}.npz'
                reverse_ref = write_golden_vectors(
                    reverse_key, chosen / 'models' / source_variant / filename,
                    reference, 8, int(vcfg['golden_vectors_per_state']), reverse_path)
                descriptions[reverse_key] = {
                    **reverse_ref,
                    'model_path': descriptions[f'{source_variant}_{method}']['model_path'],
                    'path': f'golden_vectors/{reverse_key}.npz',
                    'cross_input': True, 'model_variant': source_variant,
                    'source_variant': '8bit', 'retraining': False, 'recalibration': False,
                }
                cross_deployment[reverse_key] = {
                    'model_key': f'{source_variant}_{method}',
                    'golden_vectors': f'golden_vectors/{reverse_key}.npz',
                    'input_bit_depth': 8, 'input_variant': '8bit',
                    'source_model_bits': 4, 'method': method, 'resolution': [width, height],
                    'unchanged_model': True,
                }
    legacy_source = mcu / f'4bit_round_{int8}.tflite'
    legacy_target = mcu / '4bit_INT8.tflite'
    shutil.copy2(legacy_source, legacy_target)
    aliases['4bit_INT8'] = {'file': f'mcu_models/{legacy_target.name}',
                           'alias_of': f'4bit_round_{int8}'}
    json_dump({
        "representative_seed": info["selected_seed"],
        "seed_selection_mode": info.get("selection_mode", "own_validation_median"),
        "local_validation_median_seed": info.get("validation_median_seed", info["selected_seed"]),
        "selected_int8_method": int8,
        "selection_source": "seed_summary/selected_seed.json, seed_summary/int8_selection.json (nur Validierung)",
        "main_variants": [f"{variant}_{method}" for variant in ('8bit', '4bit_round', '4bit_cut') for method in MODEL_FILES],
        "exploratory_variants": [key for key, value in deployment.items() if value["exploratory"]],
        "threshold": cfg["experiment"]["threshold"],
        "class_order": ["screw", "nut", "washer"],
        "input_encoding": "int8 = u8 - 128 (scale 1/128, zero_point 0); FP32: (u8 - 128) / 128",
        "four_bit_reconstruction": {'4bit_round': '17*q', '4bit_cut': '16*q+8', '4bit_dithered': '17*q'},
        "reference_runtime": "TFLite BUILTIN_REF; Abgleich mit ESP-NN auf dem Zielgeraet separat",
        "int8_max_output_difference_lsb": vcfg["int8_output_tolerance_lsb"],
        "fp32_max_abs_difference": vcfg["fp32_output_tolerance"],
        "require_same_decisions": vcfg["require_same_binary_decisions"],
        "mcu_models": deployment,
        "cross_input_variants": cross_deployment,
        "compatibility_aliases": aliases,
        "vectors": descriptions,
    }, summary / "golden_vectors_manifest.json")
    print(f"Golden Vectors: {len(descriptions)} Konfigurationen, Seed {info['selected_seed']}, INT8 = {int8}")
    print(f"MCU-Modelle (echte Verfahren): {sorted(deployment)}")
    print(f"Kompatibilitaetsnamen (*_INT8): {sorted(aliases)}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--dataset", required=True)
    args = parser.parse_args()
    root = Path(args.output_root).resolve()
    generate(root, Path(args.dataset).resolve(), load_config(root / "experiment.yaml"))

if __name__ == "__main__":
    main()