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
#   03_Modellentwicklung/scripts/aggregate_seeds.py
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
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from scipy.stats import t as student_t
from src import eingang
from src.metrics import (classify_effect, crossed_seed_group_bootstrap, decision_flips,
                         evaluate_predictions, proper_scores)
from src.utils import (configured_variants, dataframe_to_csv_atomic, ensure_dir, json_dump,
                       load_config)

METHODS = ("FP32", "PTQ", "QAT")
MODEL_FILES = {"FP32": "fp32.tflite", "PTQ": "int8_ptq.tflite", "QAT": "int8_qat.tflite"}
METRICS = ("macro_f1", "micro_f1", "exact_match_accuracy_8_states", "f1_screw", "f1_nut", "f1_washer")
LABELS = ["state", "split", "group_id", "filename"]
SCORES = ["p_screw", "p_nut", "p_washer"]
DECISIONS = ["pred_screw", "pred_nut", "pred_washer"]

def _stats(values):
    vals = np.asarray(values, dtype=float)
    if len(vals) < 2 or not np.isfinite(vals).all():
        raise ValueError("Unvollstaendige oder ungueltige Ergebnisse")
    mean, sd = float(vals.mean()), float(vals.std(ddof=1))
    half = float(student_t.ppf(0.975, len(vals) - 1) * sd / np.sqrt(len(vals)))
    return dict(n_seeds=len(vals), mean=mean, sd=sd, seed_t_ci95_low=mean - half,
                seed_t_ci95_high=mean + half, min=float(vals.min()), max=float(vals.max()),
                positive_seeds=int(np.sum(vals > 1e-12)), negative_seeds=int(np.sum(vals < -1e-12)))

def _read_predictions(path):
    return pd.read_csv(path, dtype={"image_id": str, "state": str, "group_id": str, "filename": str})

def _validate_run(run, metrics, cfg, variants, reference):
    threshold = float(cfg["experiment"]["threshold"])
    tables = {}
    for split, n in (("validation", int(cfg["protocol"]["expected_validation"])),
                     ("test", int(cfg["protocol"]["expected_test"]))):
        predictions = _read_predictions(run / "predictions" / f"{split}.csv")
        pairs = set(map(tuple, predictions[["input_variant", "method"]].itertuples(index=False, name=None)))
        if pairs != {(v, m) for v in variants for m in METHODS}:
            raise ValueError(f"Modellpaare in Vorhersagen unvollstaendig: {run}/{split}")
        if (len(predictions) != n * len(pairs)
                or predictions.duplicated(["input_variant", "method", "image_id"]).any()):
            raise ValueError(f"Fehlende/doppelte Modell-Bild-Kombinationen: {run}/{split}")
        base = (predictions[(predictions.input_variant == "8bit") & (predictions.method == "FP32")]
                .set_index("image_id").sort_index()[LABELS])
        if not base["split"].eq(split).all():
            raise ValueError(f"Falsche Splitmarkierungen: {run}/{split}")
        if reference.get(split) is not None and not base.equals(reference[split]):
            raise ValueError(f"Bildidentitaeten/Zustaende/Gruppen zwischen Seeds verschieden: {run}/{split}")
        reference.setdefault(split, base)
        for (variant, method), group in predictions.groupby(["input_variant", "method"]):
            values = group.set_index("image_id").sort_index()
            if len(values) != n or not values[LABELS].equals(base):
                raise ValueError(f"Ungepaarte Bild-IDs: {run}/{split}/{variant}/{method}")
            probabilities = values[SCORES].to_numpy(dtype=float)
            if not np.isfinite(probabilities).all() or (probabilities < -1e-6).any() or (probabilities > 1 + 1e-6).any():
                raise ValueError(f"Ungueltige Klassenwerte: {run}/{split}/{variant}/{method}")
            if not np.array_equal((probabilities >= threshold).astype(int), values[DECISIONS].to_numpy(dtype=int)):
                raise ValueError(f"Entscheidungsschwelle inkonsistent: {run}/{split}/{variant}/{method}")
            recorded = metrics[(metrics.input_variant == variant) & (metrics.method == method) & (metrics.split == split)]
            if len(recorded) != 1:
                raise ValueError(f"Metrik fehlt/doppelt: {run}/{split}/{variant}/{method}")
            score = evaluate_predictions(values.reset_index(), probabilities, threshold)
            for key in ("macro_f1", "micro_f1", "exact_match_accuracy_8_states"):
                if not np.isclose(float(recorded.iloc[0][key]), float(score[key]), rtol=1e-9, atol=1e-9):
                    raise ValueError(f"{key} passt nicht zu den Vorhersagen: {run}/{split}/{variant}/{method}")
        tables[split] = predictions
    return tables

def load_series(root):
    incomplete = [p.parent for status in ("RUNNING.json", "FAILED.json") for p in root.glob(f"*/{status}")]
    if incomplete:
        raise ValueError(f"Unvollstaendige/fehlgeschlagene Laeufe im Serienordner: {incomplete}")
    cfg = load_config(root / "experiment.yaml")
    variants = tuple(name for name, _ in configured_variants(cfg))
    budget = cfg["training"]
    reference, runs = {}, []
    for status in sorted(root.glob("*/COMPLETED.json")):
        run = status.parent
        seed = int(json.loads((run / "run_seed.json").read_text())["seed"])
        metrics = pd.read_csv(run / "metrics.csv")
        protocol = pd.read_csv(run / "protocol.csv")
        tables = _validate_run(run, metrics, cfg, variants, reference)
        if set(protocol.input_variant) != set(variants) or len(protocol) != len(variants):
            raise ValueError(f"Protokoll unvollstaendig: {run}")
        for column, epochs in (("head_epochs_run", budget["head_epochs"]),
                               ("finetune_epochs_run", budget["finetune_epochs"]),
                               ("final_fp32_epochs_run", budget["final_epochs"]),
                               ("final_qat_epochs_run", budget["final_epochs"])):
            if not protocol[column].eq(int(epochs)).all():
                raise ValueError(f"Fixes Epochenbudget verletzt: {run}/{column}")
        fingerprint_cols = [c for c in protocol.columns if c.startswith("shuffle_fingerprint_")]
        if protocol[fingerprint_cols].nunique().max() != 1:
            raise ValueError(f"Bildreihenfolge zwischen Varianten verschieden: {run}")
        n_train = int(cfg["protocol"]["expected_train"])
        if not ((protocol.training_original_images == n_train) & (protocol.training_augmented_images == n_train)
                & (protocol.training_samples_total == 2 * n_train)).all():
            raise ValueError(f"Unerwartete Trainingsansichten: {run}")
        audit = json.loads((run / "training_protocol_check.json").read_text())
        if not audit.get("passed") or audit.get("design") != "fp32_ptq_qat_equal_budget":
            raise ValueError(f"Kein bestandener Budgetnachweis: {run}")
        models_json = json.loads((run / "models" / "models.json").read_text())
        manifest = models_json["models"]
        qat_checks = models_json.get("qat_tflite_consistency")
        if qat_checks is not None and (set(qat_checks) != set(variants)
                                       or not all(c.get("passed") for c in qat_checks.values())):
            raise ValueError(f"QAT-Prüfung Keras gegen TFLite fehlt oder nicht bestanden: {run}")
        if set(manifest) != {f"{v}_{m}" for v in variants for m in METHODS}:
            raise ValueError(f"Exportmanifest unvollstaendig: {run}")
        for variant in variants:
            for method, filename in MODEL_FILES.items():
                model = run / "models" / variant / filename
                info = manifest[f"{variant}_{method}"]
                if (not model.is_file() or info["file"] != f"models/{variant}/{filename}"
                        or int(info["bytes"]) != model.stat().st_size
                        or info["input_shape"] != list(eingang.form_tensor()) or info["output_shape"] != [1, 3]):
                    raise ValueError(f"Exportmanifest und Modell widersprechen sich: {model}")
        runs.append(dict(seed=seed, run=run, metrics=metrics, tables=tables, qat_checks=qat_checks,
                         qat_repairs=models_json.get("qat_bias_repair"),
                         calibration=pd.read_csv(run / "calibration_images.csv"),
                         dataset=json.loads((run / "run_seed.json").read_text())["dataset_root"]))
    seeds = {r["seed"] for r in runs}
    expected = {int(cfg["experiment"]["seed"]), *(int(x) for x in cfg["experiment"]["repeat_seeds"])}
    if len(runs) != 5 or seeds != expected:
        raise ValueError(f"Fuenf dokumentierte Hauptseeds erforderlich, gefunden: {sorted(seeds)}")
    if any(not r["calibration"].equals(runs[0]["calibration"]) for r in runs):
        raise ValueError("Kalibrierbilder unterscheiden sich zwischen Seeds")
    if len({r["dataset"] for r in runs}) != 1:
        raise ValueError("Datensatzpfade der Seeds unterscheiden sich")
    return cfg, variants, sorted(runs, key=lambda r: r["seed"])

def select_int8_method(runs, cfg):
    candidates = list(cfg["quantization"]["int8_candidates"])
    selection_variants = list(cfg["quantization"]["int8_selection_variants"])
    if set(selection_variants) != {"8bit", "4bit_round", "4bit_cut"}:
        raise ValueError("INT8-Auswahl erwartet exakt die drei Haupt-Eingangsvarianten")
    rows = []
    for r in runs:
        val_scores = proper_scores(r["tables"]["validation"])
        for variant in selection_variants:
            for method in candidates:
                m = r["metrics"]
                f1 = float(m[(m.input_variant == variant) & (m.method == method) & (m.split == "validation")].macro_f1.iloc[0])
                bce = float(val_scores[(val_scores.input_variant == variant) & (val_scores.method == method)].bce.iloc[0])
                rows.append(dict(seed=r["seed"], input_variant=variant, method=method,
                                 validation_macro_f1=f1, validation_bce=bce))
    frame = pd.DataFrame(rows)
    frame['weight'] = frame.input_variant.map({'8bit': 0.5, '4bit_round': 0.25, '4bit_cut': 0.25})
    pooled = frame.assign(weighted_f1=frame.validation_macro_f1 * frame.weight,
                          weighted_bce=frame.validation_bce * frame.weight).groupby('method')[['weighted_f1', 'weighted_bce']].sum() / len(runs)
    pooled = pooled.rename(columns={'weighted_f1': 'validation_macro_f1', 'weighted_bce': 'validation_bce'})
    f1_values = pooled.validation_macro_f1
    if abs(f1_values["QAT"] - f1_values["PTQ"]) > 1e-12:
        chosen, decided_by = f1_values.idxmax(), "validation_macro_f1"
    elif abs(pooled.validation_bce["QAT"] - pooled.validation_bce["PTQ"]) > 1e-12:
        chosen, decided_by = pooled.validation_bce.idxmin(), "validation_bce (Gleichstand Macro-F1)"
    else:
        chosen, decided_by = "PTQ", "Regel bei vollstaendigem Gleichstand"
    per_variant = (frame.groupby(["input_variant", "method"]).validation_macro_f1.mean()
                   .unstack().idxmax(axis=1).to_dict())
    return {
        "selected_int8_method": chosen,
        "decided_by": decided_by,
        "rule": ("hoeherer gewichteter Validierungs-Macro-F1 ueber 8 Bit, 4 Bit Round/Cut und 5 Seeds; "
                 "Gleichstand -> niedrigeres Validierungs-BCE; erneuter Gleichstand -> PTQ"),
        "pooled_validation": pooled.reset_index().to_dict(orient="records"),
        "per_variant_preference_info_only": per_variant,
        "per_seed": frame.to_dict(orient="records"),
        "uses_test_data": False,
    }

def contrast_definitions(variants, int8):
    primary = {}
    for method in METHODS:
        for v in ('4bit_round', '4bit_cut'):
            primary[f'8bit_minus_{v}/{method}'] = [(1, '8bit', method), (-1, v, method)]
            primary[f'{v}_minus_8bit/{method}'] = [(1, v, method), (-1, '8bit', method)]
        primary[f'cut_minus_round/{method}'] = [(1, '4bit_cut', method), (-1, '4bit_round', method)]
    for method in ('PTQ', 'QAT'):
        for variant in ('8bit', '4bit_round', '4bit_cut'):
            primary[f'{variant}/{method}_minus_FP32'] = [
                (1, variant, method), (-1, variant, 'FP32')]
        for variant in ('4bit_round', '4bit_cut'):
            primary[f'interaction_{variant}_x_{method.lower()}_minus_fp32'] = [
                (1, variant, method), (-1, variant, 'FP32'),
                (-1, '8bit', method), (1, '8bit', 'FP32')]
    methods = {}
    for variant in ('8bit', '4bit_round', '4bit_cut'):
        methods[f'{variant}/QAT_minus_PTQ'] = [
            (1, variant, 'QAT'), (-1, variant, 'PTQ')]
    for variant in ('4bit_round', '4bit_cut'):
        methods[f'interaction_{variant}_x_qat_minus_ptq'] = [
            (1, variant, 'QAT'), (-1, variant, 'PTQ'),
            (-1, '8bit', 'QAT'), (1, '8bit', 'PTQ')]
    dither = {}
    if '4bit_dithered' in variants:
        for method in METHODS:
            dither[f'dithered_minus_round/{method}'] = [
                (1, '4bit_dithered', method), (-1, '4bit_round', method)]
            dither[f'8bit_minus_dithered/{method}'] = [
                (1, '8bit', method), (-1, '4bit_dithered', method)]
        for method in ('PTQ', 'QAT'):
            dither[f'4bit_dithered/{method}_minus_FP32'] = [
                (1, '4bit_dithered', method), (-1, '4bit_dithered', 'FP32')]
    return {'primary': primary, 'methods': methods, 'dithering': dither}

def aggregate(root, out, mcu_seed=None):
    cfg, variants, runs = load_series(root)
    out = ensure_dir(out)
    selection = select_int8_method(runs, cfg)
    int8 = selection["selected_int8_method"]
    json_dump(selection, out / "int8_selection.json")
    lookup, by_seed = {}, []
    for r in runs:
        for row in r["metrics"].itertuples(index=False):
            values = {name: float(getattr(row, name)) for name in METRICS}
            lookup[(r["seed"], row.input_variant, row.method, row.split)] = values
            by_seed.append(dict(seed=r["seed"], input_variant=row.input_variant, method=row.method,
                                split=row.split, **values))
    results = pd.DataFrame(by_seed).sort_values(["seed", "input_variant", "method", "split"])
    dataframe_to_csv_atomic(results, out / "results_by_seed.csv", index=False)
    summary = [dict(type="metric", name=f"{v}/{m}/{s}", measure=measure, **_stats(g[measure]))
               for (v, m, s), g in results.groupby(["input_variant", "method", "split"])
               for measure in METRICS]
    groups = contrast_definitions(variants, int8)
    all_contrasts = {name: terms for block in groups.values() for name, terms in block.items()}
    per_seed = [dict(seed=r["seed"], contrast=name,
                     difference=sum(c * lookup[(r["seed"], v, m, "test")]["macro_f1"] for c, v, m in terms))
                for r in runs for name, terms in all_contrasts.items()]
    per_seed = pd.DataFrame(per_seed)
    dataframe_to_csv_atomic(per_seed, out / "contrasts_by_seed.csv", index=False)
    ex, analysis = cfg["experiment"], cfg["analysis"]
    boot = crossed_seed_group_bootstrap(
        [(r["seed"], r["tables"]["test"]) for r in runs], all_contrasts,
        n_resamples=int(ex["bootstrap_resamples"]),
        seed=int(ex["seed"]) + int(ex["crossed_bootstrap_seed_offset"]),
        threshold=float(ex["threshold"]),
        ci_levels=(float(analysis["equivalence_ci_level"]), float(analysis["difference_ci_level"])),
    )
    margin = float(analysis["equivalence_margin_pp"]) / 100.0
    eq_tag = f"ci{int(round(100 * float(analysis['equivalence_ci_level'])))}"
    diff_tag = f"ci{int(round(100 * float(analysis['difference_ci_level'])))}"
    effect_rows = []
    for block, contrasts in groups.items():
        for name in contrasts:
            stats = _stats(per_seed[per_seed.contrast == name].difference)
            b = boot[name]
            if not np.isclose(stats["mean"], b["point_estimate"], atol=1e-9, rtol=0):
                raise ValueError(f"Bootstrap-Punktschaetzer weicht ab: {name}")
            effect_rows.append({
                "block": block, "contrast": name, "n_seeds": stats["n_seeds"],
                "delta_pp": 100 * stats["mean"], "seed_sd_pp": 100 * stats["sd"],
                f"{eq_tag}_low_pp": 100 * b[f"{eq_tag}_low"], f"{eq_tag}_high_pp": 100 * b[f"{eq_tag}_high"],
                f"{diff_tag}_low_pp": 100 * b[f"{diff_tag}_low"], f"{diff_tag}_high_pp": 100 * b[f"{diff_tag}_high"],
                "positive_seeds": stats["positive_seeds"], "negative_seeds": stats["negative_seeds"],
                "relevance_margin_pp": 100 * margin,
                "classification": classify_effect((b[f"{eq_tag}_low"], b[f"{eq_tag}_high"]),
                                                  (b[f"{diff_tag}_low"], b[f"{diff_tag}_high"]), margin),
            })
            summary.append(dict(type="contrast", name=name, measure="macro_f1_difference", **stats))
    effects = pd.DataFrame(effect_rows)
    dataframe_to_csv_atomic(effects[effects.block == "primary"], out / "main_effects.csv", index=False)
    dataframe_to_csv_atomic(effects[effects.block == "methods"], out / "method_effects.csv", index=False)
    if groups["dithering"]:
        dataframe_to_csv_atomic(effects[effects.block == "dithering"], out / "dithering_effects.csv", index=False)
    dataframe_to_csv_atomic(pd.DataFrame(summary), out / "statistics.csv", index=False)
    matrix = []
    for variant in variants:
        for method in METHODS:
            values = results[(results.input_variant == variant) &
                             (results.method == method) & (results.split == "test")].macro_f1
            s = _stats(values)
            matrix.append(dict(input_variant=variant,
                               model_precision="FP32" if method == "FP32" else "INT8",
                               method=method, exploratory=variant == "4bit_dithered",
                               n_seeds=s["n_seeds"], macro_f1_percent=100 * s["mean"],
                               sd_pp=100 * s["sd"],
                               seed_t_ci95_low_percent=100 * s["seed_t_ci95_low"],
                               seed_t_ci95_high_percent=100 * s["seed_t_ci95_high"]))
    matrix = pd.DataFrame(matrix)
    dataframe_to_csv_atomic(matrix[~matrix.exploratory].copy(), out / "main_matrix.csv", index=False)
    if matrix.exploratory.any():
        dataframe_to_csv_atomic(matrix[matrix.exploratory].copy(), out / "dithering_matrix.csv", index=False)
    if all(r["qat_checks"] is not None for r in runs):
        rows = []
        for r in runs:
            for variant in variants:
                check = r["qat_checks"][variant]
                repair = (r["qat_repairs"] or {}).get(variant, {})
                rows.append(dict(seed=r["seed"], input_variant=variant,
                                 bias_channels_repaired=len(repair.get("patched", [])),
                                 keras_label_accuracy_percent=check["keras_label_accuracy_percent"],
                                 tflite_label_accuracy_percent=check["tflite_label_accuracy_percent"],
                                 accuracy_difference_pp=check["accuracy_difference_pp"],
                                 decision_disagreement_rate=check["decision_disagreement_rate"],
                                 mean_abs_probability_difference=check["mean_abs_probability_difference"]))
        dataframe_to_csv_atomic(pd.DataFrame(rows), out / "qat_export_checks.csv", index=False)
    scores = pd.concat([proper_scores(r["tables"]["test"]).assign(seed=r["seed"]) for r in runs])
    proper = scores.groupby(["input_variant", "method"])[["bce", "brier"]].agg(["mean", "std"])
    proper.columns = [f"{metric}_{stat}" for metric, stat in proper.columns]
    dataframe_to_csv_atomic(proper.reset_index(), out / "proper_scores_test.csv", index=False)
    flips = pd.DataFrame([dict(seed=r["seed"], **decision_flips(r["tables"]["test"], v, a, b))
                          for r in runs for v in variants
                          for a, b in (("FP32", "PTQ"), ("FP32", "QAT"), ("PTQ", "QAT"))])
    dataframe_to_csv_atomic(flips.groupby(["input_variant", "reference", "compared"])
                            .mean(numeric_only=True).drop(columns="seed").reset_index(),
                            out / "decision_flips_test.csv", index=False)
    core_weights = {'8bit': 0.5, '4bit_round': 0.25, '4bit_cut': 0.25}
    scores_val = [dict(seed=r['seed'], score=float(sum(
        core_weights[v] * lookup[(r['seed'], v, m, 'validation')]['macro_f1'] / len(METHODS)
        for v in core_weights for m in METHODS)))
        for r in runs]
    scores_val = pd.DataFrame(scores_val)
    median = float(scores_val.score.median())
    scores_val["distance_to_median"] = (scores_val.score - median).abs()
    choice = scores_val.sort_values(["distance_to_median", "seed"]).iloc[0]
    native_median_seed = int(choice.seed)
    selected_seed = native_median_seed if mcu_seed is None else int(mcu_seed)
    if selected_seed not in {r["seed"] for r in runs}:
        raise ValueError(f"MCU-Seed {selected_seed} ist kein Seed dieser Serie")
    chosen = next(r["run"] for r in runs if r["seed"] == selected_seed)
    shared = mcu_seed is not None
    json_dump({
        "selected_seed": selected_seed, "selected_run_dir": chosen.name,
        "criterion": ("Gemeinsamer MCU-Seed aus der 96x96-Validierung (3x3, Medianregel)"
                      if shared else "Median des nach Eingangsbitbreite gewichteten Validierungs-Macro-F1 ueber 8/4 Round/4 Cut x FP32/PTQ/QAT"),
        "selection_mode": "shared_96x96_mcu_seed" if shared else "own_validation_median",
        "validation_median_seed": native_median_seed,
        "selection_variants": ['8bit', '4bit_round', '4bit_cut'],
        "selection_methods": list(METHODS),
        "selection_variant_weights": core_weights,
        "selection_uses_test": False, "tie_break": "kleinerer Seed",
        "candidates": scores_val.to_dict(orient="records"),
    }, out / "selected_seed.json")
    print(f"INT8-Verfahren: {int8} ({selection['decided_by']})")
    print(f"MCU-Referenzseed: {selected_seed}; lokaler Validierungsmedian: {native_median_seed}")
    print(effects[["contrast", "delta_pp", f"{diff_tag}_low_pp", f"{diff_tag}_high_pp", "classification"]].to_string(index=False))
    return chosen

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--mcu-seed", type=int, default=None,
                        help="Optional: MCU-Referenzseed aus dem 96x96-Hauptlauf (128x128-Zusatzvergleich)")
    args = parser.parse_args()
    root = Path(args.output_root).expanduser().resolve()
    aggregate(root, root / "seed_summary", mcu_seed=args.mcu_seed)

if __name__ == "__main__":
    main()