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
#   03_Modellentwicklung/04_zusatzvergleich_dithering/auswerten.py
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
import hashlib
import json
import shutil
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.dataset import load_experiment_index
from src.metrics import classify_effect, crossed_seed_group_bootstrap, evaluate_predictions, proper_scores
from src.pilot_protocol import validate_frozen
from src.utils import dataframe_to_csv_atomic, json_dump, load_config

BASE = ('8bit', '4bit_round', '4bit_cut')
ADDED = ('4bit_dithered', '4bit_cut_dithered')
METHODS = ('FP32', 'PTQ', 'QAT')
FILES = {'FP32': 'fp32.tflite', 'PTQ': 'int8_ptq.tflite', 'QAT': 'int8_qat.tflite'}
PRED_COLS = ('image_id', 'state', 'split', 'group_id', 'part_id', 'placement_id',
             'true_screw', 'true_nut', 'true_washer')

def read_predictions(path, expected, split):
    df = pd.read_csv(path, dtype={'image_id': str, 'group_id': str, 'state': str})
    pairs = {(v, m) for v in expected for m in METHODS}
    observed = set(map(tuple, df[['input_variant', 'method']].itertuples(index=False, name=None)))
    if observed != pairs or df.duplicated(['input_variant', 'method', 'image_id']).any():
        raise ValueError(f'Unerwartete Modellpaare oder doppelte Bildvorhersagen: {path}')
    if not df['split'].eq(split).all():
        raise ValueError(f'Ungueltige Split-Markierung: {path}')
    for _, rows in df.groupby(['input_variant', 'method']):
        if len(rows) != 480:
            raise ValueError(f'Erwartet 480 Bilder je Modell/Split: {path}')
    return df

def compare_identity(first, second, label):
    cols = list(PRED_COLS)
    a = (first[(first.input_variant == BASE[0]) & (first.method == METHODS[0])]
         .set_index('image_id').sort_index()[cols[1:]].astype(str))
    b = (second[(second.input_variant == ADDED[0]) & (second.method == METHODS[0])]
         .set_index('image_id').sort_index()[cols[1:]].astype(str))
    if not a.equals(b):
        raise ValueError(f'Hauptlauf und Zusatzlauf unterscheiden sich in Bildidentitaet/Labels: {label}')
    return len(a)

def check_models(run, variants):
    meta = json.loads((run / 'models' / 'models.json').read_text(encoding='utf-8'))
    manifest = meta['models']
    if set(manifest) != {f'{v}_{m}' for v in variants for m in METHODS}:
        raise ValueError(f'Unvollstaendiges Modellmanifest: {run}')
    for variant in variants:
        for method, file in FILES.items():
            model_path = run / 'models' / variant / file
            if not model_path.is_file() or model_path.stat().st_size != manifest[f'{variant}_{method}']['bytes']:
                raise ValueError(f'Fehlendes oder abweichendes Modell: {model_path}')
    protocol = pd.read_csv(run / 'protocol.csv')
    if set(protocol.input_variant) != set(variants) or len(protocol) != len(variants):
        raise ValueError(f'Unvollstaendiges Trainingsprotokoll: {run}')
    if protocol[[c for c in protocol.columns if c.startswith('shuffle_fingerprint_')]].nunique().max() != 1:
        raise ValueError(f'Unterschiedliche Trainingsreihenfolge: {run}')
    report = json.loads((run / 'training_protocol_check.json').read_text(encoding='utf-8'))
    if not report.get('passed') or report.get('design') != 'fp32_ptq_qat_equal_budget':
        raise ValueError(f'Trainingsbudgetkontrolle fehlgeschlagen: {run}')
    return protocol

def metrics_check(root, predictions, variants, split, threshold):
    recorded = pd.read_csv(root / 'metrics.csv')
    output = []
    for variant in variants:
        for method in METHODS:
            p = predictions[(predictions.input_variant == variant) & (predictions.method == method)]
            probs = p[['p_screw', 'p_nut', 'p_washer']].to_numpy(float)
            score = evaluate_predictions(p, probs, threshold)
            subset = recorded[(recorded.input_variant == variant) & (recorded.method == method)
                              & (recorded.split == split)]
            if len(subset) != 1:
                raise ValueError(f'Metriken fehlen: {root}/{split}/{variant}/{method}')
            for key in ('macro_f1', 'exact_match_accuracy_8_states', 'micro_f1'):
                if not np.isclose(float(subset.iloc[0][key]), score[key], rtol=1e-8, atol=1e-8):
                    raise ValueError(f'Metrik widerspricht Einzelvorhersagen: {root}/{key}')
            output.append({'variant': variant, 'method': method, 'macro_f1': score['macro_f1'],
                           'exact_match': score['exact_match_accuracy_8_states']})
    return output

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--hauptlauf', required=True)
    parser.add_argument('--zusatzlauf', required=True)
    parser.add_argument('--datensatz', required=True)
    a = parser.parse_args()
    haupt, zusatz = Path(a.hauptlauf).resolve(), Path(a.zusatzlauf).resolve()
    cfg = load_config(zusatz / 'uebernommener_plan.yaml')
    index = load_experiment_index(a.datensatz, cfg)
    validate_frozen(cfg, index.frame)
    if (int(cfg['input']['height']), int(cfg['input']['width'])) != (96, 96):
        raise ValueError('Dithering-Zusatzlauf ist nur fuer 96x96 definiert')
    main_cfg = load_config(haupt / 'pilot' / 'frozen_experiment.yaml')
    if main_cfg['training'] != cfg['training'] or main_cfg['quantization'] != cfg['quantization']:
        raise ValueError('Trainings- oder Quantisierungsplan unterscheidet sich vom Hauptvergleich')
    seeds = [int(cfg['experiment']['seed']), *(int(s) for s in cfg['experiment']['repeat_seeds'])]
    if len(set(seeds)) != 5 or not (haupt / 'abgeschlossen.txt').is_file():
        raise ValueError('Hauptvergleich oder Seedbelegung unvollstaendig')
    results = zusatz / 'auswertung'
    results.mkdir(exist_ok=False)
    threshold = float(cfg['experiment']['threshold'])
    series = []
    score_rows = []
    proper_rows = []
    for seed in seeds:
        original = haupt / 'seed_series' / f'seed_{seed}'
        neu = zusatz / 'seed_series' / f'seed_{seed}'
        if not (original / 'COMPLETED.json').is_file() or not (neu / 'COMPLETED.json').is_file():
            raise ValueError(f'Seed nicht abgeschlossen: {seed}')
        original_protocol = check_models(original, BASE)
        neu_protocol = check_models(neu, ADDED)
        for col in ('head_epochs_run', 'finetune_epochs_run', 'final_fp32_epochs_run', 'final_qat_epochs_run',
                    'head_optimizer_steps', 'finetune_optimizer_steps', 'final_fp32_optimizer_steps',
                    'final_qat_optimizer_steps'):
            if not original_protocol[col].eq(neu_protocol[col].iloc[0]).all() or not neu_protocol[col].eq(neu_protocol[col].iloc[0]).all():
                raise ValueError(f'Ungleiches Trainingsbudget: {seed}/{col}')
        for col in [c for c in original_protocol.columns if c.startswith('shuffle_fingerprint_')]:
            if not original_protocol[col].eq(neu_protocol[col].iloc[0]).all():
                raise ValueError(f'Ungleiche Bildreihenfolge: {seed}/{col}')
        for split in ('validation', 'test'):
            old = read_predictions(original / 'predictions' / f'{split}.csv', BASE, split)
            new = read_predictions(neu / 'predictions' / f'{split}.csv', ADDED, split)
            compare_identity(old, new, f'{seed}/{split}')
            table = pd.concat([old, new], ignore_index=True)
            if len(table) != 480 * len(METHODS) * (len(BASE) + len(ADDED)):
                raise ValueError('Unvollstaendiger gepaarter Modellvergleich')
            for row in metrics_check(original, old, BASE, split, threshold):
                score_rows.append({'seed': seed, 'split': split, **row})
            for row in metrics_check(neu, new, ADDED, split, threshold):
                score_rows.append({'seed': seed, 'split': split, **row})
            for row in proper_scores(table).to_dict('records'):
                proper_rows.append({'seed': seed, 'split': split, **row})
            if split == 'test':
                series.append((seed, table))
    pd.DataFrame(score_rows).to_csv(results / 'kennzahlen_seed.csv', index=False)
    pd.DataFrame(proper_rows).to_csv(results / 'probabilistische_kennzahlen.csv', index=False)
    summary = (pd.DataFrame(score_rows).groupby(['split', 'variant', 'method'])
               .agg(macro_f1_mean=('macro_f1', 'mean'), macro_f1_sd=('macro_f1', 'std'),
                    exact_match_mean=('exact_match', 'mean'), exact_match_sd=('exact_match', 'std'))
               .reset_index())
    summary.to_csv(results / 'kennzahlen_mittelwerte.csv', index=False)
    comparisons = {}
    for method in METHODS:
        comparisons[f'round_dithering_minus_round/{method}'] = [
            (1, '4bit_dithered', method), (-1, '4bit_round', method)]
        comparisons[f'cut_dithering_minus_cut/{method}'] = [
            (1, '4bit_cut_dithered', method), (-1, '4bit_cut', method)]
        comparisons[f'cut_dithering_minus_round_dithering/{method}'] = [
            (1, '4bit_cut_dithered', method), (-1, '4bit_dithered', method)]
        comparisons[f'dithering_interaktion_cut_minus_round/{method}'] = [
            (1, '4bit_cut_dithered', method), (-1, '4bit_cut', method),
            (-1, '4bit_dithered', method), (1, '4bit_round', method)]
    stat = cfg['analysis']
    eq, diff = float(stat['equivalence_ci_level']), float(stat['difference_ci_level'])
    samples = int(cfg['experiment']['bootstrap_resamples'])
    boot = crossed_seed_group_bootstrap(series, comparisons, samples,
                                        int(cfg['experiment']['seed']) + int(cfg['experiment']['crossed_bootstrap_seed_offset']) + 41,
                                        threshold, ci_levels=(eq, diff))
    margin = float(stat['equivalence_margin_pp']) / 100
    columns = (f'ci{int(100 * eq)}', f'ci{int(100 * diff)}')
    rows = []
    for key, b in boot.items():
        a90 = (b[f'{columns[0]}_low'], b[f'{columns[0]}_high'])
        a95 = (b[f'{columns[1]}_low'], b[f'{columns[1]}_high'])
        rows.append({'contrast': key, 'delta_macro_f1_pp': 100 * b['point_estimate'],
                     'ci90_low_pp': 100 * a90[0], 'ci90_high_pp': 100 * a90[1],
                     'ci95_low_pp': 100 * a95[0], 'ci95_high_pp': 100 * a95[1],
                     'einordnung': classify_effect(a90, a95, margin)})
    pd.DataFrame(rows).to_csv(results / 'gepaarte_kontraste.csv', index=False)
    selection = json.loads((haupt / 'seed_series' / 'seed_summary' / 'selected_seed.json').read_text())
    seed = int(selection['selected_seed'])
    if seed not in seeds or selection.get('selection_uses_test') is not False:
        raise ValueError('Referenzseed nicht validierungsbasiert ausgewaehlt')
    from src.tflite_tools import write_golden_vectors
    modeldir = results / 'mcu_modelle'
    modeldir.mkdir()
    golden = results / 'golden_vectors'
    golden.mkdir()
    vcfg = cfg['verification']
    frame = index.frame[(index.frame.split == vcfg['required_split']) & index.frame.verification].sort_values('image_id')
    if len(frame) != int(vcfg['expected_total']):
        raise ValueError('Verifikationsbilder fehlen')
    for variant in ADDED:
        modelrun = zusatz / 'seed_series' / f'seed_{seed}'
        for method, filename in FILES.items():
            path = modelrun / 'models' / variant / filename
            target = modeldir / f'{variant}_{method}.tflite'
            shutil.copy2(path, target)
            write_golden_vectors(f'{variant}_{method}', path, frame, variant,
                                 int(vcfg['golden_vectors_per_state']), golden / f'{variant}_{method}.npz')
    json_dump({'source_hauptlauf': str(haupt), 'source_zusatzlauf': str(zusatz),
               'reference_seed': seed, 'training_new_variants_only': list(ADDED),
               'reference_variants_not_retrained': list(BASE),
               'seeds': seeds, 'bootstrap_resamples': samples,
               'comparison_pairs': list(comparisons)}, results / 'metadaten.json')
    (results / 'befund.md').write_text(
        '# Dithering-Zusatzvergleich\n\n'
        'Trainiert wurden ausschließlich `4bit_dithered` (Round + Floyd–Steinberg) und '
        '`4bit_cut_dithered` (Cut + Floyd–Steinberg). Die drei übrigen Varianten stammen unverändert '
        f'aus `{haupt}`. Vergleiche: `gepaarte_kontraste.csv`.\n'
        'Alle fünf Seeds, die Trainingsbudgets und Bildidentitäten wurden geprüft.\n', encoding='utf-8')
    print(f'Abschluss: {results}; ausschliesslich zwei Dithering-Varianten neu trainiert.')

if __name__ == '__main__':
    main()