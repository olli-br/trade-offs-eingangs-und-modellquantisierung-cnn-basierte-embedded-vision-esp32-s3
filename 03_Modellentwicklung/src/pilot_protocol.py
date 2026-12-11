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
#   03_Modellentwicklung/src/pilot_protocol.py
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
import copy
import json
from pathlib import Path
import numpy as np
import pandas as pd

INPUTS = ('8bit', '4bit_round', '4bit_cut')
INPUT_WEIGHTS = {'8bit': 0.5, '4bit_round': 0.25, '4bit_cut': 0.25}
FINAL_METHODS = ('FP32', 'QAT')
PILOT_PROTOCOL_VERSION = 'pilot_protocol_2026_11c'
PARAMS = {
    'training.head_epochs': ('training', 'head_epochs'),
    'training.learning_rate_head': ('training', 'learning_rate_head'),
    'training.finetune_epochs': ('training', 'finetune_epochs'),
    'training.learning_rate_finetune': ('training', 'learning_rate_finetune'),
    'training.final_epochs': ('training', 'final_epochs'),
}
STAGES = ('head', 'finetune', 'final')

def dataset_identity(frame):
    cols = ['image_id', 'split', 'state', 'group_id']
    if any(col not in frame.columns for col in cols):
        raise ValueError('Datensatz: erforderliche Identitaetsspalten fehlen')
    result = frame[cols].astype(str).sort_values(cols).reset_index(drop=True)
    if result['image_id'].duplicated().any():
        raise ValueError('Doppelte Bild-IDs im Datensatz')
    return result

def extended_grid(epochs, factors):
    base = sorted(int(e) for e in epochs)
    extra = [int(round(float(f) * base[-1])) for f in factors]
    return sorted(set(base) | {e for e in extra if e > base[-1]})

def _validate_rows(frame, columns, allowed, label):
    actual = list(frame[columns].itertuples(index=False, name=None))
    if len(actual) != len(allowed) or len(set(actual)) != len(actual) or set(actual) != allowed:
        raise ValueError(f'Pilot-Raster unvollstaendig oder dupliziert: {label}')
    if not np.isfinite(frame.val_loss.to_numpy(float)).all():
        raise ValueError(f'Nicht-endlicher Validierungsverlust im Pilot: {label}')

def _normalise(frame):
    frame = frame.copy()
    for col in ('seed', 'epoch'):
        if col in frame:
            frame[col] = frame[col].astype(int)
    for col in ('variant', 'method', 'phase'):
        if col in frame:
            frame[col] = frame[col].astype(str)
    if 'learning_rate' in frame:
        frame['learning_rate'] = frame['learning_rate'].astype(float)
    return frame

def select_pooled_loss(rows, seeds, epoch_candidates, rates, phase):
    frame = _normalise(pd.DataFrame(rows))
    required = {'phase', 'seed', 'variant', 'learning_rate', 'epoch', 'val_loss'}
    if not required.issubset(frame.columns):
        raise ValueError('Pilotmetriken unvollstaendig')
    frame = frame[frame.phase == phase]
    allowed = {(int(s), v, float(lr), int(ep))
               for s in seeds for v in INPUTS for lr in rates for ep in epoch_candidates}
    _validate_rows(frame, ['seed', 'variant', 'learning_rate', 'epoch'], allowed, phase)
    frame['weighted_loss'] = frame.val_loss * frame.variant.map(INPUT_WEIGHTS)
    aggregated = (frame.groupby(['learning_rate', 'epoch'], as_index=False)
                  .agg(weighted_sum=('weighted_loss', 'sum'), n=('val_loss', 'size')))
    if not aggregated.n.eq(len(seeds) * len(INPUTS)).all():
        raise ValueError('Pilot-Varianten nicht ausgeglichen')
    aggregated['mean_val_loss'] = aggregated.weighted_sum / len(seeds)
    aggregated = aggregated.drop(columns='weighted_sum')
    aggregated = aggregated.sort_values(['mean_val_loss', 'epoch', 'learning_rate'],
                                        kind='mergesort').reset_index(drop=True)
    best = aggregated.iloc[0]
    return {
        'learning_rate': float(best.learning_rate),
        'epochs': int(best.epoch),
        'mean_validation_binary_crossentropy': float(best.mean_val_loss),
        'winner_at_upper_epoch_boundary': int(best.epoch) == max(epoch_candidates),
        'all_candidate_scores': aggregated.drop(columns='n').to_dict(orient='records'),
    }

def select_final_epochs(rows, seeds, epoch_candidates):
    frame = _normalise(pd.DataFrame(rows))
    required = {'method', 'seed', 'variant', 'epoch', 'val_loss'}
    if not required.issubset(frame.columns):
        raise ValueError('Pilotmetriken der Abschlussphase unvollstaendig')
    allowed = {(m, int(s), v, int(ep)) for m in FINAL_METHODS for s in seeds
               for v in INPUTS for ep in epoch_candidates}
    _validate_rows(frame, ['method', 'seed', 'variant', 'epoch'], allowed, 'final')
    frame['weighted_loss'] = frame.val_loss * frame.variant.map(INPUT_WEIGHTS)
    aggregated = (frame.groupby('epoch', as_index=False)
                  .agg(weighted_sum=('weighted_loss', 'sum')))
    aggregated['mean_val_loss'] = aggregated.weighted_sum / (len(seeds) * len(FINAL_METHODS))
    aggregated = (aggregated.drop(columns='weighted_sum')
                  .sort_values(['mean_val_loss', 'epoch'], kind='mergesort')
                  .reset_index(drop=True))
    best = aggregated.iloc[0]
    return {
        'epochs': int(best.epoch),
        'mean_validation_binary_crossentropy': float(best.mean_val_loss),
        'winner_at_upper_epoch_boundary': int(best.epoch) == max(epoch_candidates),
        'all_candidate_scores': aggregated.to_dict(orient='records'),
    }

def stage_selection(stage, rows, seeds, epochs, rates=None):
    if stage == 'final':
        return select_final_epochs(rows, seeds, epochs)
    return select_pooled_loss(rows, seeds, epochs, rates, stage)

def check_shuffle_fingerprints(rows, stage):
    frame = pd.DataFrame(rows)
    if 'shuffle_fingerprint' not in frame:
        raise ValueError(f'Shuffle-Fingerabdruck fehlt: {stage}')
    distinct = frame.groupby('seed').shuffle_fingerprint.nunique()
    if not distinct.eq(1).all():
        raise RuntimeError(f'Unterschiedliche Bildreihenfolgen innerhalb einer Pilotstufe: {stage}')
    return True

def candidate_diagnostics(rows, keys, unit_cols):
    frame = _normalise(pd.DataFrame(rows))
    frame['unit'] = frame[unit_cols].astype(str).agg('|'.join, axis=1)
    pivot = frame.pivot_table(index=keys, columns='unit', values='val_loss')
    n_units = pivot.shape[1]
    unit_weights = np.array([INPUT_WEIGHTS[c.split('|')[1]] for c in pivot.columns], dtype=float)
    table = pd.DataFrame({'mean': pivot.mul(unit_weights, axis=1).sum(axis=1) / (unit_weights.sum()),
                          'sd': pivot.std(axis=1, ddof=1)})
    table['se'] = table['sd'] / np.sqrt(n_units)
    order = table['mean'].sort_values(kind='mergesort').index
    best = order[0]
    diffs = pivot.sub(pivot.loc[best], axis=1)
    table['paired_diff_to_best'] = diffs.mean(axis=1)
    table['paired_diff_sd'] = diffs.std(axis=1, ddof=1)
    table['units_best_better'] = (diffs > 0).sum(axis=1)
    per_variant = {}
    for variant in INPUTS:
        means = frame[frame.variant == variant].groupby(keys).val_loss.mean()
        table[f'mean_{variant}'] = means
        per_variant[variant] = _plain(means.idxmin())
    table['gap_4bit_minus_8bit'] = (table['mean_4bit_round'] + table['mean_4bit_cut']) / 2 - table['mean_8bit']
    limit = table.loc[best, 'mean'] + table.loc[best, 'se']
    within = table[table['mean'] <= limit].reset_index()
    sort_cols = ['epoch'] + [k for k in keys if k != 'epoch']
    one_se = within.sort_values(sort_cols).iloc[0]
    runner_up = order[1] if len(order) > 1 else None
    if runner_up is not None:
        d = float(table.loc[runner_up, 'paired_diff_to_best'])
        sd = float(table.loc[runner_up, 'paired_diff_sd'])
        t_value = d / (sd / np.sqrt(n_units)) if sd > 0 else float('inf')
    else:
        d = t_value = None
    gap = table['gap_4bit_minus_8bit']
    table = table.loc[order].reset_index()
    return {
        'units': int(n_units),
        'winner': _plain(best),
        'runner_up': _plain(runner_up) if runner_up is not None else None,
        'runner_up_paired_difference': d,
        'runner_up_paired_t': t_value,
        'winner_clearly_separated': bool(t_value is not None and t_value >= 2),
        'one_standard_error_choice': _plain(tuple(int(one_se[k]) if k == 'epoch' else float(one_se[k]) for k in keys)
                                            if len(keys) > 1 else int(one_se[keys[0]])),
        'winner_by_variant': per_variant,
        'variant_winners_agree': all(v == _plain(best) for v in per_variant.values()),
        'gap_4bit_minus_8bit_min': float(gap.min()),
        'gap_4bit_minus_8bit_max': float(gap.max()),
        'gap_sign_stable_over_grid': bool((np.sign(gap) == np.sign(gap.iloc[0])).all()),
        'candidates': table.to_dict(orient='records'),
    }

def _plain(value):
    if isinstance(value, tuple):
        return [v.item() if hasattr(v, 'item') else v for v in value]
    return value.item() if hasattr(value, 'item') else value

def validate_frozen(cfg, dataset_frame=None, require_evidence=True):
    section = cfg.get('pilot_provenance', {})
    if section.get('status') != 'frozen_from_validation_only_pilot':
        raise RuntimeError('Haupttraining erfordert vom Pilot eingefrorene Konfiguration')
    evidence_name = str(section.get('evidence_directory', ''))
    if not evidence_name or not Path(evidence_name).is_absolute():
        raise RuntimeError('Absoluter Pilotnachweispfad erforderlich')
    evidence = Path(evidence_name)
    report_path = evidence / 'pilot_selection.json'
    if require_evidence and not report_path.is_file():
        raise RuntimeError(f'Pilotnachweis fehlt: {report_path}')
    report = json.loads(report_path.read_text(encoding='utf-8'))
    if report.get('pilot_protocol_version') != PILOT_PROTOCOL_VERSION:
        raise RuntimeError('Pilotnachweis stammt aus einer anderen Protokollfassung; Pilot erneut ausfuehren')
    if report.get('test_evaluated') is not False or report.get('status') != 'completed':
        raise RuntimeError('Pilotnachweis ist unvollstaendig oder benutzt Testdaten')
    if report.get('pilot_seeds') != cfg['hyperparameter_pilot']['seeds']:
        raise RuntimeError('Pilotseeds weichen vom eingefrorenen Versuchsplan ab')
    fixed_cfg = report.get('fixed_configuration')
    if not isinstance(fixed_cfg, dict):
        raise RuntimeError('Vollstaendige Ausgangskonfiguration fehlt im Pilotnachweis')
    main_seeds = list(map(int, report.get('main_seeds', [])))
    original_seeds = [int(fixed_cfg['experiment']['seed']),
                      *[int(s) for s in fixed_cfg['experiment']['repeat_seeds']]]
    if (main_seeds != original_seeds or len(main_seeds) != 5 or len(set(main_seeds)) != 5
            or int(cfg['experiment']['seed']) not in set(main_seeds)):
        raise RuntimeError('Hauptseed-Liste stimmt nicht mit Pilotnachweis ueberein')
    if report.get('input_variants_used_for_selection') != list(INPUTS):
        raise RuntimeError('Pilot verwendete nicht alle drei Haupteingaben')
    if set(main_seeds) & set(map(int, report['pilot_seeds'])):
        raise RuntimeError('Pilot- und Hauptseeds duerfen nicht identisch sein')
    for name, path in PARAMS.items():
        if cfg[path[0]][path[1]] != report['selected_parameters'][name]:
            raise RuntimeError(f'Eingefrorener Pilotparameter veraendert: {name}')
    baseline = copy.deepcopy(cfg)
    baseline.pop('pilot_provenance', None)
    for _, path in PARAMS.items():
        baseline[path[0]][path[1]] = None
    baseline['experiment']['seed'] = int(fixed_cfg['experiment']['seed'])
    erwartet = copy.deepcopy(fixed_cfg)
    uebernahme = section.get('plan_uebernommen_fuer_eingang')
    if uebernahme is not None:
        groesse = [int(cfg['input']['height']), int(cfg['input']['width'])]
        if [int(v) for v in uebernahme] != groesse:
            raise RuntimeError('Uebernommener Plan: Kennzeichnung und Eingangsgroesse passen nicht zusammen')
        erwartet['input']['height'], erwartet['input']['width'] = groesse
    if section.get('plan_uebernommen_fuer_dithering') is True:
        if bool(erwartet.get('dithering_experiment', {}).get('enabled', False)):
            raise RuntimeError('Dithering war bereits Teil des Pilotplans')
        erwartet['dithering_experiment']['enabled'] = True
    if baseline != erwartet:
        raise RuntimeError('Nicht durch Pilot gedeckte Aenderung sonstiger Versuchsbedingungen')
    if require_evidence:
        verify_pilot_scores(evidence, report, cfg)
    if dataset_frame is not None:
        reference = evidence / 'dataset_identity.csv'
        if not reference.is_file():
            raise RuntimeError('Bildidentitaetsliste des Piloten fehlt')
        expected = pd.read_csv(reference, dtype=str)
        if not dataset_identity(dataset_frame).equals(expected):
            raise RuntimeError('Bild-IDs/Split/Gruppen unterscheiden sich vom Pilot')
    return report

def verify_pilot_scores(evidence, report, cfg):
    evidence = Path(evidence)
    pilot = cfg['hyperparameter_pilot']
    seeds = [int(v) for v in pilot['seeds']]
    factors = [float(f) for f in pilot['boundary_extension_factors']]
    selected = report['selected_parameters']
    chosen = {}
    for stage in STAGES:
        base_grid = sorted(int(v) for v in pilot[stage]['epoch_candidates'])
        rates = [float(v) for v in pilot[stage]['learning_rates']] if stage != 'final' else None
        initial_file = evidence / f'{stage}_candidates_initial.csv'
        final_file = evidence / f'{stage}_candidates.csv'
        if not initial_file.is_file() or not final_file.is_file():
            raise RuntimeError(f'Pilot-Kandidaten fehlen: {stage}')
        initial = stage_selection(stage, pd.read_csv(initial_file), seeds, base_grid, rates)
        expected_grid = extended_grid(base_grid, factors) if initial['winner_at_upper_epoch_boundary'] else base_grid
        recorded_grid = [int(v) for v in report['effective_epoch_candidates'][stage]]
        if recorded_grid != expected_grid:
            raise RuntimeError(f'Rastererweiterung entspricht nicht der Vorab-Regel: {stage}')
        final_rows = pd.read_csv(final_file)
        if expected_grid == base_grid and not final_rows.equals(pd.read_csv(initial_file)):
            raise RuntimeError(f'Ohne Rastererweiterung muessen beide Kandidatenlisten gleich sein: {stage}')
        check_shuffle_fingerprints(final_rows, stage)
        result = stage_selection(stage, final_rows, seeds, expected_grid, rates)
        recorded = report[f'{stage}_selection']
        if (result['epochs'] != int(recorded['epochs'])
                or (stage != 'final' and result['learning_rate'] != float(recorded['learning_rate']))
                or not np.isclose(result['mean_validation_binary_crossentropy'],
                                  float(recorded['mean_validation_binary_crossentropy']),
                                  rtol=1e-12, atol=1e-12)):
            raise RuntimeError(f'Pilotauswahl stimmt nicht mit {final_file.name} ueberein')
        chosen[stage] = result
    if (chosen['head']['epochs'] != int(selected['training.head_epochs'])
            or chosen['head']['learning_rate'] != float(selected['training.learning_rate_head'])
            or chosen['finetune']['epochs'] != int(selected['training.finetune_epochs'])
            or chosen['finetune']['learning_rate'] != float(selected['training.learning_rate_finetune'])
            or chosen['final']['epochs'] != int(selected['training.final_epochs'])):
        raise RuntimeError('Eingefrorene Parameter weichen von der nachgerechneten Pilotwahl ab')
    return True