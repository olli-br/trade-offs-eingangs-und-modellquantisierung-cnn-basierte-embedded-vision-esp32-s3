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
#   03_Modellentwicklung/scripts/run_pilot.py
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
os.environ.setdefault('TF_USE_LEGACY_KERAS', '1')
import argparse
import copy
import shutil
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import tensorflow as tf
import yaml
from src.dataset import image_split_table, load_experiment_index, verify_dataset
from src.modeling import compile_model, set_finetune, set_head_only
from src.training import (_new_model, build_arrays, create_initial_weights,
                          make_tf_dataset, expected_optimizer_steps, shuffle_fingerprint)
from src.qat import check_qat_calibration_inputs, run_final_phase, verify_qat_toolchain
from src.pilot_protocol import (INPUTS, PARAMS, PILOT_PROTOCOL_VERSION, FINAL_METHODS,
                                candidate_diagnostics, check_shuffle_fingerprints,
                                dataset_identity, extended_grid, stage_selection,
                                validate_frozen)
from src.utils import (load_config, json_dump, dataframe_to_csv_atomic,
                       save_keras_model_atomic, set_global_determinism,
                       assert_runtime_versions)

def arguments():
    parser = argparse.ArgumentParser(description='Gemeinsame, trainings-/validierungsbasierte Hyperparameter-Vorstudie')
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--config', default=str(Path(__file__).resolve().parents[1]/'config/experiment.yaml'))
    parser.add_argument('--allow-environment-mismatch', action='store_true', help='Nur technische Tests')
    return parser.parse_args()

class EpochSnapshots(tf.keras.callbacks.Callback):
    def __init__(self, directory, epochs):
        super().__init__()
        self.directory = directory
        self.epochs = set(map(int, epochs))
        self.losses = {}
        directory.mkdir(parents=True, exist_ok=True)

    def on_epoch_end(self, epoch, logs=None):
        ep = int(epoch + 1)
        if ep in self.epochs:
            loss = float((logs or {})['val_loss'])
            if not np.isfinite(loss):
                raise RuntimeError(f'Nicht-endlicher val_loss bei Epoche {ep}')
            self.losses[ep] = loss
            save_keras_model_atomic(self.model, self.directory/f'epoch_{ep}.weights.h5',
                                    weights_only=True)

def _arrays(index, bit_depth, cfg, seed):
    cfg = copy.deepcopy(cfg)
    cfg['experiment']['seed'] = int(seed)
    x, y, _ = build_arrays(index.frame, bit_depth, 'training', cfg)
    xv, yv, _ = build_arrays(index.frame, bit_depth, 'validation', cfg)
    return x, y, xv, yv, len(x)

def _run_fp32_stage(cfg, seed, arrays, init_file, rate, stages, freeze_boundary, out, is_head):
    x, y, xv, yv, n = arrays
    batch = int(cfg['training']['batch_size'])
    reshuffle = bool(cfg['training']['reshuffle_each_epoch'])
    model, _, _ = _new_model(cfg, seed)
    model.load_weights(init_file)
    if is_head:
        set_head_only(model)
    else:
        set_finetune(model, freeze_boundary)
    compile_model(model, float(rate))
    tf.keras.utils.set_random_seed(seed + (110 if is_head else 120))
    train = make_tf_dataset(x, y, batch, True, seed, reshuffle)
    fingerprint = shuffle_fingerprint(n, seed, reshuffle)
    val = make_tf_dataset(xv, yv, batch, False, seed, False)
    callback = EpochSnapshots(out, stages)
    history = model.fit(train, validation_data=val, epochs=max(stages),
                        callbacks=[callback], verbose=2)
    if len(history.history['loss']) != max(stages):
        raise RuntimeError('Pilotrunde endete vorzeitig')
    if int(model.optimizer.iterations.numpy()) != expected_optimizer_steps(n, batch, max(stages)):
        raise RuntimeError('Pilot: tatsaechliche Optimizer-Updates ungleich Plan')
    del model
    tf.keras.backend.clear_session()
    return callback.losses, fingerprint

def run(args):
    output = Path(args.output_dir).resolve()
    if output.exists():
        raise FileExistsError(f'Pilotordner muss neu und leer sein: {output}')
    cfg = load_config(args.config)
    if cfg.get('pilot_provenance'):
        raise RuntimeError('Pilot nur aus der noch NICHT eingefrorenen Basiskonfiguration starten')
    assert_runtime_versions(cfg, allow_mismatch=args.allow_environment_mismatch)
    pilot = cfg['hyperparameter_pilot']
    seeds = [int(s) for s in pilot['seeds']]
    factors = [float(f) for f in pilot['boundary_extension_factors']]
    mains = [int(cfg['experiment']['seed']), *map(int, cfg['experiment']['repeat_seeds'])]
    if len(seeds) < 2 or len(set(seeds)) != len(seeds) or set(seeds) & set(mains):
        raise ValueError('Mindestens zwei verschiedene Pilotseeds, ohne Ueberschneidung mit Hauptseeds')
    grids = {stage: sorted(int(x) for x in pilot[stage]['epoch_candidates'])
             for stage in ('head', 'finetune', 'final')}
    rates = {stage: [float(x) for x in pilot[stage]['learning_rates']] for stage in ('head', 'finetune')}
    for stage, grid in grids.items():
        if not grid or len(grid) != len(set(grid)) or min(grid) <= 0:
            raise ValueError(f'Ungueltige Epochenkandidaten: {stage}')
    for stage, values in rates.items():
        if not values or len(values) != len(set(values)) or min(values) <= 0:
            raise ValueError(f'Ungueltige Lernratenkandidaten: {stage}')

    index = load_experiment_index(args.dataset, cfg)
    validation = verify_dataset(index, cfg, verify_4bit=True)
    if validation['hard_failure']:
        raise RuntimeError(f'Datensatzvalidierung: {validation["errors"]}')
    toolchain = verify_qat_toolchain(cfg)
    toolchain['qat_calibration_inputs'] = check_qat_calibration_inputs(index.frame, cfg)
    output.mkdir(parents=True)
    json_dump(validation, output/'dataset_validation.json')
    dataframe_to_csv_atomic(dataset_identity(index.frame), output/'dataset_identity.csv', index=False)
    dataframe_to_csv_atomic(index.scene_split, output/'scene_split.csv', index=False)
    dataframe_to_csv_atomic(image_split_table(index.frame, index.scene_split), output/'image_split.csv', index=False)
    work = output/'_working'
    arrays, initials, configs = {}, {}, {}
    for seed in seeds:
        set_global_determinism(seed)
        cc = copy.deepcopy(cfg)
        cc['experiment']['seed'] = seed
        configs[seed] = cc
        directory = work/f'seed_{seed}'
        directory.mkdir(parents=True, exist_ok=True)
        initials[seed] = create_initial_weights(cc, directory)
        for variant, bit_depth in (('8bit', 8), ('4bit_round', '4bit_round'), ('4bit_cut', '4bit_cut')):
            arrays[(seed, variant)] = _arrays(index, bit_depth, cc, seed)

    def stage_dir(stage, seed, variant, rate):
        return work/stage/str(seed)/variant/f'lr_{rate:.9g}'

    def run_lr_stage(stage, grid, start):
        rows = []
        for seed in seeds:
            for variant in INPUTS:
                for rate in rates[stage]:
                    losses, fingerprint = _run_fp32_stage(
                        configs[seed], seed, arrays[(seed, variant)], start(seed, variant), rate,
                        grid, str(cfg['training']['fine_tune_from_layer']),
                        stage_dir(stage, seed, variant, rate), stage == 'head')
                    rows += [dict(phase=stage, seed=seed, variant=variant, learning_rate=rate,
                                  epoch=epoch, val_loss=loss, shuffle_fingerprint=fingerprint)
                             for epoch, loss in sorted(losses.items())]
        return rows

    def run_final_stage(grid, head, fine):
        rows = []
        for seed in seeds:
            cc = copy.deepcopy(configs[seed])
            cc['training'].update(head_epochs=head['epochs'], learning_rate_head=head['learning_rate'],
                                  finetune_epochs=fine['epochs'],
                                  learning_rate_finetune=fine['learning_rate'],
                                  final_epochs=max(grid))
            for variant, bit_depth in (('8bit', 8), ('4bit_round', '4bit_round'), ('4bit_cut', '4bit_cut')):
                base, _, _ = _new_model(cc, seed)
                base.load_weights(stage_dir('finetune', seed, variant, fine['learning_rate'])
                                  / f'epoch_{fine["epochs"]}.weights.h5')
                base_path = work/'bases'/str(seed)/f'{variant}.keras'
                save_keras_model_atomic(base, base_path)
                del base
                tf.keras.backend.clear_session()
                for method in FINAL_METHODS:
                    model, history, protocol = run_final_phase(
                        base_path, index.frame, bit_depth, cc, method,
                        work/'final'/str(seed)/variant)
                    losses = history['val_loss']
                    rows += [dict(method=method, seed=seed, variant=variant, epoch=epoch,
                                  val_loss=float(losses[epoch - 1]),
                                  shuffle_fingerprint=protocol['shuffle_fingerprint'])
                             for epoch in grid]
                    del model
                    tf.keras.backend.clear_session()
        return rows

    def with_extension(stage, runner):
        grid = grids[stage]
        stage_rates = rates.get(stage)
        rows = runner(grid)
        dataframe_to_csv_atomic(pd.DataFrame(rows), output/f'{stage}_candidates_initial.csv', index=False)
        selection = stage_selection(stage, rows, seeds, grid, stage_rates)
        extended = selection['winner_at_upper_epoch_boundary']
        if extended:
            grid = extended_grid(grid, factors)
            print(f'{stage}: Gewinner an oberer Epochengrenze -> Raster einmalig erweitert auf {grid}', flush=True)
            rows = runner(grid)
            selection = stage_selection(stage, rows, seeds, grid, stage_rates)
        check_shuffle_fingerprints(rows, stage)
        dataframe_to_csv_atomic(pd.DataFrame(rows), output/f'{stage}_candidates.csv', index=False)
        print(f'{stage} gewaehlt:', {k: v for k, v in selection.items() if k != 'all_candidate_scores'}, flush=True)
        return selection, rows, grid, extended

    head, head_rows, head_grid, head_ext = with_extension(
        'head', lambda grid: run_lr_stage('head', grid, lambda s, v: initials[s]))
    fine, fine_rows, fine_grid, fine_ext = with_extension(
        'finetune', lambda grid: run_lr_stage(
            'finetune', grid,
            lambda s, v: stage_dir('head', s, v, head['learning_rate']) / f'epoch_{head["epochs"]}.weights.h5'))
    final, final_rows, final_grid, final_ext = with_extension(
        'final', lambda grid: run_final_stage(grid, head, fine))

    selected = {
        'training.head_epochs': int(head['epochs']),
        'training.learning_rate_head': float(head['learning_rate']),
        'training.finetune_epochs': int(fine['epochs']),
        'training.learning_rate_finetune': float(fine['learning_rate']),
        'training.final_epochs': int(final['epochs']),
    }
    diagnostics = {
        'head': candidate_diagnostics(head_rows, ['learning_rate', 'epoch'], ['seed', 'variant']),
        'finetune': candidate_diagnostics(fine_rows, ['learning_rate', 'epoch'], ['seed', 'variant']),
        'final': candidate_diagnostics(final_rows, ['epoch'], ['seed', 'variant', 'method']),
    }
    report = {
        'status': 'completed',
        'pilot_protocol_version': PILOT_PROTOCOL_VERSION,
        'rule': ('gemeinsame Kopf-/Fine-Tuning-Wahl nach gemitteltem Validierungs-BCE (8 Bit, 4 Bit Round/Cut, '
                 'Pilotseeds gleich gewichtet); Abschlussdauer nach gemitteltem BCE von FP32- und '
                 'QAT-Zweig; einmalige Rastererweiterung bei Treffer der oberen Epochengrenze'),
        'test_evaluated': False,
        'pilot_seeds': seeds,
        'main_seeds': mains,
        'input_variants_used_for_selection': list(INPUTS),
        'dataset_source': str(index.dataset_root),
        'qat_toolchain_check': toolchain,
        'selected_parameters': selected,
        'fixed_configuration': cfg,
        'head_selection': head,
        'finetune_selection': fine,
        'final_selection': final,
        'effective_epoch_candidates': {'head': head_grid, 'finetune': fine_grid, 'final': final_grid},
        'boundary_extension_applied': {'head': head_ext, 'finetune': fine_ext, 'final': final_ext},
        'review_flags': {
            'head_epochs_upper_boundary_after_extension': bool(head['winner_at_upper_epoch_boundary']),
            'finetune_epochs_upper_boundary_after_extension': bool(fine['winner_at_upper_epoch_boundary']),
            'final_epochs_upper_boundary_after_extension': bool(final['winner_at_upper_epoch_boundary']),
            'head_learning_rate_at_grid_edge': head['learning_rate'] in (min(rates['head']), max(rates['head'])),
            'finetune_learning_rate_at_grid_edge': fine['learning_rate'] in (min(rates['finetune']), max(rates['finetune'])),
        },
        'diagnostics': diagnostics,
    }
    json_dump(report, output/'pilot_selection.json')
    frozen = copy.deepcopy(cfg)
    for name, key in PARAMS.items():
        frozen[key[0]][key[1]] = selected[name]
    frozen['pilot_provenance'] = {
        'status': 'frozen_from_validation_only_pilot',
        'evidence_directory': str(output),
        'selection_file': 'pilot_selection.json',
        'dataset_identity_file': 'dataset_identity.csv',
    }
    frozen_path = output/'frozen_experiment.yaml'
    frozen_path.write_text(yaml.safe_dump(frozen, sort_keys=False, allow_unicode=True), encoding='utf-8')
    validate_frozen(load_config(frozen_path), index.frame)
    for stage, info in diagnostics.items():
        print(f'Diagnose {stage}: Gewinner {info["winner"]}, deutlich getrennt: '
              f'{info["winner_clearly_separated"]}, 1-SE-Wahl {info["one_standard_error_choice"]}, '
              f'Variantengewinner gleich: {info["variant_winners_agree"]}', flush=True)
    flags = [name for name, active in report['review_flags'].items() if active]
    print('Pilot-Hinweise:', ', '.join(flags) if flags else 'keine', flush=True)
    shutil.rmtree(work)
    print('PILOT FERTIG:', frozen_path, flush=True)

if __name__ == '__main__':
    run(arguments())