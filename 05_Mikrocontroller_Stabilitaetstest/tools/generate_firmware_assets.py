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
#   Mikrocontroller-Stabilitaetstest (Kamera-Dauertest)
#
# Projektpfad:
#   05_Mikrocontroller_Stabilitaetstest/tools/generate_firmware_assets.py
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



import argparse
import json
from pathlib import Path
from common import dump_json, load_config, work_root
from lanczos import PRECISION_BITS, koeffizienten

def array(name, data, cols=16):
    lines = ['  ' + ', '.join(f'0x{x:02x}' for x in data[i:i + cols]) + ',' for i in range(0, len(data), cols)]
    return ('alignas(16) const unsigned char ' + name + '[] = {\n' + '\n'.join(lines) +
            '\n};\nconst unsigned int ' + name + '_len = ' + str(len(data)) + ';\n')

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--variant', required=True)
    ap.add_argument('--work-root', required=True)
    a = ap.parse_args()
    wr = work_root(a.work_root)
    cfg = load_config()
    if a.variant not in cfg['allowed_variants']:
        raise SystemExit('Variante nicht zulaessig: ' + a.variant)
    m = json.loads((wr / 'assets' / 'manifest.json').read_text(encoding='utf-8'))
    v = m['variants'][a.variant]
    w, h = v['resolution']
    if w != h or w not in (96,128):
        raise SystemExit('Nur 96x96 oder 128x128 unterstuetzt')
    fw, fh = cfg['camera_frame']
    if v['input_variant'] == '8bit':
        recon = 0
    elif v['input_variant'] == '4bit_round':
        recon = 1
    elif v['input_variant'] == '4bit_cut':
        recon = 2
    else:
        raise SystemExit('Nicht unterstuetzte Live-Eingangsvariante: ' + v['input_variant'])
    side = min(fw, fh)
    model = (wr / 'assets' / v['model']).read_bytes()
    if len(model) != v['model_bytes']:
        raise SystemExit('Modelldatei passt nicht zum Manifest')
    gen = wr / 'generated' / a.variant
    gen.mkdir(parents=True, exist_ok=True)
    (gen / 'model_data.h').write_text('#pragma once\nextern const unsigned char g_model[];\nextern const unsigned int g_model_len;\n')
    (gen / 'model_data.cc').write_text('#include "model_data.h"\n' + array('g_model', model))
    ksize, bounds, coeffs = koeffizienten(side, w)
    (gen / 'lanczos_data.h').write_text(
        '#pragma once\n#include <cstdint>\n'
        f'#define LANCZOS_SRC_SIZE {side}\n#define LANCZOS_DST_SIZE {w}\n'
        f'#define LANCZOS_KSIZE {ksize}\n#define LANCZOS_PRECISION_BITS {PRECISION_BITS}\n'
        f'extern const int32_t g_lanczos_coeffs[{w * ksize}];\n'
        f'extern const int16_t g_lanczos_bounds[{w * 2}];\n')
    rows = ',\n'.join('  ' + ', '.join(str(c) for c in row) for row in coeffs)
    bnds = ', '.join(f'{x0}, {n}' for x0, n in bounds)
    (gen / 'lanczos_data.cc').write_text(
        '#include "lanczos_data.h"\n'
        f'const int32_t g_lanczos_coeffs[{w * ksize}] = {{\n{rows}\n}};\n'
        f'const int16_t g_lanczos_bounds[{w * 2}] = {{{bnds}}};\n')
    restore = m['camera']['restore_values']
    (gen / 'test_config.h').write_text(
        '#pragma once\n'
        f'#define TEST_VARIANT "{a.variant}"\n'
        f"#define TEST_INPUT_BITS {v['input_bit_depth']}\n"
        f"#define TEST_RECONSTRUCTION {recon}\n"
        f"#define TEST_ARENA_INTERNAL {1 if v['arena_location'] == 'internal' else 0}\n"
        f"#define TEST_MODEL_INT8 {0 if v['method'] == 'FP32' else 1}\n"
        f'#define TEST_IMAGE_SIZE {w}\n'
        f"#define TEST_TENSOR_ARENA_PROBE_BYTES {int(cfg['arena_probe_capacity_bytes'])}\n"
        f"#define TEST_TENSOR_ARENA_MARGIN_BYTES {int(cfg['arena_safety_margin_bytes'])}\n"
        f"#define TEST_THRESHOLD {float(cfg['threshold'])}f\n"
        f"#define TEST_MAX_CONSECUTIVE_CAMERA_ERRORS {int(cfg['max_consecutive_camera_errors'])}\n"
        '// Eingefrorene Kamerawerte aus 01_Datensatz/configuration/dataset_config.json,\n'
        '// Reihenfolge wie kamera_sollwerte_t (RESTORE_CAMERA der Datenerfassung).\n'
        '#define CAM_SOLLWERTE {' + ', '.join(str(x) for x in restore) + '}\n')
    dump_json({'variant': a.variant, 'seed': m['seed'], 'resolution': [w, h], 'model_bytes': len(model),
               'input_bit_depth': v['input_bit_depth'], 'method': v['method'],
               'input_variant': v['input_variant'], 'arena_location': v['arena_location'],
               'input_preparation': 'direct_to_tensor', 'q4_packed_buffer': False,
               'lanczos_ksize': ksize, 'camera_restore_values': restore}, gen / 'manifest.json')
    print(f'GENERATED_OK variant={a.variant} model_bytes={len(model)} lanczos_ksize={ksize}')

if __name__ == '__main__':
    main()