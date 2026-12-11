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
#   Mikrocontroller-Inferenz
#
# Projektpfad:
#   04_Mikrocontroller_Inferenz/tools/generate_stability_sram_assets.py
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



import argparse,json
from pathlib import Path
from common import work_root,dump_json

def array(name,data,cols=16):
    lines=['  '+', '.join(f'0x{x:02x}' for x in data[i:i+cols])+',' for i in range(0,len(data),cols)]
    return 'alignas(16) const unsigned char '+name+'[] = {\n'+'\n'.join(lines)+'\n};\nconst unsigned int '+name+'_len = '+str(len(data))+';\n'

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--variant',required=True)
    ap.add_argument('--mode',choices=('benchmark','stability'),default='benchmark')
    ap.add_argument('--work-root',required=True)
    ap.add_argument('--arena',choices=('psram','internal'),default=None,
                    help='Speicherort der Tensor-Arena; nur bei 96x96-INT8 ist internal erlaubt')
    a=ap.parse_args()
    if a.mode != 'stability' or not a.variant.endswith('_sram'):
        raise SystemExit('Dieses Zusatzskript ist ausschliesslich fuer SRAM-Stabilitaetsvarianten')
    wr=work_root(a.work_root)
    assets=wr/'assets';m=json.loads((assets/'manifest.json').read_text())
    cfg=json.loads((Path(__file__).resolve().parents[1]/'config'/'benchmark.json').read_text())
    is_sram=a.variant.endswith('_sram')
    base_variant=a.variant[:-5] if is_sram else a.variant
    if base_variant not in m['variants']:raise SystemExit('Variante fehlt: '+a.variant)
    variant=m['variants'][base_variant];w,h=map(int,m['resolution'])
    arena_location=a.arena or ('internal' if is_sram else cfg['primary_arena_location'])
    if is_sram:
        if (w,h)!=(96,96) or base_variant not in cfg['sram_variants_96x96']:
            raise SystemExit('SRAM-Zusatzmessung nur fuer sechs regulaere 96x96-INT8-Varianten')
    if arena_location != ('internal' if is_sram else cfg['primary_arena_location']):
        raise SystemExit('Speicherort und Variantenname widersprechen sich')
    if a.mode=='stability' and (w,h)!=(96,96):
        raise SystemExit('Stabilitaetstest ist auf den 96x96-Hauptversuch beschraenkt')
    if a.mode=='stability' and variant['role']!='main':
        raise SystemExit('Stabilitaetstest nur mit regulaerem Hauptmodell')
    model=(assets/variant['model']).read_bytes()
    gen=wr/'generated'/a.variant/a.mode;gen.mkdir(parents=True,exist_ok=True)
    (gen/'model_data.h').write_text('#pragma once\nextern const unsigned char g_model[];\nextern const unsigned int g_model_len;\n')
    (gen/'model_data.cc').write_text('#include "model_data.h"\n'+array('g_model',model))
    source_bits=int(variant['input_bit_depth'])
    source_variant=variant['input_variant']
    source_reconstruction={'8bit': 0, '4bit_round': 1, '4bit_cut': 2}[source_variant]
    model_method=variant['method']
    src_dir=assets/'verification'/('8bit' if source_bits==8 else source_variant+'_packed')
    header="""#pragma once
#include <cstdint>
#include <cstddef>
struct VerificationImage { const char* id; const char* state; const uint8_t* data; size_t bytes; };
extern const VerificationImage g_verification[24];
"""
    cc=['#include "verification_data.h"'];entries=[]
    for i,(image_id,state) in enumerate(zip(m['image_ids'],m['states'])):
        data=(src_dir/f'{i:02d}.bin').read_bytes()
        expected=w*h if source_bits==8 else w*h//2
        if len(data)!=expected:raise SystemExit('Unvollstaendiger Bildpuffer')
        name=f'g_img_{i:02d}';cc.append(array(name,data));entries.append(f'  {{"{image_id}","{state}",{name},{len(data)}}},')
    cc.append('const VerificationImage g_verification[24] = {\n'+'\n'.join(entries)+'\n};\n')
    (gen/'verification_data.h').write_text(header)
    (gen/'verification_data.cc').write_text('\n'.join(cc))
    cfgtext=f"""#pragma once
#define BENCH_VARIANT "{a.variant}"
#define BENCH_INPUT_BITS {source_bits}
#define BENCH_INPUT_RECONSTRUCTION {source_reconstruction}
#define BENCH_MODEL_INT8 {0 if model_method=='FP32' else 1}
#define BENCH_MODE_STABILITY {1 if a.mode=='stability' else 0}
#define BENCH_IMAGE_WIDTH {w}
#define BENCH_IMAGE_HEIGHT {h}
#define BENCH_TENSOR_ARENA_PROBE_BYTES {int(cfg['arena_probe_capacity_bytes'])}
#define BENCH_TENSOR_ARENA_MARGIN_BYTES {int(cfg['arena_safety_margin_bytes'])}
#define BENCH_ARENA_INTERNAL {1 if arena_location=='internal' else 0}
#define BENCH_ARENA_LOCATION "{arena_location}"
#define BENCH_STABILITY_SECONDS {int(cfg['stability_seconds'])}
#define BENCH_WARMUP_ROUNDS {int(cfg['warmup_rounds'])}
#define BENCH_MEASURED_ROUNDS {int(cfg['measured_rounds'])}
#define BENCH_THRESHOLD 0.5f
"""
    (gen/'benchmark_config.h').write_text(cfgtext)
    dump_json({'variant':a.variant,'mode':a.mode,'resolution':[w,h],
               'seed':m['seed'],'model_bytes':len(model),
               'source_bit_depth':source_bits,'input_variant':source_variant,
               'input_reconstruction':source_reconstruction,'model_method':model_method,
               'model_variant':variant['model_variant'],'role':variant['role'],
               'arena_location':arena_location,'base_variant':base_variant},gen/'manifest.json')
    print(f'GENERATED_OK variant={a.variant} mode={a.mode} resolution={w}x{h}')
if __name__=='__main__':main()