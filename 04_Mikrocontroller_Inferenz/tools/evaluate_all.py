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
#   04_Mikrocontroller_Inferenz/tools/evaluate_all.py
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



import argparse,csv,json
from pathlib import Path
from common import work_root,dump_json
FIELDS=('variant','status','reason','required_bytes','largest_block_bytes','arena_location','seed','resolution','n','total_us_median','total_us_p95',
        'invoke_us_median','invoke_us_p95','input_us_median','input_us_p95','model_bytes','source_buffer_bytes',
        'input_tensor_bytes','arena_used_bytes','arena_reserved_bytes',
        'internal_peak_used','internal_peak_delta','psram_peak_used','psram_peak_delta',
        'measurement_buffer_payload_bytes','measurement_buffer_location','heap_peak_scope',
        'internal_free_before_buffers','internal_free_after_buffers','psram_free_before_buffers','psram_free_after_buffers',
        'pc_mcu_max_abs_diff','pc_mcu_decision_mismatches',
        'timing_review_required','postprocessing_warning_count')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--work-root',required=True);ap.add_argument('--run-id',required=True)
    a=ap.parse_args();root=work_root(a.work_root)/'results'/'benchmark_runs'/a.run_id
    m=json.loads((work_root(a.work_root)/'assets'/'manifest.json').read_text())
    variants=tuple(m['main_variants'])
    cross=tuple(m.get('cross_input_variants',[]))
    if m.get('experiment_type')=='dithering':
        if len(variants)!=6 or cross or m['resolution'] != [96,96]:
            raise SystemExit('Ungueltiges Dithering-Modellpaket')
    elif len(variants)!=9 or (m['resolution']==[96,96] and len(cross)!=12) or (m['resolution']==[128,128] and cross):
        raise SystemExit('Hauptmodellpaket unvollstaendig')
    sram=tuple(v+'_sram' for v in ('8ptq','8qat','4rptq','4rqat','4cptq','4cqat')) if m['resolution']==[96,96] and m.get('experiment_type')=='main' else ()
    rows=[]
    for variant in variants+cross+sram:
        jp=root/'variants'/f'{variant}.json';cp=root/'variants'/f'{variant}.csv'
        if not jp.is_file():raise SystemExit('Fehlende Varianten-Metadaten: '+variant)
        s=json.loads(jp.read_text())
        if s.get('status')=='not_feasible' and variant in sram:
            if cp.is_file():raise SystemExit('Unerwartete Rohmessungen fuer nicht lauffaehige SRAM-Variante')
            row={k:'' for k in FIELDS}
            row.update(variant=variant,status='not_feasible',arena_location='internal',
                       seed=m['seed'],resolution=f"{m['resolution'][0]}x{m['resolution'][1]}",
                       reason=s['reason'],required_bytes=s['required_bytes'],
                       largest_block_bytes=s['largest_block_bytes'])
            rows.append(row)
            continue
        if not cp.is_file():raise SystemExit('Fehlende Rohmessungen: '+variant)
        e=s.get('equivalence',{})
        if not e.get('passed') or s.get('n')!=1200 or s.get('seed')!=m['seed'] or s.get('resolution')!=m['resolution']:
            raise SystemExit('Unvollstaendige oder ungueltige Variante: '+variant)
        mem=s['memory']
        row={k:s[k] for k in ('variant','arena_location','seed','resolution','n','total_us_median','total_us_p95','invoke_us_median','invoke_us_p95','input_us_median','input_us_p95')}
        row.update(status='ok',reason='',required_bytes='',largest_block_bytes='')
        row['resolution']=f"{m['resolution'][0]}x{m['resolution'][1]}"
        for k in ('model_bytes','source_buffer_bytes','input_tensor_bytes','arena_used_bytes','arena_reserved_bytes',
                  'internal_peak_used','internal_peak_delta','psram_peak_used','psram_peak_delta',
                  'measurement_buffer_payload_bytes','internal_free_before_buffers','internal_free_after_buffers',
                  'psram_free_before_buffers','psram_free_after_buffers'):
            row[k]=int(mem[k])
        row['measurement_buffer_location']=mem['measurement_buffer_location']
        row['heap_peak_scope']=mem['heap_peak_scope']
        row['pc_mcu_max_abs_diff']=float(e['max_abs_difference'])
        row['pc_mcu_decision_mismatches']=int(e['decision_mismatches'])
        td=s.get('timing_diagnostics',{})
        row['timing_review_required']=bool(td.get('requires_review',False))
        row['postprocessing_warning_count']=int(td.get('postprocessing_warning_count',0))
        rows.append(row)
    root.mkdir(parents=True,exist_ok=True)
    main_rows=rows[:len(variants)]
    cross_rows=rows[len(variants):len(variants)+len(cross)]
    sram_rows=rows[len(variants)+len(cross):]
    for filename,selected in [('summary.csv',main_rows),('cross_input_summary.csv',cross_rows),('sram_summary.csv',sram_rows)]:
        if not selected:continue
        with (root/filename).open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=FIELDS);w.writeheader();w.writerows(selected)
    from datetime import datetime,timezone
    cfg=json.loads((Path(__file__).resolve().parents[1]/'config'/'benchmark.json').read_text())
    dump_json({'run_id':a.run_id,'completed_utc':datetime.now(timezone.utc).isoformat(),
          'resolution':m['resolution'],'seed':m['seed'],
          'seed_selection_mode':m.get('seed_selection_mode','own_validation_median'),
          'local_validation_median_seed':m.get('local_validation_median_seed',m['seed']),
          'training_run':m['training_run'],
          'model_sources':{v:{'model_path':m['variants'][v]['source_model'],
                              'golden_path':m['variants'][v]['source_golden'],
                              'bytes':m['variants'][v]['model_bytes']}
                           for v in variants+cross},
          'variants':list(variants),'cross_input_variants':list(cross),'verification_images':24,
          'warmup_rounds':cfg['warmup_rounds'],
          'measurement_rounds':cfg['measured_rounds'],
          'arena_probe_capacity_bytes':cfg['arena_probe_capacity_bytes'],
          'arena_safety_margin_bytes':cfg['arena_safety_margin_bytes'],
          'primary_arena_location':cfg['primary_arena_location'],
          'timing_definition':{'input_us':'Bereitstellung des Eingabetensors aus bereits geladenem PSRAM-Quellpuffer',
                               'invoke_us':'nur TFLite-Micro Interpreter.Invoke()',
                               'total_us':'input_us plus Invoke plus Dekodierung der Ausgabe und Entscheidungsfindung; ohne Flash-zu-PSRAM-Kopie und ohne USB-Transfer'},
          'memory_peak_scope':'model_setup_first_invoke_warmup_first_measured_round_excluding_status_output',
          'measurement_buffer_payload_bytes':864,
          'measurement_buffer_location':'psram',
          'sram_variants':list(sram),
          'sram_result_table':'sram_summary.csv' if sram else None,
          'fp32_equivalence_atol':cfg['fp32_equivalence_atol'],
          'source':'fixed_verification_buffers','result_table':'summary.csv',
          'cross_input_result_table':'cross_input_summary.csv' if cross else None},root/'run.json')
    print('EVALUATION_OK '+str(root/'summary.csv'))
if __name__=='__main__':main()