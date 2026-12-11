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
#   04_Mikrocontroller_Inferenz/tools/capture_benchmark.py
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



import argparse,csv,json,math,statistics,time,datetime,sys,zlib
from pathlib import Path
import serial
from common import work_root,dump_json

POST_US_WARNING_US=1000

def verify_crc(line):
    body,sep,tail=line.rpartition(',crc32=')
    if not sep or len(tail)!=8:
        raise RuntimeError('Ergebniszeile ohne gueltige CRC-32: '+line[:160])
    if zlib.crc32(body.encode('utf-8'))!=int(tail,16):
        raise RuntimeError('CRC-32-Fehler, Zeile bei der Uebertragung beschaedigt: '+line[:160])
    return body

def kv(line):
    return dict(part.split('=',1) for part in line.split(',')[1:] if '=' in part)

def percentile(values,p):
    s=sorted(values); i=(len(s)-1)*p/100; lo=int(i);hi=min(lo+1,len(s)-1)
    return s[lo]+(s[hi]-s[lo])*(i-lo)

def main():
    ap=argparse.ArgumentParser()
    for a in ('variant','port','work_root','run_id'):ap.add_argument('--'+a.replace('_','-'),required=True)
    a=ap.parse_args();wr=work_root(a.work_root)
    cfg=json.loads((Path(__file__).resolve().parents[1]/'config'/'benchmark.json').read_text())
    m=json.loads((wr/'assets'/'manifest.json').read_text())
    is_sram=a.variant.endswith('_sram')
    base_variant=a.variant[:-5] if is_sram else a.variant
    cfg_sram=cfg['sram_variants_96x96']
    if is_sram and (m['resolution'] != [96,96] or base_variant not in cfg_sram):
        raise SystemExit('Ungueltige SRAM-Variante fuer diese Aufloesung')
    meta=m['variants'][base_variant]
    expected_location='internal' if is_sram else cfg['primary_arena_location']
    n=24*int(cfg['measured_rounds']);rows=[]
    start=None;done=None;memory=None;device=None;model=None;arena=None;source=None;inp=None;outp=None;warmup=None
    errors=[];serial_error=None;arena_infeasible=None
    completed_rounds=0
    from collections import deque
    unexpected_serial=deque(maxlen=12)
    last_stage='warte auf DEVICE_INFO/BENCHMARK_START'
    try:
        print(f'SERIAL_CAPTURE_START variant={a.variant} port={a.port} expected={n}',flush=True)
        with serial.Serial(a.port,int(cfg['serial_baud']),timeout=1) as ser:
            ser.setDTR(False);ser.setRTS(False)
            now=time.monotonic()
            deadline=now+int(cfg['benchmark_capture_timeout_seconds'])
            startup_deadline=now+int(cfg['benchmark_startup_timeout_seconds'])
            last_rx=now
            last_notice=now
            while time.monotonic()<deadline:
                raw=ser.readline()
                now=time.monotonic()
                if start is None and now>startup_deadline:
                    raise RuntimeError('Kein BENCHMARK_START innerhalb des Starttimeouts. '
                                       'Pruefe USB-Serial/JTAG-Konsole, Port, Reset und sdkconfig.')
                if not raw:
                    if start is not None and now-last_rx>int(cfg['benchmark_idle_timeout_seconds']):
                        raise RuntimeError(f'Keine seriellen Daten seit {now-last_rx:.0f}s, zuletzt: {last_stage}, '
                                           f'MEAS={len(rows)}/{n}')
                    if now-last_notice>30:
                        print(f'SERIAL_WAIT variant={a.variant} status={last_stage} rows={len(rows)}/{n} '
                              f'silent_s={now-last_rx:.0f}',flush=True)
                        last_notice=now
                    continue
                line=raw.decode('utf-8','replace').strip()
                if not line:continue
                last_rx=now
                if line.startswith('FLOAT_FORMAT_PRIME,') and start is None:
                    last_stage='FLOAT_FORMAT_PRIME'
                elif line.startswith('DEVICE_INFO,'):
                    if device is not None or start is not None:
                        raise RuntimeError('Mehrfache oder verspaetete DEVICE_INFO (moeglicher Reset)')
                    device=kv(line);last_stage='DEVICE_INFO'
                    print(f'DEVICE_INFO_RECEIVED variant={a.variant}',flush=True)
                elif line.startswith('BENCHMARK_START,'):
                    if start is not None or device is None:
                        raise RuntimeError('Doppelter BENCHMARK_START oder fehlende DEVICE_INFO (moeglicher Reset)')
                    start=kv(line);last_stage='BENCHMARK_START'
                    print(f'BENCHMARK_START_RECEIVED variant={a.variant}',flush=True)
                elif line.startswith('MODEL_OK,'):
                    if start is None or model is not None:
                        raise RuntimeError('Unerwarteter/mehrfacher MODEL_OK (moeglicher Reset)')
                    model=kv(line);last_stage='MODEL_OK'
                    print(f'MODEL_OK_RECEIVED variant={a.variant}',flush=True)
                elif line.startswith('ARENA_OK,'):
                    if model is None or arena is not None or source is not None or warmup is not None:
                        raise RuntimeError('Unerwartetes/mehrfaches ARENA_OK')
                    arena=kv(line);last_stage='ARENA_OK'
                elif line.startswith('SOURCE_BUFFER_OK,'):
                    if arena is None or source is not None or warmup is not None:
                        raise RuntimeError('Unerwartetes/mehrfaches SOURCE_BUFFER_OK')
                    source=kv(line);last_stage='SOURCE_BUFFER_OK'
                elif line.startswith('INPUT_OK,'):
                    if model is None or inp is not None or rows:
                        raise RuntimeError('Unerwarteter/mehrfacher INPUT_OK')
                    inp=kv(line);last_stage='INPUT_OK'
                elif line.startswith('OUTPUT_OK,'):
                    if inp is None or outp is not None or rows:
                        raise RuntimeError('Unerwarteter/mehrfacher OUTPUT_OK')
                    outp=kv(line);last_stage='OUTPUT_OK'
                elif line.startswith('WARMUP_DONE,'):
                    if source is None or warmup is not None or rows:
                        raise RuntimeError('Unerwarteter/mehrfacher WARMUP_DONE (ARENA_OK/SOURCE_BUFFER_OK fehlt)')
                    warmup=kv(line);last_stage='WARMUP_DONE'
                    print(f'WARMUP_DONE_RECEIVED variant={a.variant} cycles={warmup.get("cycles")}',flush=True)
                elif line.startswith('MEMORY,'):
                    if memory is not None or len(rows)!=n:
                        raise RuntimeError('Unerwartetes/mehrfaches MEMORY-Protokoll')
                    memory=kv(verify_crc(line));last_stage='MEMORY'
                elif line.startswith('MEAS,'):
                    if warmup is None or inp is None or outp is None:
                        raise RuntimeError('Messwerte vor abgeschlossenem Warmup/Tensorprotokoll')
                    parts=verify_crc(line).split(',')
                    if len(parts)!=15:raise RuntimeError('Unerwartetes MEAS-Format: '+line)
                    rows.append(dict(variant=parts[1],round=int(parts[2]),image_index=int(parts[3]),image_id=parts[4],state_id=parts[5],
                        total_us=int(parts[6]),invoke_us=int(parts[7]),input_us=int(parts[8]),p_screw=float(parts[9]),p_nut=float(parts[10]),p_washer=float(parts[11]),
                        d_screw=int(parts[12]),d_nut=int(parts[13]),d_washer=int(parts[14])))
                    last_stage='MEAS'
                    if len(rows)>n:raise RuntimeError('Zu viele MEAS-Nachrichten')
                elif line.startswith('ROUND_DONE,'):
                    completed=kv(line)
                    expected_round=len(rows)//24-1
                    if (len(rows)!=24*(completed_rounds+1) or expected_round!=completed_rounds
                            or completed.get('variant')!=a.variant
                            or int(completed.get('round','-1'))!=expected_round
                            or int(completed.get('cycles','-1'))!=len(rows)):
                        raise RuntimeError('Fehlerhafte/fehlende ROUND_DONE-Bestaetigung: '+line)
                    completed_rounds+=1
                    last_stage=f'ROUND_DONE {len(rows)}/{n}'
                    print(f'BENCHMARK_PROGRESS variant={a.variant} {len(rows)}/{n} '
                          f'({len(rows)*100/n:.1f}%)',flush=True)
                elif line.startswith('BENCHMARK_DONE,'):done=kv(line);break
                elif line.startswith('ERR,ARENA_NOT_FEASIBLE,') or line.startswith('ERR,ARENA_ALLOC,'):
                    if not is_sram:
                        raise RuntimeError('PSRAM-Hauptmessung fehlgeschlagen: '+line)
                    arena_infeasible=kv(line)
                    break
                elif line.startswith('ERR,') or line.startswith('BENCHMARK_ABORT'):
                    raise RuntimeError('ESP32-Firmware meldet Fehler: '+line)
                elif start is not None:
                    raise RuntimeError('Unerwartete Firmware-Ausgabe waehrend des Benchmarks '
                                       f'(nach {last_stage}, MEAS={len(rows)}/{n}): '+line[:240])
                else:
                    unexpected_serial.append(line[:240])
        if done is None and arena_infeasible is None:
            raise RuntimeError(f'Gesamt-Timeout vor BENCHMARK_DONE, MEAS={len(rows)}/{n}, zuletzt {last_stage}')
    except Exception as e:
        serial_error=str(e)
    if serial_error:
        if unexpected_serial:
            print('LETZTE_NICHTPROTOKOLL_ZEILEN:',file=sys.stderr)
            for line in unexpected_serial:print('  '+line,file=sys.stderr)
        raise SystemExit(serial_error)
    if arena_infeasible is not None:
        folder=wr/'results'/'benchmark_runs'/a.run_id/'variants'
        folder.mkdir(parents=True,exist_ok=True)
        dump_json({'variant':a.variant,'seed':m['seed'],'resolution':m['resolution'],
                   'status':'not_feasible','arena_location':'internal',
                   'reason':'insufficient_contiguous_internal_sram',
                   'required_bytes':int(arena_infeasible.get('required',0)),
                   'largest_block_bytes':int(arena_infeasible.get('largest_block',0))},
                  folder/f'{a.variant}.json')
        print(f'SRAM_NOT_FEASIBLE variant={a.variant} '
              f"required={arena_infeasible.get('required','?')} "
              f"largest_block={arena_infeasible.get('largest_block','?')}")
        return
    if not (start and done and memory and device and model and arena and source and inp and outp and warmup):
        raise SystemExit('Unvollstaendige Firmwaremessung (Start/Ende/Messdaten fehlen).')
    if (start.get('variant')!=a.variant or done.get('variant')!=a.variant
            or len(rows)!=n or int(done.get('measured_cycles',-1))!=n
            or completed_rounds!=int(cfg['measured_rounds'])):
        raise SystemExit(f'Messprotokoll unvollstaendig: {len(rows)} statt {n} Zyklen, '
                         f'{completed_rounds} statt {cfg["measured_rounds"]} Runden')
    if int(warmup.get('cycles',-1))!=24*int(cfg['warmup_rounds']):raise SystemExit('Warm-up fehlt')
    if int(model.get('bytes',-1))!=int(meta['model_bytes']):raise SystemExit('Modellgroesse falsch')
    w,h=map(int,m['resolution'])
    expected_src=w*h if int(meta['input_bit_depth'])==8 else w*h//2
    expected_ten=w*h*(4 if meta['method']=='FP32' else 1)
    if (arena.get('location') != expected_location
            or int(arena.get('reserved_bytes',-1))!=int(memory.get('arena_reserved_bytes',-2))
            or int(arena.get('used_bytes',-1))!=int(memory.get('arena_used_bytes',-2))
            or int(arena.get('probe_used_bytes',-1))!=int(memory.get('arena_probe_used_bytes',-2))):
        raise SystemExit('ARENA_OK/MEMORY inkonsistent oder Arena-Speicherort falsch')
    if source.get('location')!='PSRAM' or int(source.get('bytes',-1))!=expected_src:
        raise SystemExit('SOURCE_BUFFER_OK fehlt oder Bildquellpuffer stimmt nicht')
    if memory.get('arena_location') != expected_location:
        raise SystemExit('Arena-Speicherort falsch: '+str(memory.get('arena_location')))
    if int(memory.get('arena_reserved_bytes',-1)) < int(memory.get('arena_used_bytes',0)):
        raise SystemExit('Unplausibler Tensor-Arena-Bedarf')
    if int(memory.get('source_buffer_bytes',-1))!=expected_src or int(memory.get('input_tensor_bytes',-1))!=expected_ten:
        raise SystemExit('Bildquellpuffer oder Eingabetensor nicht zur Aufloesung passend')
    if (memory.get('measurement_buffer_location')!='psram'
            or int(memory.get('measurement_buffer_payload_bytes',-1))!=864
            or memory.get('heap_peak_scope')!='model_setup_first_invoke_warmup_first_measured_round_excluding_status_output'):
        raise SystemExit('Speicherprotokoll der Messinfrastruktur inkonsistent')
    for region in ('internal','psram'):
        before=int(memory[f'{region}_free_before_buffers'])
        after=int(memory[f'{region}_free_after_buffers'])
        if not (before>=after>=0):raise SystemExit('Unplausible Pufferallokation: '+region)
    if int(memory['psram_free_before_buffers'])-int(memory['psram_free_after_buffers'])<864:
        raise SystemExit('Messpuffer nicht vollstaendig im PSRAM ausgewiesen')
    ref_path=wr/'assets'/meta['golden'];reference={}
    with ref_path.open(newline='',encoding='utf-8') as f:
        for row in csv.DictReader(f):reference[int(row['image_index'])]=row
    if len(reference)!=24:raise SystemExit('24 Golden Vectors fehlen')
    if meta['method']!='FP32' and (abs(float(inp['scale']) - 1.0/128.0) > 1e-8 or int(inp['zero_point']) != 0):
        raise SystemExit('INT8-Eingangsskalierung weicht von (g-128)/128 ab')
    if meta['method']=='FP32':
        atol=float(cfg['fp32_equivalence_atol'])
    else:
        atol=float(meta['output_scale'])+max(1e-7,float(meta['output_scale'])*1e-6)
    if meta['method']!='FP32' and (abs(float(outp['scale'])-float(meta['output_scale']))>1e-8 or int(outp['zero_point'])!=int(meta['output_zero_point'])):
        raise SystemExit('Ausgangsquantisierung PC/MCU unterschiedlich')
    differences=[];mismatches=0;repeat={};postprocessing_warnings=[]
    for k,row in enumerate(rows):
        expected_round=k//24; expected_image=k%24
        if row['round']!=expected_round or row['image_index']!=expected_image or row['variant']!=a.variant:
            raise SystemExit('Messreihenfolge nicht deterministisch')
        r=reference[expected_image]
        if row['image_id']!=r['image_id'] or row['state_id']!=r['state_id']:
            raise SystemExit('Bildidentitaet passt nicht zu Golden Vector')
        post_us=row['total_us']-row['input_us']-row['invoke_us']
        if row['invoke_us']<=0 or row['input_us']<0 or post_us<0:
            raise SystemExit(f'Unmoegliche Zeitstempel in Runde {expected_round}, Bild {expected_image}: '
                             f'total={row["total_us"]}, input={row["input_us"]}, invoke={row["invoke_us"]}')
        if post_us>POST_US_WARNING_US:
            postprocessing_warnings.append({'round':expected_round,'image_index':expected_image,
                                             'post_us':post_us})
        for cls in ('screw','nut','washer'):
            val=row['p_'+cls]
            if not math.isfinite(val):raise SystemExit('Nicht-endliche MCU-Ausgabe')
            differences.append(abs(val-float(r['p_'+cls])))
            mismatches+=int(row['d_'+cls]!=int(r['d_'+cls]))
            repeat.setdefault((expected_image,cls),[]).append(val)
    maxdiff=max(differences);spread=max(max(x)-min(x) for x in repeat.values())
    passed=(maxdiff<=atol and mismatches==0)
    folder=wr/'results'/'benchmark_runs'/a.run_id/'variants';folder.mkdir(parents=True,exist_ok=True)
    out_csv=folder/f'{a.variant}.csv';out_json=folder/f'{a.variant}.json'
    with out_csv.open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=['round','image_index','image_id','state_id','total_us','invoke_us','input_us','p_screw','p_nut','p_washer','d_screw','d_nut','d_washer'])
        writer.writeheader();writer.writerows([{k:v for k,v in row.items() if k!='variant'} for row in rows])
    total=[x['total_us'] for x in rows];invoke=[x['invoke_us'] for x in rows];input_times=[x['input_us'] for x in rows]
    values=dict(variant=a.variant,status='ok',seed=m['seed'],resolution=m['resolution'],n=len(rows),
                role=('sram_supplement' if is_sram else meta['role']),model_variant=meta['model_variant'],source_bit_depth=meta['input_bit_depth'],
                arena_location=expected_location,
                total_us_median=statistics.median(total),total_us_p95=percentile(total,95),
                invoke_us_median=statistics.median(invoke),invoke_us_p95=percentile(invoke,95),
                input_us_median=statistics.median(input_times),input_us_p95=percentile(input_times,95),
                memory=memory,device=device,
                equivalence=dict(passed=passed,max_abs_difference=maxdiff,tolerance=atol,
                                 decision_mismatches=mismatches,max_repeat_spread=spread),
                input_tensor=inp,output_tensor=outp,
                timing_diagnostics={'postprocessing_warning_threshold_us':POST_US_WARNING_US,
                                    'postprocessing_warning_count':len(postprocessing_warnings),
                                    'requires_review':bool(postprocessing_warnings),
                                    'postprocessing_warnings':postprocessing_warnings})
    dump_json(values,out_json)
    if postprocessing_warnings:
        print(f'TIMING_REVIEW_REQUIRED variant={a.variant} count={len(postprocessing_warnings)} '
              'postprocessing_us above diagnostic threshold; check raw CSV before interpreting',flush=True)
    print(f'MEASUREMENT_OK variant={a.variant} rows={len(rows)} output={out_csv}')
    print(f'PC_MCU_EQUIVALENCE {"OK" if passed else "FAILED"} max_diff={maxdiff:.8g} mismatches={mismatches}')
    if not passed:raise SystemExit('Referenzabgleich fehlgeschlagen; Ergebnis gespeichert, weitere Varianten gestoppt.')
if __name__=='__main__':main()