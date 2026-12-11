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
#   05_Mikrocontroller_Stabilitaetstest/tools/quant_benchmark.py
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
import csv
import gzip
import json
import platform
import statistics
import sys
import time
import zlib
from collections import defaultdict
from pathlib import Path
import serial
from common import check_crc, dump_json, kv, load_config, work_root
from capture_camera_stability import Run, utc_now
from serial_devices import DeviceError, EspLink, RigController

METHODS = ('8bit_direct', 'round_direct', 'cut_direct', 'round_packed', 'cut_packed')
DESTINATIONS = ('sram', 'psram')
CSV_FIELDS = ('frame', 'resolution', 'location', 'method', 'reps',
              'elapsed_us', 'per_operation_us', 'diff_pixels',
              'digest', 'pixels', 'packed_bytes')

def quantize(x, method):
    if method == '8bit_direct':
        return x
    if method.startswith('round_'):
        return 17 * ((15 * x + 127) // 255)
    if method.startswith('cut_'):
        return (x & 0xf0) | 8
    raise ValueError(method)

def summarize(samples):
    groups = defaultdict(list)
    for s in samples:
        groups[(s['location'], s['method'])].append(s['per_operation_us'])
    out = []
    for (location, method), times in sorted(groups.items()):
        times = sorted(times)
        n = len(times)
        out.append({
            'location': location, 'method': method, 'frames': n,
            'mean_us': statistics.mean(times),
            'median_us': statistics.median(times),
            'stddev_us': statistics.stdev(times) if n > 1 else None,
            'min_us': times[0], 'max_us': times[-1],
            'p95_nearest_rank_us': times[max(0, (95*n + 99)//100 - 1)],
        })
    return out

def paired_differences(samples):
    """Gepaart pro Frame und Speicherort. Das sind DIFFERENZEN kompletter
    Transformationen, KEINE isolierte mathematische Rechenzeit eines Operators.
    """
    by = {(s['frame'], s['location'], s['method']): s['per_operation_us'] for s in samples}
    pairs = (
        ('round_direct', 'cut_direct'),
        ('round_direct', '8bit_direct'),
        ('cut_direct', '8bit_direct'),
        ('round_packed', 'round_direct'),
        ('cut_packed', 'cut_direct'),
        ('round_packed', 'cut_packed'),
    )
    out = []
    for loc in DESTINATIONS:
        ids = sorted({f for f,l,m in by if l == loc})
        for a,b in pairs:
            diffs=[by[f,loc,a]-by[f,loc,b] for f in ids if (f,loc,a) in by and (f,loc,b) in by]
            if not diffs:
                continue
            out.append(dict(location=loc, method_a=a, method_b=b, difference='a_minus_b',
                            frames=len(diffs),mean_delta_us=statistics.mean(diffs),
                            median_delta_us=statistics.median(diffs),
                            stddev_delta_us=statistics.stdev(diffs) if len(diffs)>1 else None))
    return out

def primary_comparison(samples, primary_location, resolution):
    """Primaerer Quantisierungsvergleich am echten INT8-Eingangstensor.

    Speicherort ist kontrollierte Versuchsbedingung: 96x96 -> interner SRAM,
    128x128 -> PSRAM. Prozentwerte/-vergleiche zwischen Aufloesungen waeren
    durch die unterschiedlichen Zielspeicher verzerrt; primaer nur innerhalb
    derselben Aufloesung / desselben Speicherorts vergleichen.
    """
    subset = [s for s in samples if s['location'] == primary_location]
    by = {(s['frame'], s['method']): s['per_operation_us'] for s in subset}
    frames = sorted(set(s['frame'] for s in subset))
    results = []
    for name in ('cut_direct', 'round_direct', '8bit_direct', 'cut_packed', 'round_packed'):
        vals = [by[f, name] for f in frames]
        results.append(dict(resolution=resolution, target_location=primary_location,
                            method=name, frames=len(vals), mean_us=statistics.mean(vals),
                            median_us=statistics.median(vals),
                            stddev_us=(statistics.stdev(vals) if len(vals)>1 else None),
                            min_us=min(vals), max_us=max(vals)))
    pairs = []
    for a,b in (('round_direct','cut_direct'),('cut_direct','8bit_direct'),
                ('round_direct','8bit_direct'),('cut_packed','cut_direct'),
                ('round_packed','round_direct')):
        delta = [by[f,a]-by[f,b] for f in frames]
        pairs.append(dict(resolution=resolution, target_location=primary_location,
                          method_a=a, method_b=b, frames=len(delta),
                          mean_delta_us=statistics.mean(delta),
                          median_delta_us=statistics.median(delta),
                          stddev_delta_us=(statistics.stdev(delta) if len(delta)>1 else None)))
    return dict(target_location=primary_location, method_summary=results,
                paired_differences=pairs,
                interpretation='Gemessen wird die gesamte Eingabetransformation inklusive Zielspeicher-Schreiben. Die Differenz zu 8bit_direct approximiert den quantisierungsbedingten Zusatzaufwand; es ist keine isolierte CPU-Instruktionszeit.')

def validate_samples(samples, frame_images, skipped, frames, resolution, reps):
    active = [k for k in DESTINATIONS if k not in skipped]
    if not active:
        raise DeviceError('Kein Ziel-Speicher verfuegbar')
    expected = {(f, loc, method) for f in range(frames) for loc in active for method in METHODS}
    actual = {(s['frame'], s['location'], s['method']) for s in samples}
    if len(samples) != len(expected) or actual != expected:
        raise DeviceError(f'Fehlende/duplizierte Quantisierungsergebnisse: {len(samples)} statt {len(expected)}')
    for s in samples:
        if s['resolution'] != resolution or s['reps'] != reps or s['pixels'] != resolution*resolution:
            raise DeviceError('Unpassende Aufloesung oder Wiederholungsanzahl')
        if s['diff_pixels'] != 0 or s['elapsed_us'] <= 0:
            raise DeviceError(f'Pixelabweichung oder leere Messzeit: {s}')
        if s['packed_bytes'] != (resolution*resolution//2 if s['method'].endswith('_packed') else 0):
            raise DeviceError('Unerwarteter Packpufferbedarf')
    by = {(s['frame'], s['location'], s['method']):s for s in samples}
    for f in range(frames):
        for loc in active:
            for direct,packed in (('round_direct','round_packed'),('cut_direct','cut_packed')):
                if by[f,loc,direct]['digest'] != by[f,loc,packed]['digest']:
                    raise DeviceError(f'Direct/Pack liefern unterschiedliche Tensoren bei Frame {f}, {loc}')
        if len(active) == 2:
            for method in METHODS:
                if by[f,'sram',method]['digest'] != by[f,'psram',method]['digest']:
                    raise DeviceError(f'SRAM/PSRAM unterschiedliche Pixelwerte Frame {f}, {method}')
    if set(frame_images) != {0, frames-1}:
        raise DeviceError('Pruefbilder des ersten und letzten Frames fehlen')
    for f, data in frame_images.items():
        if len(data) != resolution*resolution:
            raise DeviceError('Pruefbild-Groesse falsch')
        for method in METHODS:
            transformed = bytes((quantize(x,method)-128) & 255 for x in data)
            checksum = f'{zlib.crc32(transformed):08x}'
            for loc in active:
                if by[f,loc,method]['digest'] != checksum:
                    raise DeviceError(f'Host-Referenz mismatch Frame {f}, {loc}, {method}')
    return active

def execute(args):
    cfg = load_config()
    bench = cfg['quant_benchmark']
    if args.variant not in bench['variants']:
        raise DeviceError('Keine Quantbenchmark-Referenzvariante: ' + args.variant)
    wr = work_root(args.work_root)
    manifest = json.loads((wr/'assets/manifest.json').read_text(encoding='utf-8'))
    resolution = int(manifest['variants'][args.variant]['resolution'][0])
    frames, reps = int(bench['frames_per_resolution']), int(bench['repetitions_per_frame'])
    expected_resolution = 96 if args.variant == '8qat_sram' else 128
    if resolution != expected_resolution or manifest['variants'][args.variant]['input_variant']!='8bit':
        raise DeviceError('Vorgegebenes Referenzmodell passt nicht zur Aufloesung')
    outdir = wr/'results'/'quant_benchmark_runs'/args.run_id
    outdir.mkdir(parents=True, exist_ok=True)
    result_path = outdir/(args.variant+'.json')
    if result_path.exists():
        raise DeviceError(f'Quantbenchmark-Ergebnis existiert schon: {result_path}')
    report = dict(schema=1, variant=args.variant, resolution=resolution,
                  mode='quantization_microbenchmark', passed=False,
                  started_utc=utc_now(), frames_requested=frames,
                  reps_per_frame=reps, run_id=args.run_id,
                  live_path_modified=False, model_weights_modified=False,
                  source='same_live_lanczos_y8_per_frame',
                  timing='timer_surrounds_batch_of_repetitions; image_capture_and_preprocessing_excluded',
                  input_data_cache='same_frame_repeated_with_warmup',
                  methods=list(METHODS), memory_locations=list(DESTINATIONS),
                  host={'python':platform.python_version()}, errors=[])
    raw_path = outdir/(args.variant+'_serial.log.gz')
    csv_path = outdir/(args.variant+'_quant_samples.csv')
    images = {}
    samples = []
    skipped = set()
    done = None
    rig = esp = None
    with gzip.open(raw_path, 'wt', encoding='utf-8') as serial_log:
        try:
            esp=EspLink(args.esp_port,int(cfg['serial_baud']),serial_log)
            from types import SimpleNamespace
            a = SimpleNamespace(variant=args.variant, check_only=True, duration=frames)
            runtime = Run(a,cfg,manifest,outdir)
            runtime.connect_esp(esp)
            runtime.read_info(esp)
            report['arena']=runtime.result.get('arena')
            report['memory_init']=runtime.result.get('memory_init')
            report['camera']=runtime.result.get('camera')
            rig=RigController(args.rig_port,int(cfg['serial_baud']))
            runtime.prepare_scene(rig)
            report['rig']=runtime.result.get('rig')
            esp.send(f'QB {frames} {reps}')
            deadline = time.monotonic()+20*60
            last_rx = time.monotonic()
            with csv_path.open('w',encoding='utf-8',newline='') as file:
                writer=csv.DictWriter(file,fieldnames=CSV_FIELDS)
                writer.writeheader()
                while time.monotonic()<deadline:
                    line=esp.readline(2.0)
                    if line is None:
                        if time.monotonic()-last_rx>120:
                            raise DeviceError('Quantbenchmark: 120 s keine Board-Rueckmeldung')
                        continue
                    last_rx=time.monotonic()
                    if line.startswith('QB_ERROR,'):
                        raise DeviceError('Firmware-Quantbenchmark: '+line)
                    header=esp.frame_header(line)
                    if header:
                        kind,fid,w,h,data=esp.read_frame(header,120)
                        if kind!='qbimg' or (w,h)!=(resolution,resolution) or not fid.startswith('f'):
                            raise DeviceError('Unerwartete Quantbenchmark-Bilduebertragung')
                        index=int(fid[1:]); images[index]=data
                        from PIL import Image
                        p=outdir/f'{args.variant}_quant_frame_{index}.png'
                        Image.frombytes('L',(w,h),data).save(p)
                        continue
                    if ',crc32=' not in line:
                        continue
                    payload=check_crc(line)
                    if payload is None:
                        raise DeviceError('CRC-Fehler im Quantbenchmark: '+line[:150])
                    name=payload.split(',',1)[0]
                    attrs=kv(payload)
                    if name=='QB_SKIP':
                        loc=attrs['location']
                        if loc not in DESTINATIONS or loc in skipped:
                            raise DeviceError('Unerwartetes Skip-Ereignis')
                        skipped.add(loc)
                        report.setdefault('skips',[]).append(attrs)
                        print(f'QUANT_BENCHMARK_SKIP variant={args.variant} {attrs}',flush=True)
                    elif name=='QB_START':
                        report['device_start']=attrs
                        if (attrs.get('variant')!=args.variant or
                            int(attrs['resolution'])!=resolution or
                            int(attrs['frames'])!=frames or int(attrs['reps'])!=reps or
                            attrs.get('source_location')!='psram'):
                            raise DeviceError('Board meldet unerwartete Quantbenchmark-Parameter')
                    elif name=='QB_FRAME':
                        report.setdefault('frames',[]).append(attrs)
                    elif name=='QB_SAMPLE':
                        s={k:attrs[k] for k in CSV_FIELDS if k in attrs and k!='per_operation_us'}
                        for k in ('frame','resolution','reps','elapsed_us','diff_pixels','pixels','packed_bytes'):
                            s[k]=int(s[k])
                        s['per_operation_us']=s['elapsed_us']/s['reps']
                        if (s['location'] not in DESTINATIONS or s['method'] not in METHODS or
                            s['frame'] < 0 or s['frame'] >= frames):
                            raise DeviceError('Unzulaessige Methodik in QB_SAMPLE')
                        writer.writerow(s)
                        samples.append(s)
                    elif name=='QB_DONE':
                        done=attrs
                        break
                else:
                    raise DeviceError('Timeout: QB_DONE fehlt')
            if not done or done.get('ok')!='1' or int(done['frames_completed'])!=frames:
                raise DeviceError('Firmware-Quantbenchmark nicht vollstaendig')
            if len(report.get('frames',[]))!=frames:
                raise DeviceError('Fehlende Live-Kameraframes im Vorvergleich')
            if [int(e['index']) for e in report['frames']] != list(range(frames)):
                raise DeviceError('Quantbenchmark: Frame-Indexfehler')
            for index, data in images.items():
                if int(report['frames'][index]['source_sum']) != sum(data):
                    raise DeviceError('Quantbenchmark: Lanczosbild-Pruefsumme ungleich')
            start=report.get('device_start')
            if not start or (start.get('output_sram') == '1') == ('sram' in skipped) or (start.get('output_psram') == '1') == ('psram' in skipped):
                raise DeviceError('SRAM-/PSRAM-Benchmark-Deklaration widerspruechlich')
            report['available_locations']=validate_samples(samples,images,skipped,frames,resolution,reps)
            report['summary']=summarize(samples)
            report['paired_differences']=paired_differences(samples)
            report['samples_count']=len(samples)
            report['primary_comparison']=primary_comparison(
                samples, 'sram' if args.variant == '8qat_sram' else 'psram', resolution)
            report['done']=done
            report['passed']=True
        except KeyboardInterrupt:
            report['errors'].append('Vom Benutzer abgebrochen')
        except (DeviceError, serial.SerialException, OSError, ValueError, KeyError) as e:
            report['errors'].append(f'{type(e).__name__}: {e}')
        finally:
            if rig is not None:
                try:
                    report.setdefault('rig',{})['leds_off_reply']=rig.leds_off()
                    report['rig']['home_reply']=rig.angle(0.0)
                except Exception as exc:
                    report.setdefault('rig',{})['cleanup_error']=str(exc)
                rig.close()
            if esp is not None: esp.close()
            report['finished_utc']=utc_now()
            report['files']={'raw_csv':csv_path.name,'serial_log':raw_path.name,
                             'frame_images':[f'{args.variant}_quant_frame_{i}.png' for i in sorted(images)],
                             'summary_csv':f'{args.variant}_quant_summary.csv',
                             'paired_differences_csv':f'{args.variant}_quant_differences.csv',
                             'primary_comparison_csv':f'{args.variant}_cut_round_comparison.csv',
                             'primary_differences_csv':f'{args.variant}_cut_round_differences.csv'}
            dump_json(report,result_path)
    if report['passed']:
        primary = report['primary_comparison']
        summary_fields = ('resolution','target_location','method','frames','mean_us','median_us',
                          'stddev_us','min_us','max_us')
        with (outdir/(args.variant+'_cut_round_comparison.csv')).open('w',newline='',encoding='utf-8') as stream:
            w=csv.DictWriter(stream,fieldnames=summary_fields);w.writeheader()
            w.writerows(primary['method_summary'])
        delta_fields=('resolution','target_location','method_a','method_b','frames','mean_delta_us',
                      'median_delta_us','stddev_delta_us')
        with (outdir/(args.variant+'_cut_round_differences.csv')).open('w',newline='',encoding='utf-8') as stream:
            w=csv.DictWriter(stream,fieldnames=delta_fields);w.writeheader()
            w.writerows(primary['paired_differences'])
        lines=['location,method,frames,mean_us,median_us,stddev_us,min_us,max_us,p95_nearest_rank_us']
        for row in report['summary']:
            lines.append(','.join(str(row.get(k,'')) for k in
                ('location','method','frames','mean_us','median_us','stddev_us',
                 'min_us','max_us','p95_nearest_rank_us')))
        (outdir/(args.variant+'_quant_summary.csv')).write_text('\n'.join(lines)+'\n',encoding='utf-8')
        with (outdir/(args.variant+'_quant_differences.csv')).open('w',newline='',encoding='utf-8') as stream:
            cols=('location','method_a','method_b','difference','frames','mean_delta_us',
                  'median_delta_us','stddev_delta_us')
            dw=csv.DictWriter(stream,fieldnames=cols)
            dw.writeheader()
            dw.writerows(report['paired_differences'])
    print(f"QUANT_BENCHMARK_DONE variant={args.variant} passed={report['passed']} "
          f"frames={len(report.get('frames',[]))} samples={len(samples)} file={result_path}",flush=True)
    if not report['passed']:
        print('Fehler: '+'; '.join(report['errors']),file=sys.stderr)
        sys.exit(1)

def main():
    ap=argparse.ArgumentParser()
    for field in ('variant','esp-port','rig-port','work-root','run-id'):
        ap.add_argument('--'+field,required=True)
    execute(ap.parse_args())

if __name__=='__main__':
    main()