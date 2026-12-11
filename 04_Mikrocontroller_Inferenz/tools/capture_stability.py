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
#   04_Mikrocontroller_Inferenz/tools/capture_stability.py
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



import argparse,json,time,datetime,sys
from pathlib import Path
import serial
from common import work_root,dump_json

def kv(line):return dict(x.split('=',1) for x in line.split(',')[1:] if '=' in x)

def main():
    ap=argparse.ArgumentParser()
    for name in ('variant','port','work_root','run_id'):ap.add_argument('--'+name.replace('_','-'),required=True)
    a=ap.parse_args();wr=work_root(a.work_root)
    manifest=json.loads((wr/'assets'/'manifest.json').read_text(encoding='utf-8'))
    if manifest.get('experiment_type') not in ('main', 'dithering') or manifest.get('resolution') not in ([96,96], [128,128]):
        raise SystemExit('Stabilitaetstest: ungueltige Modellquelle')
    cfg=json.loads((Path(__file__).resolve().parents[1]/'config'/'benchmark.json').read_text())
    seconds=int(cfg['stability_seconds']);device=None;ready=None;done=None;boots=0;errors=[];heartbeats=0
    print(f'STABILITY_CAPTURE_START variant={a.variant} port={a.port}',flush=True)
    with serial.Serial(a.port,int(cfg['serial_baud']),timeout=1) as ser:
        ser.setDTR(False);ser.setRTS(False)
        now=time.monotonic()
        deadline=now+seconds+300
        startup_deadline=now+int(cfg['benchmark_startup_timeout_seconds'])
        last_rx=now
        last_notice=now
        unexpected=[]
        while time.monotonic()<deadline:
            raw=ser.readline()
            now=time.monotonic()
            if ready is None and now>startup_deadline:
                raise SystemExit('Kein STAB_READY innerhalb des Starttimeouts: USB-Konsole, Port und Reset kontrollieren')
            if not raw:
                if ready is not None and now-last_rx>int(cfg['benchmark_idle_timeout_seconds']):
                    raise SystemExit(f'Kein serieller Fortschritt im Stabilitaetstest seit {now-last_rx:.0f}s')
                if now-last_notice>30:
                    print(f'STABILITY_WAIT variant={a.variant} ready={ready is not None} heartbeats={heartbeats}',flush=True)
                    last_notice=now
                continue
            line=raw.decode('utf-8','replace').strip()
            if not line:continue
            last_rx=now
            if line.startswith('DEVICE_INFO,'):device=kv(line)
            elif line.startswith('STAB_BOOT,'):
                boots+=1
                print(f'STABILITY_BOOT variant={a.variant} boots={boots}',flush=True)
            elif line.startswith('STAB_READY,'):
                ready=kv(line)
                print(f'STABILITY_READY variant={a.variant}',flush=True)
            elif line.startswith('STAB_HEARTBEAT,'):
                heartbeats+=1
                if heartbeats%10==0:print(f'STABILITY_PROGRESS variant={a.variant} {line}',flush=True)
            elif line.startswith('STAB_ERROR,'):
                errors.append(line);break
            elif line.startswith('STAB_DONE,'):done=kv(line);break
            elif line.startswith('ERR,'):
                errors.append(line);break
            elif len(unexpected)<10:unexpected.append(line[:200])
    if not ready and unexpected:
        print('Letzte andere serielle Meldungen: '+' | '.join(unexpected),file=sys.stderr)
    pass_result=(bool(ready) and bool(done) and boots==1 and not errors and heartbeats>0
                 and int(done.get('elapsed_us',0))>=seconds*1000000)
    outdir=wr/'results'/'stability_runs'/a.run_id;outdir.mkdir(parents=True,exist_ok=True)
    result={'variant':a.variant,'seed':json.loads((wr/'assets'/'manifest.json').read_text())['seed'],
            'duration_s':seconds,'input_source':'stored_verification_set',
            'passed':pass_result,'cycles':int((done or {}).get('cycles',0)),
            'actual_elapsed_us':int((done or {}).get('elapsed_us',0)),
            'boot_events':boots,'error_events':errors,'heartbeat_count':heartbeats,
            'device':device}
    dump_json(result,outdir/f'{a.variant}.json')
    print(f'STABILITY_DONE variant={a.variant} passed={pass_result} file={outdir/f"{a.variant}.json"}')
    if not pass_result:sys.exit(1)
if __name__=='__main__':main()