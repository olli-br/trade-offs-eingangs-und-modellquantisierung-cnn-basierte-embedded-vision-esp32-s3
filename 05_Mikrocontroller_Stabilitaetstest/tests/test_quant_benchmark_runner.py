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
#   05_Mikrocontroller_Stabilitaetstest/tests/test_quant_benchmark_runner.py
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



from pathlib import Path
import subprocess, tempfile, shutil, json, sys, os
r=Path(__file__).resolve().parents[1]
variants=json.loads((r/'config/stability.json').read_text())['selected_variants']
with tempfile.TemporaryDirectory(prefix='m05_qbrunner_') as td:
 t=Path(td); p=t/'project';(p/'scripts').mkdir(parents=True);(p/'config').mkdir()
 out=t/'out';(out/'host_venv'/'bin').mkdir(parents=True)
 (out/'host_venv'/'bin'/'python').symlink_to(sys.executable)
 shutil.copy2(r/'run_all.sh',p/'run_all.sh')
 shutil.copy2(r/'config/stability.json',p/'config/stability.json')
 (p/'scripts/common.sh').write_text('require_dir(){ echo "$1"; }; require_work_root(){ echo "$1"; }; check_ports(){ :; }; validate_run_id(){ :; }; ensure_idf(){ :; };')
 (p/'prepare_assets.sh').write_text('''#!/bin/bash
mkdir -p "$3/assets"
cat > "$3/assets/manifest.json" <<'END'
'''+json.dumps({'variants':{v:{'arena_location':'internal' if v.endswith('_sram') else 'psram'} for v in variants}})+'''
END
''')
 (p/'run_quant_benchmark.sh').write_text('''#!/bin/bash
printf 'QB:%s\\n' "$1" >> "$4/seen.txt"
''')
 (p/'run_variant.sh').write_text('''#!/bin/bash
printf 'STABILITY:%s\\n' "$1" >> "$4/seen.txt"
''')
 for f in ('prepare_assets.sh','run_variant.sh','run_quant_benchmark.sh','run_all.sh'): (p/f).chmod(0o755)
 (t/'dataset').mkdir();(t/'mcu').mkdir()
 pr=subprocess.run([str(p/'run_all.sh'),str(t/'dataset'),str(t/'mcu'),'/dev/fake','/dev/fake2',str(out),'QB_RUN_TEST'], cwd=p, capture_output=True,text=True)
 print(pr.stdout[-400:],pr.stderr[-400:])
 assert pr.returncode==0,pr.stderr+pr.stdout
 seen=(out/'seen.txt').read_text().splitlines()
 exp=['QB:8qat_sram','QB:128_8qat'] + ['STABILITY:'+v for v in variants]
 assert seen==exp,(seen,exp)
 print('RUN_ALL_QUANT_FIRST_AND_SRAM_STABILITY_FIRST_OK',seen)
 # Error in early QB must prevent stability.
 (out/'seen.txt').unlink()
 (p/'run_quant_benchmark.sh').write_text('''#!/bin/bash
printf 'QB:%s\\n' "$1" >> "$4/seen.txt"
exit 19
''')
 pr=subprocess.run([str(p/'run_all.sh'),str(t/'dataset'),str(t/'mcu'),'/dev/fake','/dev/fake2',str(out),'QB_RUN_FAIL'], cwd=p,capture_output=True,text=True)
 assert pr.returncode!=0
 assert (out/'seen.txt').read_text().splitlines()==['QB:8qat_sram']
 print('RUN_ALL_FAIL_FAST_BEFORE_STABILITY_OK')