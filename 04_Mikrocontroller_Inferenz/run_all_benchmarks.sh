#!/usr/bin/env bash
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
#   04_Mikrocontroller_Inferenz/run_all_benchmarks.sh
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



set -euo pipefail
cd "$(dirname "$0")"
. scripts/common.sh
[ "$#" -ge 2 ] && [ "$#" -le 3 ] || { echo 'Nutzung: ./run_all_benchmarks.sh <SERIAL_PORT> <WORK_ROOT> [RUN_ID]' >&2; exit 2; }
PORT="$1"
WORK_ROOT="$(require_work_root "$2")"
RUN_ID="${3:-$(date -u +%Y%m%dT%H%M%SZ)}"
validate_run_id "$RUN_ID"
MANIFEST="$WORK_ROOT/assets/manifest.json"
[ -f "$MANIFEST" ] || { echo 'Zuerst prepare_assets.sh ausfuehren' >&2; exit 1; }
VARIANT_LINES="$("$WORK_ROOT/host_venv/bin/python" - "$MANIFEST" <<'PY'
import json,sys
m=json.load(open(sys.argv[1],encoding='utf-8'))
main=m['main_variants']; cross=m['cross_input_variants']; res=m['resolution']
if m.get('experiment_type') == 'dithering':
    if res != [96,96] or len(main)!=6 or cross:
        raise SystemExit('Ungueltiges Dithering-Modellpaket')
else:
    if len(main)!=9 or (res == [96,96] and len(cross)!=12) or (res == [128,128] and cross):
        raise SystemExit('Ungueltiges 96x96-/128x128-Modellpaket')
for key in main + cross:
    if key not in m['variants']:
        raise SystemExit('Modellreferenz fehlt: '+key)
    print(key)
if res==[96,96] and m.get('experiment_type')=='main':
    for base in ('8ptq','8qat','4rptq','4rqat','4cptq','4cqat'):
        if base not in m['variants']:
            raise SystemExit('INT8-SRAM-Modell fehlt: '+base)
        print(base+'_sram')
PY
)"
VARIANTS=()
while IFS= read -r variant; do
  [ -z "$variant" ] || VARIANTS+=("$variant")
done <<< "$VARIANT_LINES"
[ "${#VARIANTS[@]}" -gt 0 ] || { echo 'Leere Variantenliste' >&2; exit 1; }
for VARIANT in "${VARIANTS[@]}"; do
  echo "===== MCU-Benchmark: $VARIANT ====="
  ./run_variant.sh "$VARIANT" "$PORT" "$WORK_ROOT" "$RUN_ID"
done
"$WORK_ROOT/host_venv/bin/python" tools/evaluate_all.py --work-root "$WORK_ROOT" --run-id "$RUN_ID"
echo "RUN_ALL_BENCHMARKS_OK run_id=$RUN_ID"