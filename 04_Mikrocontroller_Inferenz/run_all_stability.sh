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
#   04_Mikrocontroller_Inferenz/run_all_stability.sh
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
if [ "$#" -lt 2 ] || [ "$#" -gt 4 ]; then
  echo 'Nutzung: ./run_all_stability.sh <SERIAL_PORT> <WORK_ROOT> [RUN_ID] [--psram-only]' >&2
  exit 2
fi
PORT="$1"
WORK_ROOT="$(require_work_root "$2")"
RUN_ID="${3:-BA_STABILITY_$(date -u +%Y%m%dT%H%M%SZ)}"
validate_run_id "$RUN_ID"
if [ "$#" -eq 4 ] && [ "$4" != '--psram-only' ]; then
  echo "Ungueltige Option: $4" >&2
  exit 2
fi
[ -x "$WORK_ROOT/host_venv/bin/python" ] || { echo 'Hostumgebung fehlt' >&2; exit 1; }
VARIANT_LINES="$("$WORK_ROOT/host_venv/bin/python" - "$WORK_ROOT/assets/manifest.json" "${4:-}" <<'PYRES'
import json,sys
m=json.load(open(sys.argv[1],encoding='utf-8'))
if m.get('resolution') not in ([96,96], [128,128]) or m.get('experiment_type') not in ('main','dithering'):
    raise SystemExit('Unzulaessiges Modellpaket fuer Stabilitaet')
for variant in m['main_variants']:
    if variant not in m['variants']:
        raise SystemExit('Unbekanntes Modell: '+variant)
    print(variant)
if m['resolution']==[96,96] and m['experiment_type']=='main' and sys.argv[2]!='--psram-only':
    for variant in ('8ptq','8qat','4rptq','4rqat','4cptq','4cqat'):
        print(variant+'_sram')
PYRES
)"
VARIANTS=()
while IFS= read -r variant; do
  [ -z "$variant" ] || VARIANTS+=("$variant")
done <<< "$VARIANT_LINES"
[ "${#VARIANTS[@]}" -gt 0 ] || { echo 'Keine Stabilitaetsmodelle gefunden' >&2; exit 1; }
printf 'STABILITY_BATCH_START run_id=%s variants=%s\n' "$RUN_ID" "${VARIANTS[*]}"
for variant in "${VARIANTS[@]}"; do
  printf 'STABILITY_BEGIN %s\n' "$variant"
  ./run_stability.sh "$variant" "$PORT" "$WORK_ROOT" "$RUN_ID"
done
printf 'STABILITY_BATCH_DONE run_id=%s count=%s\n' "$RUN_ID" "${#VARIANTS[@]}"