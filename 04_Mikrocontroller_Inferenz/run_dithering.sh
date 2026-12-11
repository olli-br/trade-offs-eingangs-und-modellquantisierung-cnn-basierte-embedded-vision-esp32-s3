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
#   04_Mikrocontroller_Inferenz/run_dithering.sh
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
[ "$#" -ge 4 ] && [ "$#" -le 5 ] || {
  echo 'Nutzung: ./run_dithering.sh <96x96-HAUPTLAUF> <DITHERING-LAUF> <SERIAL_PORT> <WORK_ROOT> [RUN_ID]' >&2
  exit 2
}
HAUPT="$1"
DITHER="$2"
PORT="$3"
WORK_ROOT="$(require_work_root "$4")"
RUN_ID="${5:-BA_DITHER_$(date -u +%Y%m%dT%H%M%SZ)}"
validate_run_id "$RUN_ID"
ensure_idf
[ -x "$WORK_ROOT/host_venv/bin/python" ] || ./setup_host.sh "$WORK_ROOT"
./prepare_assets.sh "$HAUPT" "$WORK_ROOT" "$DITHER"
"$WORK_ROOT/host_venv/bin/python" - "$WORK_ROOT/assets/manifest.json" <<'PYRES'
import json,sys
m=json.load(open(sys.argv[1],encoding='utf-8'))
if m.get('resolution') != [96,96] or m.get('experiment_type') != 'dithering' or len(m['main_variants']) != 6:
    raise SystemExit('Ungueltiger Dithering-Zusatzvergleich')
PYRES
./run_all_benchmarks.sh "$PORT" "$WORK_ROOT" "$RUN_ID"
if [ "${MCU_KEEP_BUILD:-0}" != 1 ]; then
  rm -rf -- "$WORK_ROOT/build/$RUN_ID" "$WORK_ROOT/generated"
  rmdir "$WORK_ROOT/build" 2>/dev/null || true
fi