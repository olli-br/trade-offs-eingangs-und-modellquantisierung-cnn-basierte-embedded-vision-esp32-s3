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
#   04_Mikrocontroller_Inferenz/run_primary.sh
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
[ "$#" -ge 3 ] && [ "$#" -le 4 ] || {
  echo 'Nutzung: ./run_primary.sh <96x96-ODER-128x128-DURCHLAUF> <SERIAL_PORT> <WORK_ROOT> [RUN_ID]' >&2
  exit 2
}
MODEL_RUN="$1"
PORT="$2"
WORK_ROOT="$(require_work_root "$3")"
RUN_ID="${4:-$(date -u +%Y%m%dT%H%M%SZ)}"
validate_run_id "$RUN_ID"
ensure_idf
if [ ! -x "$WORK_ROOT/host_venv/bin/python" ]; then
  ./setup_host.sh "$WORK_ROOT"
fi
./prepare_assets.sh "$MODEL_RUN" "$WORK_ROOT"
"$WORK_ROOT/host_venv/bin/python" - "$WORK_ROOT/assets/manifest.json" "${MCU_EXPECT_RESOLUTION:-96}" <<'PYRES'
import json,sys
m=json.load(open(sys.argv[1],encoding='utf-8'))
size=int(sys.argv[2])
if m.get('resolution') != [size,size] or m.get('experiment_type') != 'main':
    raise SystemExit(f'Erwartete {size}x{size}-Hauptmodelle fehlen')
if len(m['main_variants']) != 9:
    raise SystemExit('Unvollstaendige Hauptmodellliste')
PYRES
./run_all_benchmarks.sh "$PORT" "$WORK_ROOT" "$RUN_ID"
if [ "${MCU_KEEP_BUILD:-0}" != "1" ]; then
  rm -rf -- "$WORK_ROOT/build/$RUN_ID" "$WORK_ROOT/generated"
  rmdir "$WORK_ROOT/build" 2>/dev/null || true
  echo "TEMP_BUILD_CLEANED run_id=$RUN_ID"
fi