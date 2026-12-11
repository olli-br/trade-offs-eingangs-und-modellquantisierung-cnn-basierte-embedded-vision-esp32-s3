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
#   04_Mikrocontroller_Inferenz/run_variant.sh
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
cd "$(dirname "$0")"; . scripts/common.sh
[ "$#" -ge 3 ] && [ "$#" -le 4 ] || { echo "Nutzung: $0 <VARIANTE> <SERIAL_PORT> <WORK_ROOT> [RUN_ID]"; exit 2; }
VARIANT="$1";check_variant "$VARIANT"; PORT="$2"
WORK_ROOT="$(require_work_root "$3")";RUN_ID="${4:-$(date -u +%Y%m%dT%H%M%SZ)}";validate_run_id "$RUN_ID"
if [ -f "$WORK_ROOT/results/benchmark_runs/$RUN_ID/variants/$VARIANT.json" ]; then echo 'Variante fuer diese RUN_ID bereits gemessen' >&2; exit 2; fi
./build_variant.sh "$VARIANT" "$WORK_ROOT" "$RUN_ID"
FLASH_LOG="$WORK_ROOT/build/$RUN_ID/$VARIANT/flash.log"
echo "FLASH_START variant=$VARIANT port=$PORT"
if ! (cd firmware && idf.py -B "$WORK_ROOT/build/$RUN_ID/$VARIANT" -p "$PORT" flash >"$FLASH_LOG" 2>&1); then
  tail -n 100 "$FLASH_LOG" >&2
  echo "FLASH_FAILED variant=$VARIANT log=$FLASH_LOG" >&2
  exit 1
fi
echo "FLASH_OK variant=$VARIANT"
"$WORK_ROOT/host_venv/bin/python" tools/capture_benchmark.py --variant "$VARIANT" --port "$PORT" --work-root "$WORK_ROOT" --run-id "$RUN_ID"