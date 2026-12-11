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
#   04_Mikrocontroller_Inferenz/run_all.sh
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
  echo 'Nutzung: ./run_all.sh <02_MODELLENTWICKLUNG_ERGEBNISSE_ODER_96x96_HAUPTLAUF> <SERIAL_PORT> <WORK_ROOT> [RUN_ID]' >&2
  exit 2
}
RESULTS_OR_MAIN="$1"
PORT="$2"
WORK_ROOT="$(require_work_root "$3")"
RUN_ID="${4:-BA_MCU_$(date -u +%Y%m%dT%H%M%SZ)}"
validate_run_id "$RUN_ID"
ensure_idf
[ -x "$WORK_ROOT/host_venv/bin/python" ] || ./setup_host.sh "$WORK_ROOT"
RESOLVED="$("$WORK_ROOT/host_venv/bin/python" tools/resolve_model_runs.py "$RESULTS_OR_MAIN")"
MAIN_RUN="$(printf '%s\n' "$RESOLVED" | sed -n '1p')"
RUN_128="$(printf '%s\n' "$RESOLVED" | sed -n '2p')"
RUN_DITHER="$(printf '%s\n' "$RESOLVED" | sed -n '3p')"
[ -n "$MAIN_RUN" ] && [ -n "$RUN_128" ] && [ -n "$RUN_DITHER" ] || {
  echo 'Modelllaeufe konnten nicht vollstaendig aufgeloest werden' >&2
  exit 1
}
for REPORT in "$WORK_ROOT/results/benchmark_runs/$RUN_ID" \
              "$WORK_ROOT/128x128/results/benchmark_runs/$RUN_ID" \
              "$WORK_ROOT/dithering/results/benchmark_runs/$RUN_ID"; do
  if [ -e "$REPORT" ]; then
    echo "RUN_ID bereits verwendet, kein Ueberschreiben: $REPORT" >&2
    exit 2
  fi
done
printf 'MCU_GESAMT_START run_id=%s\n96x96=%s\n128x128=%s\ndithering=%s\n' \
       "$RUN_ID" "$MAIN_RUN" "$RUN_128" "$RUN_DITHER"
MCU_EXPECT_RESOLUTION=96 ./run_primary.sh "$MAIN_RUN" "$PORT" "$WORK_ROOT" "$RUN_ID"
for EXP_ROOT in "$WORK_ROOT/128x128" "$WORK_ROOT/dithering"; do
  mkdir -p "$EXP_ROOT"
  if [ ! -e "$EXP_ROOT/host_venv" ] && [ ! -L "$EXP_ROOT/host_venv" ]; then
    ln -s ../host_venv "$EXP_ROOT/host_venv"
  fi
done
./run_128x128.sh "$RUN_128" "$PORT" "$WORK_ROOT/128x128" "$RUN_ID"
./run_dithering.sh "$MAIN_RUN" "$RUN_DITHER" "$PORT" "$WORK_ROOT/dithering" "$RUN_ID"
"$WORK_ROOT/host_venv/bin/python" tools/evaluate_combined.py --work-root "$WORK_ROOT" --run-id "$RUN_ID"
printf 'MCU_GESAMT_ABGESCHLOSSEN run_id=%s\n' "$RUN_ID"
