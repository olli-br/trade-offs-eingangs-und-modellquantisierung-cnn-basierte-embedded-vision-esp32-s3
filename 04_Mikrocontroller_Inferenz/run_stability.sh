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
#   04_Mikrocontroller_Inferenz/run_stability.sh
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
VARIANT="$1";check_variant "$VARIANT";PORT="$2"
case "$VARIANT" in *_on4r|*_on4c|*_on8) echo 'Stabilitaetstest nicht fuer Kreuzvarianten freigegeben' >&2; exit 2;; esac
WORK_ROOT="$(require_work_root "$3")";RUN_ID="${4:-$(date -u +%Y%m%dT%H%M%SZ)}";validate_run_id "$RUN_ID";ensure_idf
[ ! -f "$WORK_ROOT/results/stability_runs/$RUN_ID/$VARIANT.json" ] || { echo 'Stabilitaetslauf bereits vorhanden' >&2; exit 2; }
PY="$WORK_ROOT/host_venv/bin/python"
[ -x "$PY" ] || { echo 'Hostumgebung fehlt: zuerst run_all.sh oder setup_host.sh ausfuehren' >&2; exit 2; }
"$PY" - "$WORK_ROOT/assets/manifest.json" <<'PYRES'
import json,sys
from pathlib import Path
path=Path(sys.argv[1])
if not path.is_file():
    sys.exit('Stabilitaetstest: zuerst das gewuenschte Modellpaket ueber einen Benchmark oder prepare_assets.sh vorbereiten')
manifest=json.loads(path.read_text(encoding='utf-8'))
if manifest.get('resolution') not in ([96,96], [128,128]) or manifest.get('experiment_type') not in ('main', 'dithering'):
    sys.exit('Unzulaessiger Modelllauf fuer Stabilitaet')
print(f"STABILITY_INPUT_OK resolution={manifest['resolution']} seed={manifest['seed']}")
PYRES
case "$VARIANT" in
  *_sram)
    "$PY" tools/generate_stability_sram_assets.py --variant "$VARIANT" --mode stability --work-root "$WORK_ROOT"
    ;;
  *)
    "$PY" tools/generate_firmware_assets.py --variant "$VARIANT" --mode stability --work-root "$WORK_ROOT"
    ;;
esac
export DEPLOYMENT_GENERATED_DIR="$WORK_ROOT/generated/$VARIANT/stability"
BUILD_DIR="$WORK_ROOT/build/$RUN_ID/stability_$VARIANT";SDK="$WORK_ROOT/build/$RUN_ID/sdk_stability_${VARIANT}"
mkdir -p "$BUILD_DIR"
(cd firmware && idf.py -B "$BUILD_DIR" -D SDKCONFIG="$SDK" -D DEPLOYMENT_GENERATED_DIR="$DEPLOYMENT_GENERATED_DIR" set-target esp32s3 >/dev/null)
if ! grep -q '^CONFIG_ESP_CONSOLE_USB_SERIAL_JTAG=y$' "$SDK"; then
  echo "FEHLER: USB-Serial/JTAG-Konsole nicht aktiviert: $SDK" >&2
  exit 1
fi
if ! grep -q '^CONFIG_ESP_TASK_WDT_TIMEOUT_S=60$' "$SDK"; then
  echo "FEHLER: Task-Watchdog-Timeout ist nicht 60 s in $SDK. Eine Watchdog-Ausgabe koennte in ein Messfenster fallen." >&2
  exit 1
fi
(cd firmware && idf.py -B "$BUILD_DIR" -D SDKCONFIG="$SDK" -D DEPLOYMENT_GENERATED_DIR="$DEPLOYMENT_GENERATED_DIR" build)
FLASH_LOG="$BUILD_DIR/flash.log"
echo "STABILITY_FLASH_START variant=$VARIANT port=$PORT"
if ! (cd firmware && idf.py -B "$BUILD_DIR" -p "$PORT" flash >"$FLASH_LOG" 2>&1); then
  tail -n 100 "$FLASH_LOG" >&2
  echo "STABILITY_FLASH_FAILED variant=$VARIANT log=$FLASH_LOG" >&2
  exit 1
fi
echo "STABILITY_FLASH_OK variant=$VARIANT"
"$PY" tools/capture_stability.py --variant "$VARIANT" --port "$PORT" --work-root "$WORK_ROOT" --run-id "$RUN_ID"
if [ "${MCU_KEEP_BUILD:-0}" != "1" ]; then
  rm -rf -- "$BUILD_DIR" "$WORK_ROOT/generated/$VARIANT/stability"
  rm -f -- "$SDK"
  rmdir "$WORK_ROOT/build/$RUN_ID" "$WORK_ROOT/build" "$WORK_ROOT/generated/$VARIANT" "$WORK_ROOT/generated" 2>/dev/null || true
  echo "TEMP_STABILITY_BUILD_CLEANED run_id=$RUN_ID"
fi