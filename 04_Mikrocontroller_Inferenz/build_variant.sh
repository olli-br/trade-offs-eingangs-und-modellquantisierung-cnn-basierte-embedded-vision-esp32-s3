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
#   04_Mikrocontroller_Inferenz/build_variant.sh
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
[ "$#" -ge 2 ] && [ "$#" -le 3 ] || { echo "Nutzung: $0 <VARIANTE> <WORK_ROOT> [RUN_ID]"; exit 2; }
VARIANT="$1";check_variant "$VARIANT"
WORK_ROOT="$(require_work_root "$2")"; RUN_ID="${3:-BUILD_$(date -u +%Y%m%dT%H%M%SZ)}";validate_run_id "$RUN_ID";ensure_idf
PY="$WORK_ROOT/host_venv/bin/python"
ARENA=psram
case "$VARIANT" in *_sram) ARENA=internal;; esac
"$PY" tools/generate_firmware_assets.py --variant "$VARIANT" --mode benchmark --work-root "$WORK_ROOT" --arena "$ARENA"
export DEPLOYMENT_GENERATED_DIR="$WORK_ROOT/generated/$VARIANT/benchmark"
BUILD_DIR="$WORK_ROOT/build/$RUN_ID/$VARIANT"
SDK="$WORK_ROOT/build/$RUN_ID/sdk_${VARIANT}"
mkdir -p "$BUILD_DIR"
(cd firmware && idf.py -B "$BUILD_DIR" -D SDKCONFIG="$SDK" -D DEPLOYMENT_GENERATED_DIR="$DEPLOYMENT_GENERATED_DIR" set-target esp32s3 >/dev/null)
if ! grep -q '^CONFIG_ESP_CONSOLE_USB_SERIAL_JTAG=y$' "$SDK"; then
  echo "FEHLER: USB-Serial/JTAG-Konsole ist nicht in $SDK aktiviert. UART0 wuerde die Messausgaben am /dev/cu.usbmodem*-Port verbergen." >&2
  exit 1
fi
if ! grep -q '^CONFIG_ESP_TASK_WDT_TIMEOUT_S=60$' "$SDK"; then
  echo "FEHLER: Task-Watchdog-Timeout ist nicht 60 s in $SDK. Eine Watchdog-Ausgabe koennte in ein Messfenster fallen." >&2
  exit 1
fi
(cd firmware && idf.py -B "$BUILD_DIR" -D SDKCONFIG="$SDK" -D DEPLOYMENT_GENERATED_DIR="$DEPLOYMENT_GENERATED_DIR" build)
echo "BUILD_OK $VARIANT"