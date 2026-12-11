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
#   Mikrocontroller-Stabilitaetstest (Kamera-Dauertest)
#
# Projektpfad:
#   05_Mikrocontroller_Stabilitaetstest/build_variant.sh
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
[ "$#" -eq 2 ] || { echo "Nutzung: $0 <VARIANTE> <WORK_ROOT>"; exit 2; }
VARIANT="$1"; check_variant "$VARIANT"
WORK_ROOT="$(require_work_root "$2")"; ensure_idf
PY="$WORK_ROOT/host_venv/bin/python"
[ -f "$WORK_ROOT/assets/manifest.json" ] || { echo 'Assets fehlen: zuerst prepare_assets.sh oder run_all.sh ausfuehren' >&2; exit 2; }
"$PY" tools/generate_firmware_assets.py --variant "$VARIANT" --work-root "$WORK_ROOT"
export DEPLOYMENT_GENERATED_DIR="$WORK_ROOT/generated/$VARIANT"
BUILD_DIR="$WORK_ROOT/build/$VARIANT"; SDK="$BUILD_DIR/sdkconfig"
mkdir -p "$BUILD_DIR"

if [ ! -f "$SDK" ] || ! grep -qx 'CONFIG_CAMERA_DMA_BUFFER_SIZE_MAX=8192' "$SDK"; then
  echo "SDKCONFIG_REGENERATE variant=$VARIANT camera_dma_max=8192"
  (cd firmware && idf.py -B "$BUILD_DIR" -D SDKCONFIG="$SDK" -D DEPLOYMENT_GENERATED_DIR="$DEPLOYMENT_GENERATED_DIR" set-target esp32s3 >/dev/null)
fi
for setting in CONFIG_ESP_CONSOLE_USB_SERIAL_JTAG=y CONFIG_ESP_TASK_WDT_TIMEOUT_S=60 CONFIG_SPIRAM=y CONFIG_ESP32S3_DATA_CACHE_64KB=y CONFIG_FREERTOS_HZ=1000 CONFIG_CAMERA_DMA_BUFFER_SIZE_MAX=8192; do
  grep -q "^$setting\$" "$SDK" || { echo "FEHLER: $setting fehlt in $SDK" >&2; exit 1; }
done
(cd firmware && idf.py -B "$BUILD_DIR" -D SDKCONFIG="$SDK" -D DEPLOYMENT_GENERATED_DIR="$DEPLOYMENT_GENERATED_DIR" build)
echo "BUILD_OK variant=$VARIANT dir=$BUILD_DIR"