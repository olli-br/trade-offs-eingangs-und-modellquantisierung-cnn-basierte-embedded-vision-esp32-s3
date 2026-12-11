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
#   04_Mikrocontroller_Inferenz/prepare_assets.sh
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
[ "$#" -ge 2 ] && [ "$#" -le 3 ] || { echo "Nutzung: $0 <MODELLENTWICKLUNG_DURCHLAUF> <WORK_ROOT> [DITHERING_DURCHLAUF]"; exit 2; }
WORK_ROOT="$(require_work_root "$2")"
PY="$WORK_ROOT/host_venv/bin/python"
[ -x "$PY" ] || { echo 'Zuerst setup_host.sh ausfuehren' >&2; exit 1; }
if [ "$#" -eq 3 ]; then
  "$PY" tools/prepare_assets.py --training-run "$1" --work-root "$WORK_ROOT" --dithering-run "$3"
else
  "$PY" tools/prepare_assets.py --training-run "$1" --work-root "$WORK_ROOT"
fi