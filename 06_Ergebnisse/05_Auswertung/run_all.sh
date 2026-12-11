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
#   Auswertung
#
# Projektpfad:
#   06_Ergebnisse/05_Auswertung/run_all.sh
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
ROOT="$(cd "$(dirname "$0")" && pwd)"
PY="python3"
if [ -x "$ROOT/.venv/bin/python" ]; then PY="$ROOT/.venv/bin/python"; fi
if [ "$#" -eq 0 ]; then
    cd "$ROOT"
    PYTHONPATH="$ROOT" "$PY" -m src.start --config "$ROOT/config/pfade.json"
elif [ "$#" -eq 5 ]; then
    PYTHONPATH="$ROOT" "$PY" -m src.start --datensatz "$1" --modelle "$2" --mcu "$3" --stabilitaet "$4" --ausgabe "$5"
else
    echo 'Aufruf: ./run_all.sh DATENSATZ MODELLENTWICKLUNG MIKROCONTROLLER STABILITAETSTEST AUSGABE  (oder ohne Parameter mit config/pfade.json)' >&2
    exit 2
fi