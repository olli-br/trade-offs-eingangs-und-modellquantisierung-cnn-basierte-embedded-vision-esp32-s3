#!/bin/bash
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
#   Datenerfassung
#
# Projektpfad:
#   02_Datenerfassung/scripts/setup_mac.sh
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
cd "$(dirname "$0")/.."

if [ -n "${PYTHON_BIN:-}" ]; then
  PY="$PYTHON_BIN"
elif command -v python3.12 >/dev/null 2>&1; then
  PY="$(command -v python3.12)"
elif [ -x /opt/homebrew/bin/python3.12 ]; then
  PY=/opt/homebrew/bin/python3.12
else
  echo "Python 3.12 fehlt. Installation: brew install python@3.12 python-tk@3.12"
  exit 1
fi
"$PY" -c 'import tkinter' || {
  echo "Tkinter fehlt. Installation: brew install python-tk@3.12"
  exit 1
}
if [ ! -d .venv ]; then "$PY" -m venv .venv; fi
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m py_compile app.py controllers.py protocol.py imaging.py
echo "Installation abgeschlossen. GUI: ./scripts/start_gui.sh"