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
#   05_Mikrocontroller_Stabilitaetstest/scripts/common.sh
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
project_root() { cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd; }
require_work_root() {
  [ -n "$1" ] || { echo "FEHLER: WORK_ROOT fehlt" >&2; return 2; }
  mkdir -p "$1"
  local root
  root="$(cd "$1" && pwd)"
  case "$root/" in "$(project_root)/"*) echo "WORK_ROOT muss ausserhalb des Projekts liegen" >&2; return 2;; esac
  printf '%s\n' "$root"
}
require_dir() {
  [ -d "$1" ] || { echo "FEHLER: Ordner nicht gefunden: $1" >&2; return 2; }
  (cd "$1" && pwd)
}
validate_run_id() {
  case "$1" in ""|*[!A-Za-z0-9_-]*) echo "Ungueltige RUN_ID" >&2; return 2;; esac
}
ensure_idf() {
  command -v idf.py >/dev/null || { echo "ESP-IDF muss aktiviert sein" >&2; return 1; }
  case "$(idf.py --version)" in *"ESP-IDF v5.4.4"*) :;; *) echo "ESP-IDF 5.4.4 erforderlich" >&2; return 1;; esac
}
check_variant() {
  case "$1" in
    8fp32|8ptq|8qat|4rfp32|4rptq|4rqat|4cfp32|4cptq|4cqat|    8ptq_sram|8qat_sram|4rptq_sram|4rqat_sram|4cptq_sram|4cqat_sram|    128_8fp32|128_8ptq|128_8qat|128_4rfp32|128_4rptq|128_4rqat|    128_4cfp32|128_4cptq|128_4cqat) :;;
    *) echo "Ungueltige oder nicht unterstuetzte Variante: $1" >&2; return 2;;
  esac
}
check_ports() {
  [ -e "$1" ] || { echo "FEHLER: ESP32-S3-Port nicht gefunden: $1" >&2; return 2; }
  [ -e "$2" ] || { echo "FEHLER: Arduino-Port nicht gefunden: $2" >&2; return 2; }
  [ "$1" != "$2" ] || { echo "FEHLER: ESP32-S3 und Arduino brauchen zwei verschiedene Ports" >&2; return 2; }
}