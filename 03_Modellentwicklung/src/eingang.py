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
#   Modellentwicklung
#
# Projektpfad:
#   03_Modellentwicklung/src/eingang.py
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



from __future__ import annotations

_GROESSE = (96, 96)

def setzen(cfg):
    global _GROESSE
    hoehe, breite = int(cfg["input"]["height"]), int(cfg["input"]["width"])
    if hoehe <= 0 or breite <= 0 or (hoehe * breite) % 2:
        raise ValueError(f"Ungültige Eingangsgröße {hoehe}x{breite}")
    _GROESSE = (hoehe, breite)

def form_hw():
    return _GROESSE

def form_hwc():
    return (_GROESSE[0], _GROESSE[1], 1)

def form_tensor():
    return (1, _GROESSE[0], _GROESSE[1], 1)

def text():
    return f"{_GROESSE[0]}x{_GROESSE[1]}"