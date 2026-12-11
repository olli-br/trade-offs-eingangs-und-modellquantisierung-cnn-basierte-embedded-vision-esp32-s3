#!/usr/bin/env python3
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
#   05_Mikrocontroller_Stabilitaetstest/tests/test_usb_idle_diagnosis.py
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



from pathlib import Path
import sys
import io
import csv
import types
try:
    import serial
except ModuleNotFoundError:
    serial = types.ModuleType('serial')
    serial.SerialException = OSError
    serial.__version__ = 'test-mock'
    sys.modules['serial'] = serial
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from capture_camera_stability import Run

class Link:
    def __init__(self, reply):
        self.reply = reply
        self.sent = []
    def send(self, value):
        self.sent.append(value)
    def readline(self, _timeout):
        return self.reply

run = Run.__new__(Run)
run.result={'fail_reasons': []}
events_io=io.StringIO()
events=csv.writer(events_io)
link=Link('RUN_STATUS,state=USB_ABORT,usb_error=DISCONNECTED,failed_at=CYC,cycle=268')
run.diagnose_idle_timeout(link, events, 364.0)
assert link.sent == ['STATUS']
assert run.result['post_timeout_status']['cycle'] == '268'
assert 'usb_tx_disconnected_at_cyc' in run.result['fail_reasons']
assert 'POST_TIMEOUT_STATUS' in events_io.getvalue()
print('USB_IDLE_DIAGNOSIS_OK')