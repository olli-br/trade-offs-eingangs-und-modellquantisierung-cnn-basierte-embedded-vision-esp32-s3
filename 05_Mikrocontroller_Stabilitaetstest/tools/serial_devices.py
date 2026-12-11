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
#   05_Mikrocontroller_Stabilitaetstest/tools/serial_devices.py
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



import base64
import re
import time
import serial

class DeviceError(RuntimeError):
    pass

class RigController:
    """Arduino UNO R4 der Aufnahmeapparatur (LEDs und Drehteller)."""

    def __init__(self, port, baud=115200):
        self.ser = serial.Serial(port, baud, timeout=0.6)
        time.sleep(1.6)
        self.ser.reset_input_buffer()

    def close(self):
        try:
            self.ser.close()
        except Exception:
            pass

    def command(self, text, ok_prefix, timeout=20.0):
        self.ser.write((text.strip() + '\n').encode('utf-8'))
        self.ser.flush()
        deadline = time.monotonic() + timeout
        seen = []
        while time.monotonic() < deadline:
            line = self.ser.readline().decode('utf-8', 'replace').strip()
            if not line:
                continue
            seen.append(line)
            if line.startswith(ok_prefix):
                return line
            if line.startswith('ERR'):
                raise DeviceError(f'Arduino meldet {line} auf {text!r}')
        raise DeviceError(f'Keine Antwort {ok_prefix!r} auf {text!r}. Letzte Zeilen: {seen[-4:]}')

    def ping(self):
        return self.command('PING', 'OK PING', 5.0)

    def status(self):
        return self.command('STATUS', 'OK STATUS', 5.0)

    def angle(self, degrees):
        return self.command(f'ANGLE {degrees:.1f}', 'OK ANGLE', 25.0)

    def leds(self, light_command):
        return self.command(light_command, 'OK LEDS', 5.0)

    def leds_off(self):
        return self.command('LEDS_OFF', 'OK LEDS_OFF', 5.0)

_FRAME_RE = re.compile(
    r'FRAME_BEGIN\s+kind=(\S+)\s+capture_id=(\S+)\s+gray_bytes=(\d+)\s+base64_bytes=(\d+)\s+'
    r'width=(\d+)\s+height=(\d+)\s+checksum=([0-9a-fA-F]{8})')

class EspLink:
    """USB-Serial/JTAG des ESP32-S3-EYE. Alle empfangenen Zeilen gehen ins Rohlog."""

    def __init__(self, port, baud, raw_log):
        self.ser = serial.Serial()
        self.ser.port = port
        self.ser.baudrate = baud
        self.ser.timeout = 0.5
        self.ser.dtr = False
        self.ser.rts = False
        self.ser.open()
        self.partial = bytearray()
        self.raw_log = raw_log

    def close(self):
        try:
            self.ser.close()
        except Exception:
            pass

    def send(self, text):
        self.ser.write((text.strip() + '\n').encode('ascii'))
        self.ser.flush()
        if self.raw_log:
            self.raw_log.write(f'>> {text.strip()}\n')

    def readline(self, timeout):
        """Eine vollstaendige Zeile ohne Zeilenende oder None nach timeout Sekunden."""
        deadline = time.monotonic() + timeout
        while True:
            chunk = self.ser.readline()
            if chunk:
                self.partial.extend(chunk)
                if self.partial.endswith(b'\n'):
                    line = self.partial.decode('utf-8', 'replace').rstrip('\r\n')
                    self.partial.clear()
                    if self.raw_log and not line.startswith('Y8_CHUNK '):
                        self.raw_log.write(line + '\n')
                    return line
                if len(self.partial) > 65536:
                    line = self.partial.decode('utf-8', 'replace')
                    self.partial.clear()
                    raise DeviceError(f'Ueberlange Zeile ohne Zeilenende: {line[:80]!r}')
            if time.monotonic() >= deadline:
                return None

    def wait_for(self, prefix, timeout, collect=None):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            line = self.readline(max(0.1, deadline - time.monotonic()))
            if line is None:
                continue
            if line.startswith(prefix):
                return line
            if collect is not None:
                collect.append(line)
        return None

    @staticmethod
    def frame_header(line):
        return _FRAME_RE.fullmatch(line)

    def read_frame(self, header, timeout):
        """Liest die Bloecke nach einer FRAME_BEGIN-Zeile, prueft Laenge und FNV-1a."""
        kind, capture_id, gray_bytes, b64_bytes, width, height, checksum = header.groups()
        gray_bytes, b64_bytes, width, height = int(gray_bytes), int(b64_bytes), int(width), int(height)
        if gray_bytes != width * height or b64_bytes != 4 * ((gray_bytes + 2) // 3):
            raise DeviceError('Ungueltige Laengenangaben im Bildkopf')
        decoded = bytearray()
        expected_seq = 0
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            line = self.readline(max(0.1, deadline - time.monotonic()))
            if line is None:
                continue
            if line == 'FRAME_END':
                break
            m = re.fullmatch(r'Y8_CHUNK (\d+) ([A-Za-z0-9+/]+={0,2})', line)
            if m is None:
                raise DeviceError(f'Unerwartete Zeile im Bild {kind}/{capture_id}: {line[:80]!r}')
            if int(m.group(1)) != expected_seq:
                raise DeviceError(f'Bildblock {m.group(1)} statt {expected_seq}')
            decoded.extend(base64.b64decode(m.group(2), validate=True))
            expected_seq += 1
        else:
            raise DeviceError(f'FRAME_END fehlt fuer {kind}/{capture_id}')
        if len(decoded) != gray_bytes:
            raise DeviceError(f'Bild {kind}/{capture_id}: {len(decoded)} statt {gray_bytes} Byte')
        h = 2166136261
        for value in decoded:
            h = ((h ^ value) * 16777619) & 0xffffffff
        if h != int(checksum, 16):
            raise DeviceError(f'Pruefsumme von Bild {kind}/{capture_id} falsch')
        return kind, capture_id, width, height, bytes(decoded)