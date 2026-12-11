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
#   02_Datenerfassung/controllers.py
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
import base64
import re
import threading
import time
from dataclasses import dataclass
import serial

class ControllerError(RuntimeError):
    pass

@dataclass
class Frame:
    kind: str
    capture_id: str
    gray: bytes
    width: int
    height: int

class SerialController:
    def __init__(self, port: str, baudrate: int = 115200, timeout: float = 2.0):
        self.port = port
        self.baudrate = baudrate
        self.timeout = timeout
        self.ser: serial.Serial | None = None
        self.lock = threading.RLock()

    @property
    def connected(self) -> bool:
        return self.ser is not None and self.ser.is_open

    def connect(self):
        self.close()
        self.ser = serial.Serial(self.port, self.baudrate, timeout=self.timeout)
        time.sleep(1.6)
        self.ser.reset_input_buffer()
        self.ser.reset_output_buffer()

    def close(self):
        if self.ser is not None:
            try:
                self.ser.close()
            except Exception:
                pass
        self.ser = None

    def _write_line(self, text: str):
        if not self.connected:
            raise ControllerError(f"Nicht verbunden: {self.port}")
        assert self.ser is not None
        self.ser.write((text.strip() + "\n").encode("utf-8"))
        self.ser.flush()

    def _read_line(self) -> str:
        if not self.connected:
            raise ControllerError(f"Nicht verbunden: {self.port}")
        assert self.ser is not None
        raw = self.ser.readline()
        if not raw:
            raise ControllerError(f"Timeout auf {self.port}")
        return raw.decode("utf-8", errors="replace").strip()

class RigController(SerialController):
    def _command(self, command: str, ok_prefix: str, timeout: float = 20.0) -> str:
        with self.lock:
            assert self.ser is not None
            old_timeout = self.ser.timeout
            self.ser.timeout = 0.6
            try:
                self._write_line(command)
                deadline = time.monotonic() + timeout
                seen = []
                while time.monotonic() < deadline:
                    try:
                        line = self._read_line()
                    except ControllerError:
                        continue
                    if not line:
                        continue
                    seen.append(line)
                    if line.startswith(ok_prefix):
                        return line
                    if line.startswith("ERR UNKNOWN_COMMAND"):
                        raise ControllerError(f"{line}. UNO-R4-Steuerungsfirmware überprüfen "
                                              "und den richtigen seriellen Port auswählen.")
                    if line.startswith("ERR "):
                        raise ControllerError(line)
                raise ControllerError(f"Keine Antwort auf {command!r}. Letzte Zeilen: {seen[-4:]}")
            finally:
                self.ser.timeout = old_timeout

    def ping(self) -> str:
        return self._command("PING", "OK PING", 3.0)

    def status(self) -> str:
        return self._command("STATUS", "OK STATUS", 3.0)

    def angle(self, degrees: float) -> str:
        return self._command(f"ANGLE {degrees:.1f}", "OK ANGLE", 25.0)

    def all_off(self) -> str:
        return self._command("LEDS_OFF", "OK LEDS_OFF", 3.0)

    def leds(self, channels: list[int], percent: int) -> str:
        if not channels:
            return self.all_off()
        ch = ",".join(str(int(x)) for x in channels)
        return self._command(f"LEDS {ch} {int(percent)}", "OK LEDS", 3.0)

_FRAME_RE = re.compile(
    r"FRAME_BEGIN\s+kind=(\S+)\s+capture_id=(\S+)\s+"
    r"gray_bytes=(\d+)\s+base64_bytes=(\d+)\s+width=(\d+)\s+height=(\d+)\s+checksum=([0-9a-fA-F]{8})"
)

class CameraController(SerialController):
    def _simple(self, command: str, ok_prefix: str, timeout: float = 5.0) -> str:
        with self.lock:
            assert self.ser is not None
            old_timeout = self.ser.timeout
            self.ser.timeout = 0.5
            try:
                self._write_line(command)
                deadline = time.monotonic() + timeout
                while time.monotonic() < deadline:
                    try:
                        line = self._read_line()
                    except ControllerError:
                        continue
                    if line.startswith(ok_prefix):
                        return line
                    if line.startswith("ERR UNKNOWN_COMMAND"):
                        raise ControllerError(f"{line}. Kamera-Firmware ist nicht kompatibel. "
                                              "Bitte Firmware DATASET_Y8_UXGA auf den ESP32-S3-EYE flashen "
                                              "und den richtigen seriellen Port auswählen.")
                    if line.startswith("ERR "):
                        raise ControllerError(line)
                raise ControllerError(f"Keine Antwort auf {command!r}")
            finally:
                self.ser.timeout = old_timeout

    def ping(self) -> str:
        return self._simple("PING", "OK PING", 4.0)

    def status(self) -> str:
        return self._simple("STATUS", "OK STATUS", 4.0)

    def check_protocol(self)->str:
        """Handshake: prevents unknown commands after dataset lock begins."""
        response=self._simple("PROTOCOL", "OK PROTOCOL", 4.0)
        if ("version=10" not in response or "pixel_format=GRAYSCALE" not in response or
            "pixel_source=OV2640_YUV422_Y" not in response or
            "sensor=1600x1200" not in response or "preview=400x300" not in response or "capture=1600x1200" not in response):
            raise ControllerError(f"Nicht unterstütztes Kamera-Protokoll: {response}")
        return response

    def auto_on(self) -> str:
        return self._simple("AUTO_ON", "OK AUTO_ON", 4.0)

    def freeze_auto(self) -> str:
        return self._simple("FREEZE_AUTO", "OK FREEZE_AUTO", 60.0)

    def restore_camera(self, frozen_status: dict[str, str]) -> str:
        """Restore the exact manual sensor settings saved when the dataset was locked.

        Transport/static board values (PID, XCLK, framebuffer setup) are fixed by firmware startup.
        All runtime sensor controls exposed by the firmware are restored here.
        """
        keys = [
            "framesize", "quality",
            "brightness", "contrast", "saturation", "sharpness", "denoise", "special_effect",
            "wb_mode", "awb_gain", "aec2", "ae_level", "aec_value", "agc_gain", "gainceiling",
            "bpc", "wpc", "raw_gma", "lenc", "hmirror", "vflip", "dcw", "colorbar",
            "reg_gain", "reg_wb_r", "reg_wb_g", "reg_wb_b",
        ]
        missing = [k for k in keys if k not in frozen_status]
        if missing:
            raise ControllerError(f"Gespeicherte Kamerakonfiguration unvollständig: {', '.join(missing)}")
        try:
            values = [str(int(str(frozen_status[k]), 0)) for k in keys]
        except ValueError as exc:
            raise ControllerError(f"Ungültiger gespeicherter Kamerawert: {exc}") from exc
        command = "RESTORE_CAMERA " + " ".join(values)
        return self._simple(command, "OK RESTORE_CAMERA", 8.0)

    def freeze_now(self)->str:
        return self._simple("FREEZE_NOW", "OK FREEZE_NOW", 60.0)

    def set_manual(self,aec,gain,brightness,contrast)->str:
        command=f"SET_MANUAL {int(aec)} {int(gain)} {int(brightness)} {int(contrast)}"
        return self._simple(command,"OK SET_MANUAL",8.0)

    def prepare_capture(self) -> str:
        return self._simple("PREPARE_CAPTURE", "OK PREPARE_CAPTURE", 25.0)

    def preview(self) -> Frame:
        return self._frame_command("PREVIEW", "preview", "preview", 120.0)

    def capture(self, capture_id: str, on_frame_start=None, on_progress=None) -> Frame:
        return self._frame_command(f"CAPTURE {capture_id}", "capture", capture_id, 300.0,
                                   on_frame_start=on_frame_start,on_progress=on_progress)

    def _frame_command(self, command: str, expected_kind: str, expected_id: str, timeout: float,
                       on_frame_start=None, on_progress=None) -> Frame:
        
        with self.lock:
            assert self.ser is not None
            old_timeout = self.ser.timeout
            self.ser.timeout = 0.8
            try:
                self._write_line(command)
                deadline = time.monotonic() + timeout
                header = None
                seen = []
                while time.monotonic() < deadline:
                    try:
                        line = self._read_line()
                    except ControllerError:
                        continue
                    if not line:
                        continue
                    seen.append(line[:120])
                    if line.startswith("ERR UNKNOWN_COMMAND"):
                        raise ControllerError(
                            f"{line}. Falsche Kamerafirmware oder serieller Port; "
                            "die Firmware mit Y8-Protokoll 10 flashen.")
                    if line.startswith("ERR "):
                        raise ControllerError(line)
                    m = _FRAME_RE.fullmatch(line)
                    if m:
                        header = m
                        break
                if header is None:
                    raise ControllerError(f"FRAME_BEGIN fehlt. Letzte Meldungen: {seen[-4:]}")

                kind, capture_id, gray_bytes, b64_bytes, width, height, checksum = header.groups()
                if (kind, capture_id) != (expected_kind, expected_id):
                    raise ControllerError(
                        f"Falscher Frame: {kind}/{capture_id}; erwartet {expected_kind}/{expected_id}")
                size = (int(width), int(height))
                required_size = (400, 300) if expected_kind == "preview" else (1600, 1200)
                if size != required_size:
                    raise ControllerError(f"Bildformat {size} statt {required_size}; Firmware-Protokoll prüfen")
                expected_gray_bytes = int(gray_bytes)
                encoded_total = int(b64_bytes)
                if expected_gray_bytes != size[0] * size[1] or encoded_total != 4 * ((expected_gray_bytes + 2) // 3):
                    raise ControllerError("Ungültige Grauframe-Payload-Länge im Header")

                if on_frame_start is not None:
                    on_frame_start()  
                
                payload_timeout = max(timeout, min(1200.0, encoded_total / 6000.0 + 45.0))
                deadline = time.monotonic() + payload_timeout
                received_encoded = 0
                decoded = bytearray()
                frame_hash = 2166136261
                next_sequence = 0
                next_progress = 10
                diagnostic_lines = 0
                partial_line = bytearray()
                while time.monotonic() < deadline:
                    
                    fragment = self.ser.readline()
                    if not fragment:
                        continue
                    partial_line.extend(fragment)
                    if len(partial_line) > 2048:
                        raise ControllerError("Serieller Frame enthält eine überlange oder unvollständige Zeile")
                    if not partial_line.endswith(b"\n"):
                        continue
                    try:
                        line = partial_line.decode("ascii").rstrip("\r\n")
                    except UnicodeError as exc:
                        raise ControllerError("Ungültige Bytes im seriellen Frame-Protokoll") from exc
                    partial_line.clear()
                    if line == "FRAME_END":
                        break
                    if line.startswith("ERR "):
                        raise ControllerError(f"Kamera meldet einen Frame-Fehler: {line}")
                    if line.startswith("Y8_CHUNK "):
                        m = re.fullmatch(r"Y8_CHUNK (\d+) ([A-Za-z0-9+/]+={0,2})", line)
                        if m is None:
                            raise ControllerError(
                                f"Beschädigte Y8_CHUNK-Zeile bei Block {next_sequence} "
                                f"(empfangen {len(line)} Zeichen; Anfang={line[:35]!r}, "
                                f"Ende={line[-18:]!r}). USB-Übertragung unterbrochen; "
                                "Aufnahme nicht gespeichert.")
                        seq = int(m.group(1))
                        if seq != next_sequence:
                            raise ControllerError(
                                f"Y8_CHUNK-Reihenfolge unterbrochen: {seq} statt {next_sequence}")
                        payload = m.group(2)
                        remaining = expected_gray_bytes - len(decoded)
                        expected_chunk_size = min(768, remaining)
                        expected_chunk_b64 = 4 * ((expected_chunk_size + 2) // 3)
                        if expected_chunk_size <= 0 or len(payload) != expected_chunk_b64:
                            raise ControllerError(
                                f"Y8_CHUNK {seq} hat {len(payload)} statt {expected_chunk_b64} Zeichen")
                        try:
                            chunk = base64.b64decode(payload, validate=True)
                        except (ValueError, base64.binascii.Error) as exc:
                            raise ControllerError(f"Y8_CHUNK {seq} ist beschädigt") from exc
                        if len(chunk) != expected_chunk_size:
                            raise ControllerError(f"Y8_CHUNK {seq}: falsche Anzahl Graupixel")
                        decoded.extend(chunk)
                        for value in chunk:
                            frame_hash = ((frame_hash ^ value) * 16777619) & 0xffffffff
                        next_sequence += 1
                        received_encoded += len(payload)
                        if on_progress and received_encoded * 100 >= encoded_total * next_progress:
                            on_progress(received_encoded, encoded_total)
                            next_progress = min(100, next_progress + 10)
                        continue
                    
                    diagnostic_lines += 1
                    if diagnostic_lines > 100:
                        raise ControllerError("Zu viele unerwartete Diagnosen im Kameradatenstrom")
                else:
                    raise ControllerError(
                        f"FRAME_END fehlt nach {len(decoded)}/{expected_gray_bytes} Graupixeln")

                if partial_line or len(decoded) != expected_gray_bytes or received_encoded != encoded_total:
                    raise ControllerError(
                        f"Unvollständiger Frame: {len(decoded)}/{expected_gray_bytes} Graupixel, "
                        f"{received_encoded}/{encoded_total} Base64-Zeichen")
                if frame_hash != int(checksum, 16):
                    raise ControllerError(
                        "Grauframe-Übertragung beschädigt (Prüfsumme abweichend); Bild nicht gespeichert")
                return Frame(kind, capture_id, bytes(decoded), *size)
            finally:
                self.ser.timeout = old_timeout