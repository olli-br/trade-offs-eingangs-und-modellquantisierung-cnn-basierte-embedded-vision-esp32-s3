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
#   02_Datenerfassung/protocol.py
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
import csv
import hashlib
import json
import math
import shutil
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable
from imaging import build_variants, build_variants_from_source_png

DATASET_CONFIG_VERSION = 7
FINAL_LIGHT_PROFILES = {
    "L0": ((1,2,3,4),25),
    "L1": ((1,2,3,4),50),
    "L2": ((1,),100),
    "L3": ((1,3),75),
    "L4": ((1,2,3,4),100),
}

def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")

def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def parse_status_line(line: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for token in str(line).strip().split():
        if "=" in token:
            key, value = token.split("=", 1)
            out[key] = value
    return out

@dataclass(frozen=True)
class CaptureRow:
    image_number: int
    source_filename: str
    output_filename: str
    state_id: str
    state_name: str
    camera_id: str
    camera_angle: float
    part_id: str
    part_description: str
    placement_id: str
    placement_description: str
    turntable_id: str
    turntable_angle_deg: float
    light_id: str
    light_active_leds: str
    light_pwm_percent: int
    light_command: str
    light_description: str
    group_id: str
    split: str
    verification: bool

    @property
    def capture_id(self) -> str:
        return Path(self.output_filename).stem

    @property
    def led_channels(self) -> list[int]:
        parts = self.light_command.strip().split()
        if len(parts) < 3 or parts[0] != "LEDS":
            return []
        return [int(x) for x in parts[1].split(",") if x.strip()]

@dataclass
class CaptureGroup:
    group_id: str
    rows: list[CaptureRow]

    @property
    def first(self) -> CaptureRow:
        return self.rows[0]

class CaptureProtocol:
    def __init__(self, rows: list[CaptureRow], validate_verification: bool = True):
        self.rows = sorted(rows, key=lambda r: r.image_number)
        self.by_image_number = {r.image_number: r for r in self.rows}
        groups: dict[str, list[CaptureRow]] = {}
        for row in self.rows:
            groups.setdefault(row.group_id, []).append(row)
        self.groups = {
            gid: CaptureGroup(gid, sorted(grows, key=lambda r: r.image_number))
            for gid, grows in groups.items()
        }
        self.group_order = sorted(
            self.groups,
            key=lambda gid: self.groups[gid].rows[0].image_number,
        )
        self._validate(validate_verification=validate_verification)

    def _validate(self, validate_verification: bool = True):
        if len(self.rows) != 2400:
            raise ValueError(f"2400 Planbilder erwartet, gefunden: {len(self.rows)}")
        if len(self.groups) != 480:
            raise ValueError(f"480 Gruppen erwartet, gefunden: {len(self.groups)}")
        if len({r.image_number for r in self.rows}) != len(self.rows):
            raise ValueError("Bildnummern im Aufnahmeplan nicht eindeutig")
        if len({r.output_filename for r in self.rows}) != len(self.rows):
            raise ValueError("Dateinamen im Aufnahmeplan nicht eindeutig")
        for group in self.groups.values():
            if len(group.rows) != 5:
                raise ValueError(f"{group.group_id}: {len(group.rows)} Bilder statt 5")
            if {r.light_id for r in group.rows} != set(FINAL_LIGHT_PROFILES):
                raise ValueError(f"{group.group_id}: nicht alle fünf Lichtprofile genau einmal vorhanden")
            if len({r.turntable_id for r in group.rows}) != 5:
                raise ValueError(f"{group.group_id}: nicht alle fünf Drehtellerpositionen vorhanden")
            if len({r.split for r in group.rows}) != 1:
                raise ValueError(f"{group.group_id}: verschiedene Splits innerhalb einer Gruppe")
            f = group.first
            for row in group.rows:
                if (row.state_id, row.camera_id, row.part_id, row.placement_id) != (
                    f.state_id, f.camera_id, f.part_id, f.placement_id
                ):
                    raise ValueError(f"{group.group_id}: manuelle Gruppenparameter sind nicht konstant")
        
        for row in self.rows:
            expected_light = FINAL_LIGHT_PROFILES.get(row.light_id)
            if expected_light is None:
                raise ValueError(f"Unbekanntes Lichtprofil: {row.light_id}")
            channels, pwm = expected_light
            if tuple(row.led_channels) != channels or row.light_pwm_percent != pwm:
                raise ValueError(f"{row.light_id}: LEDs/PWM stimmen nicht mit finalem Lichtprofil überein")
            expected = f"LEDS {','.join(map(str,channels))} {pwm}"
            if row.light_command != expected:
                raise ValueError(f"Lichtbefehl/PWM nicht konsistent: {row.light_command!r}, erwartet {expected!r}")
        valid_splits = {"train", "validation", "test"}
        bad = {r.split for r in self.rows} - valid_splits
        if bad:
            raise ValueError(f"Ungültige Splits: {sorted(bad)}")
        if validate_verification:
            verification = [r for r in self.rows if r.verification]
            if len(verification) != 24:
                raise ValueError(f"24 Verifikationsbilder erwartet, gefunden: {len(verification)}")
            if any(r.split != "validation" for r in verification):
                raise ValueError("Alle 24 Verifikationsbilder müssen aus Validation stammen")
            state_counts: dict[str, int] = {}
            for r in verification:
                state_counts[r.state_id] = state_counts.get(r.state_id, 0) + 1
            if sorted(state_counts.values()) != [3] * 8:
                raise ValueError(f"Verifikation muss 3 Bilder je Zustand enthalten: {state_counts}")

    @classmethod
    def load_csv(cls, path: Path, validate_verification: bool = True) -> "CaptureProtocol":
        path = Path(path)
        with path.open("r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            rows = []
            for d in reader:
                split = str(d["split"]).strip().lower()
                if split == "val":
                    split = "validation"
                rows.append(CaptureRow(
                    image_number=int(d["image_number"]),
                    source_filename=d["source_filename"],
                    output_filename=d["output_filename"],
                    state_id=d["state_id"],
                    state_name=d["state_name"],
                    camera_id=d["camera_id"],
                    camera_angle=float(d["camera_angle"]),
                    part_id=d["part_id"],
                    part_description=d["part_description"],
                    placement_id=d["placement_id"],
                    placement_description=d["placement_description"],
                    turntable_id=d["turntable_id"],
                    turntable_angle_deg=float(d["turntable_angle_deg"]),
                    light_id=d["light_id"],
                    light_active_leds=d["light_active_leds"],
                    light_pwm_percent=int(float(d["light_pwm_percent"])),
                    light_command=d["light_command"],
                    light_description=d["light_description"],
                    group_id=d["group_id"],
                    split=split,
                    verification=str(d.get("verification", "0")).strip() in {"1", "true", "True"},
                ))
        return cls(rows, validate_verification=validate_verification)

    def core_signature(self) -> str:
        h = hashlib.sha256()
        for r in self.rows:
            
            fields = (
                r.image_number, r.output_filename, r.state_id, r.camera_id,
                r.part_id, r.placement_id, r.turntable_id,
                r.turntable_angle_deg, r.light_id, r.light_command,
                r.group_id, r.split,
            )
            h.update(("|".join(map(str, fields)) + "\n").encode("utf-8"))
        return h.hexdigest()

class DatasetSession:
    def __init__(self, root: Path, protocol: CaptureProtocol):
        self.root = Path(root).expanduser().resolve()
        self.protocol = protocol
        self.dataset_original_dir = self.root / "dataset_camera_gray"
        self.dataset_gray_master_dir = self.root / "dataset_gray_master"
        self.rejected_original_dir = self.dataset_original_dir / "rejected"
        self.rejected_gray_master_dir = self.dataset_gray_master_dir / "rejected"
        self.verification_original_dir = self.dataset_original_dir / "verification"
        self.verification_gray_master_dir = self.dataset_gray_master_dir / "verification"
        self.dataset_dither_dir = self.root / "dataset_4bit_dithered"
        self.rejected_dither_dir = self.dataset_dither_dir / "rejected"
        self.verification_dither_dir = self.dataset_dither_dir / "verification"
        self.dither_packed_dir = self.dataset_dither_dir / "packed"
        self.rejected_dither_packed_dir = self.dither_packed_dir / "rejected"
        self.verification_dither_packed_dir = self.dither_packed_dir / "verification"
        self.dataset8_dir = self.root / "dataset_8bit_master"
        self.train8_dir = self.dataset8_dir / "training"
        self.validation8_dir = self.dataset8_dir / "validation"
        self.test8_dir = self.dataset8_dir / "test"
        self.verification8_dir = self.dataset8_dir / "verification"
        self.rejected8_dir = self.dataset8_dir / "rejected"
        self.dataset4_dir = self.root / "dataset_4bit"
        self.train4_dir = self.dataset4_dir / "training"
        self.validation4_dir = self.dataset4_dir / "validation"
        self.test4_dir = self.dataset4_dir / "test"
        self.verification4_dir = self.dataset4_dir / "verification"
        self.rejected4_dir = self.dataset4_dir / "rejected"
        self.packed4_dir = self.dataset4_dir / "packed"
        self.packed4_train_dir = self.packed4_dir / "training"
        self.packed4_validation_dir = self.packed4_dir / "validation"
        self.packed4_test_dir = self.packed4_dir / "test"
        self.packed4_verification_dir = self.packed4_dir / "verification"
        self.packed4_rejected_dir = self.packed4_dir / "rejected"
        self.configuration_dir = self.root / "configuration"
        self.log_path = self.root / "capture_log.csv"
        self.metadata_path = self.root / "image_metadata.csv"
        self.plan_path = self.root / "capture_plan.csv"
        self.config_path = self.configuration_dir / "dataset_config.json"
        self.excel_path = self.root / "Aufnahmeplan_2400_LED_explizit_Verifikation24.xlsx"
        self.verification_list_path = self.root / "verification_24.csv"
        self._active_metadata_numbers: set[int] | None = None

    @classmethod
    def create_or_open(cls, root: Path, bundled_plan: Path, bundled_excel: Path | None = None):
        root = Path(root).expanduser().resolve()
        root.mkdir(parents=True, exist_ok=True)
        target_plan = root / "capture_plan.csv"
        bundled_protocol = CaptureProtocol.load_csv(bundled_plan)
        mode = "created"

        if target_plan.exists():
            existing_protocol = CaptureProtocol.load_csv(target_plan)
            if existing_protocol.core_signature() != bundled_protocol.core_signature():
                raise ValueError(
                    "Der vorhandene capture_plan.csv gehört nicht zu diesem Aufnahmeprotokoll. "
                    "Der Ordner wird aus Sicherheitsgründen nicht verändert."
                )
            mode = "opened"
        else:
            image_exts = {".jpg", ".jpeg", ".png"}
            foreign_images = [p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in image_exts]
            if foreign_images:
                raise ValueError(
                    "Der gewählte Ordner enthält bereits Bilder, aber keinen capture_plan.csv. "
                    "Bitte einen leeren Ordner oder einen bereits von dieser GUI erzeugten Datensatz wählen."
                )
            shutil.copy2(bundled_plan, target_plan)

        protocol = CaptureProtocol.load_csv(target_plan)
        session = cls(root, protocol)
        session.ensure_layout()
        session._load_active_metadata_numbers()
        bundled_verification = bundled_plan.parent / "verification_24.csv"
        if bundled_verification.is_file() and not session.verification_list_path.exists():
            shutil.copy2(bundled_verification, session.verification_list_path)
        if bundled_excel and not session.excel_path.exists():
            shutil.copy2(bundled_excel, session.excel_path)
        session._ensure_config_template()
        session.sync_derived_variants()
        session.sync_verification_copies(remove_stale=True)
        return session, protocol, mode

    def ensure_layout(self):
        for p in (
            self.train8_dir, self.validation8_dir, self.test8_dir, self.verification8_dir, self.rejected8_dir,
            self.train4_dir, self.validation4_dir, self.test4_dir, self.verification4_dir, self.rejected4_dir,
            self.packed4_train_dir, self.packed4_validation_dir, self.packed4_test_dir,
            self.packed4_verification_dir, self.packed4_rejected_dir, self.configuration_dir,
            self.rejected_original_dir,self.rejected_gray_master_dir,self.verification_original_dir,self.verification_gray_master_dir,
            self.rejected_dither_dir,self.verification_dither_dir,self.rejected_dither_packed_dir,self.verification_dither_packed_dir,
            *(self.dataset_original_dir/s for s in ("training","validation","test")),
            *(self.dataset_gray_master_dir/s for s in ("training","validation","test")),
            *(self.dataset_dither_dir/s for s in ("training","validation","test")),
            *(self.dither_packed_dir/s for s in ("training","validation","test")),
        ):
            p.mkdir(parents=True, exist_ok=True)
        if not self.log_path.exists():
            with self.log_path.open("w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(["timestamp", "event", "image_number", "group_id", "split", "filename", "detail"])
        if not self.metadata_path.exists():
            with self.metadata_path.open("w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow([
                    "timestamp", "image_number", "filename", "group_id", "state_id", "split",
                    "camera_id", "camera_angle_deg", "camera_status",
                    "turntable_id", "turntable_angle_deg", "rig_status",
                    "light_id", "active_leds", "pwm_percent", "light_command",
                    "turn_settle_s", "light_settle_s", "post_capture_light_s",
                    "preprocess", "quantization_4bit", "packed_4bit_bytes", "configuration_sha256",
                    "camera_gray_width", "camera_gray_height", "camera_gray_saved", "gray_master_saved",
                    "quantization_dither", "dither_packed_bytes"
                ])

    def _load_active_metadata_numbers(self):
        active: set[int] = set()
        if self.metadata_path.exists():
            with self.metadata_path.open("r", newline="", encoding="utf-8") as f:
                for record in csv.DictReader(f):
                    try:
                        number = int(record.get("image_number", ""))
                    except (ValueError, TypeError):
                        continue
                    # Do not trust an unrelated or malformed metadata record.
                    row = self.protocol.by_image_number.get(number)
                    if (row is not None and record.get("filename") == row.output_filename
                            and record.get("camera_gray_saved") == "1"
                            and record.get("gray_master_saved") == "1"
                            and record.get("packed_4bit_bytes") == "4608"
                            and record.get("dither_packed_bytes") == "4608"
                            and len(record.get("configuration_sha256") or "") == 64):
                        active.add(number)
        self._active_metadata_numbers = active
        return active

    def _active_numbers(self):
        if self._active_metadata_numbers is None:
            return self._load_active_metadata_numbers()
        return self._active_metadata_numbers

    def _ensure_config_template(self):
        if self.config_path.exists():
            config = self._read_config_raw()
            if int(config.get("schema_version", 0)) != DATASET_CONFIG_VERSION:
                raise ValueError("Der Datensatz verwendet ein anderes Konfigurationsschema. "
                                 "Für diese Erfassung einen neuen Datensatzordner verwenden.")
            return
        config = {
            "schema_version": DATASET_CONFIG_VERSION,
            "created_at": _now(), "locked": False, "locked_at": None,
            "protocol": {
                "capture_plan_file": self.plan_path.name,
                "capture_plan_sha256": _sha256_file(self.plan_path),
                "protocol_core_signature": self.protocol.core_signature(),
                "planned_images": 2400, "planned_groups": 480,
                "splits": {"training": 1680, "validation": 360, "test": 360},
                "verification": "24 fixed copies selected from validation; 3 per state",
            },
            "camera": {
                "board": "ESP32-S3-EYE v2.2", "sensor": "OV2640",
                "transport_format": "GRAYSCALE_Y8", "transport_frame": "UXGA 1600x1200",
                "frozen_status_line": None, "frozen_status": None,
                "policy": "After camera calibration: automatic exposure, automatic gain and automatic white balance disabled; sensor remains UXGA during preview and capture; all exposed image-affecting sensor parameters remain constant."
            },
            "rig": {
                "controller": "Arduino UNO R4 WiFi",
                "led_channels": {"LED1": "D3", "LED2": "D5", "LED3": "D6", "LED4": "D10"},
                "servo_pin": "D9", "frozen_status_line": None, "frozen_status": None,
            },
            "acquisition": {
                "turn_settle_s": 0.60, "light_settle_s": 1.00, "post_capture_light_s": 0.00,
                "led_policy": "LEDs off during rotation; prepare UXGA; enable target lighting; wait 1.00 s; acquire and check exposure while illuminated; switch LEDs off after FRAME_BEGIN confirms completed sensor frame.",
            },
            "preprocessing": self._preprocessing_definition(),
            "datasets": self._dataset_definition(),
            "notes": [
                "Camera Y8 frame and center cropped grayscale master are archived losslessly. Grayscale 8-bit and two 4-bit variants are deterministically derived from that one image. No second exposure occurs.",
                "The viewable 4-bit PNG uses an 8-bit PNG container but contains only reconstructed levels 0,17,...,255. True physical 4-bit storage is additionally written to dataset_4bit/packed as 4608-byte files.",
                "Verification is not a fourth ML split; it is a fixed 24-image benchmark subset copied from validation.",
            ],
        }
        self._write_config(config)

    @staticmethod
    def _preprocessing_definition():
        return {
            "camera_transport": "1600x1200 GRAYSCALE 8-bit sensor-ISP Y extracted by esp32-camera from OV2640 YUV422 (not raw Bayer)",
            "square_crop": "centered 1200x1200 grayscale crop (lossless PNG)",
            "resize": "Pillow Lanczos from 1200x1200 native Y luminance to 96x96",
            "grayscale": "direct Y sample, no host RGB-to-L transform; OV2640 ISP gains/white balance remain image-affecting",
            "master_shape": "1200x1200x1", "master_bit_depth": 8,
            "q4_formula": "q4(x)=round(15*x/255)",
            "reconstruction_formula": "x_hat4=round(255*q4/15)=17*q4",
            "q4_levels": [i*17 for i in range(16)],
            "dither": "deterministic Floyd-Steinberg diffusion 7/16,3/16,5/16,1/16 to the same 16 levels",
            "packing": "two q4 pixel codes per byte; first pixel high nibble, second pixel low nibble; 96x96 -> 4608 bytes",
            "training_note": "Model development and data augmentation are separate downstream operations. All image representations originate from a single camera exposure.",
        }

    @staticmethod
    def _dataset_definition():
        return {
            "camera_gray": "dataset_camera_gray/{training,validation,test,verification} lossless 1600x1200 Y PNG",
            "gray_master": "dataset_gray_master/{training,validation,test,verification} centered 1200x1200 Y PNG",
            "8bit_master": "dataset_8bit_master/{training,validation,test,verification}",
            "4bit_view": "dataset_4bit/{training,validation,test,verification} as reconstructed 16-level PNG",
            "4bit_packed": "dataset_4bit/packed/{training,validation,test,verification} as true packed 4-bit .bin",
            "4bit_dithered": "dataset_4bit_dithered/{training,validation,test,verification} reconstructed 16-level PNG and packed/*.bin",
        }

    def _read_config_raw(self):
        with self.config_path.open("r", encoding="utf-8") as f: return json.load(f)
    def _read_config(self):
        self._ensure_config_template(); return self._read_config_raw()
    def _write_config(self, config):
        self.configuration_dir.mkdir(parents=True, exist_ok=True)
        tmp = self.config_path.with_suffix(".json.part")
        tmp.write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        tmp.replace(self.config_path)

    @property
    def configuration_locked(self): return bool(self._read_config().get("locked"))
    def configuration_fingerprint(self): return hashlib.sha256(self.config_path.read_bytes()).hexdigest()

    def frozen_camera_status(self) -> dict[str, str]:
        config = self._read_config()
        if not config.get("locked"):
            raise ValueError("Datensatzkonfiguration ist noch nicht eingefroren.")
        frozen = config.get("camera", {}).get("frozen_status") or {}
        if not frozen:
            raise ValueError("Keine gespeicherte Kamerakonfiguration im Datensatz gefunden.")
        return dict(frozen)

    def lock_configuration(self, camera_status_line, rig_status_line, acquisition):
        camera = parse_status_line(camera_status_line); rig = parse_status_line(rig_status_line)
        for key in ("aec", "agc", "awb"):
            if camera.get(key) != "0":
                raise ValueError(f"Kamera ist nicht eingefroren: {key}={camera.get(key)!r}.")
        if camera.get("reg_manual_ok") != "1" or camera.get("awb_gain") != "1":
            raise ValueError("Hardware-Register bzw. die Weißabgleich-Verstärkung sind nicht eingefroren.")
        for key in ("reg_com8","reg_reg04","reg_aec","reg_reg45","reg_gain","reg_ctrl1","reg_quality","reg_wb_r","reg_wb_g","reg_wb_b"):
            if key not in camera:
                raise ValueError(f"Kamera-Firmware liefert keinen Registerstatus: {key}")
        if (camera.get("frame") != "1600x1200" or camera.get("pixfmt") != "GRAYSCALE" or
            camera.get("firmware") != "DATASET_Y8_UXGA"):
            raise ValueError("Kamera muss mit der Aufnahme-Firmware in UXGA laufen.")
        config = self._read_config()
        if config.get("locked"):
            raise ValueError("Die Datensatzkonfiguration ist bereits endgültig gesperrt. "
                             "Sie darf auch bei noch nicht gespeicherten Bildern nicht überschrieben werden.")
        config["locked"] = True; config["locked_at"] = _now()
        config["protocol"]["capture_plan_sha256"] = _sha256_file(self.plan_path)
        config["camera"]["frozen_status_line"] = camera_status_line
        config["camera"]["frozen_status"] = camera
        config["rig"]["frozen_status_line"] = rig_status_line
        config["rig"]["frozen_status"] = rig
        config["acquisition"].update({k: float(v) for k,v in acquisition.items()})
        self._write_config(config)
        return self.configuration_fingerprint()

    def verify_camera_configuration(self, camera_status_line):
        config = self._read_config()
        if not config.get("locked"): raise ValueError("Datensatzkonfiguration ist noch nicht eingefroren.")
        current_camera = parse_status_line(camera_status_line)
        frozen_camera = config.get("camera", {}).get("frozen_status") or {}
        
        for key, expected in frozen_camera.items():
            actual = current_camera.get(key)
            if actual != expected:
                raise ValueError(f"Kamerakonfiguration abweichend: {key}={actual!r}, erwartet {expected!r}. Aufnahme abgebrochen.")
        for key in ("aec", "agc", "awb"):
            if current_camera.get(key) != "0": raise ValueError(f"Kameraautomatik ist wieder aktiv ({key}). Aufnahme abgebrochen.")
        if current_camera.get("reg_manual_ok") != "1":
            raise ValueError("Tatsächliche Sensorregister weichen von den erwarteten manuellen Kameraeinstellungen ab.")

    def verify_hardware_configuration(self, camera_status_line, rig_status_line):
        config = self._read_config()
        if not config.get("locked"): raise ValueError("Datensatzkonfiguration ist noch nicht eingefroren.")
        expected_plan_hash = config.get("protocol", {}).get("capture_plan_sha256")
        if expected_plan_hash and _sha256_file(self.plan_path) != expected_plan_hash:
            raise ValueError("capture_plan.csv wurde nach dem Konfigurations-Lock verändert. Aufnahme abgebrochen.")
        self.verify_camera_configuration(camera_status_line)
        current_rig = parse_status_line(rig_status_line); frozen_rig = config.get("rig", {}).get("frozen_status") or {}
        dynamic = {"angle", "leds", "pwm"}
        for key, expected in frozen_rig.items():
            if key in dynamic: continue
            if current_rig.get(key) != expected:
                raise ValueError(f"Apparaturkonfiguration abweichend: {key}={current_rig.get(key)!r}, erwartet {expected!r}. Aufnahme abgebrochen.")

    def verify_acquisition_configuration(self, acquisition):
        config=self._read_config(); frozen=config.get("acquisition", {})
        if not config.get("locked"): raise ValueError("Datensatzkonfiguration ist noch nicht eingefroren.")
        for key in ("turn_settle_s","light_settle_s","post_capture_light_s"):
            expected=float(frozen.get(key)); actual=float(acquisition.get(key))
            if abs(actual-expected)>1e-9: raise ValueError(f"Aufnahmezeitparameter verändert: {key}={actual}, erwartet {expected}. Aufnahme abgebrochen.")

    def verify_capture_state(self, row, rig_status_line):
        rig = parse_status_line(rig_status_line)
        missing = {"angle", "leds", "pwm"} - rig.keys()
        if missing:
            raise ValueError(f"Apparaturstatus unvollständig ({', '.join(sorted(missing))}); Aufnahme abgebrochen.")
        try:
            actual_angle = float(rig["angle"])
            actual_pwm = float(rig["pwm"])
        except ValueError as exc:
            raise ValueError("Apparaturstatus enthält ungültige Winkel-/PWM-Werte.") from exc
        if not math.isfinite(actual_angle) or abs(actual_angle - row.turntable_angle_deg) > 1.0:
            raise ValueError(f"Drehtellerstatus passt nicht zum Plan: {actual_angle}° statt {row.turntable_angle_deg}°.")
        expected_leds = ",".join(str(x) for x in row.led_channels) if row.led_channels else "off"
        if rig["leds"] != expected_leds:
            raise ValueError(f"LED-Status passt nicht zum Plan: {rig['leds']!r} statt {expected_leds!r}.")
        if not math.isfinite(actual_pwm) or actual_pwm != row.light_pwm_percent:
            raise ValueError(f"LED-PWM passt nicht zum Plan: {rig['pwm']} statt {row.light_pwm_percent} %.")

    def split8_dir(self, split): return {"train":self.train8_dir,"validation":self.validation8_dir,"test":self.test8_dir}[split]
    def split4_dir(self, split): return {"train":self.train4_dir,"validation":self.validation4_dir,"test":self.test4_dir}[split]
    def packed4_split_dir(self, split): return {"train":self.packed4_train_dir,"validation":self.packed4_validation_dir,"test":self.packed4_test_dir}[split]
    def image_path(self, row, bit_depth=8): return (self.split8_dir(row.split) if int(bit_depth)==8 else self.split4_dir(row.split)) / row.output_filename
    def packed4_path(self, row): return self.packed4_split_dir(row.split) / (Path(row.output_filename).stem + ".bin")
    def verification_path(self, row, bit_depth=8): return (self.verification8_dir if int(bit_depth)==8 else self.verification4_dir) / row.output_filename
    def packed4_verification_path(self,row): return self.packed4_verification_dir / (Path(row.output_filename).stem + ".bin")

    def variant_path(self,row,variant,verification=False):
        roots={"gray":self.dataset_original_dir,"master":self.dataset_gray_master_dir,"dither":self.dataset_dither_dir,
               "dither_packed":self.dither_packed_dir}
        exts={"gray":".png","master":".png","dither":".png","dither_packed":".bin"}
        root=roots[variant];split="verification" if verification else {"train":"training","validation":"validation","test":"test"}[row.split]
        return root/split/(Path(row.output_filename).stem+exts[variant])

    def _all_variant_paths(self,row,verification=False):
        return [self.variant_path(row,"gray",verification),self.variant_path(row,"master",verification),
                (self.verification_path(row,8) if verification else self.image_path(row,8)),
                (self.verification_path(row,4) if verification else self.image_path(row,4)),
                (self.packed4_verification_path(row) if verification else self.packed4_path(row)),
                self.variant_path(row,"dither",verification),self.variant_path(row,"dither_packed",verification)]

    def exists(self,row):
        if row.image_number not in self._active_numbers():
            return False
        paths=self._all_variant_paths(row)
        return (all(p.is_file() and p.stat().st_size>0 for p in paths) and
                paths[4].stat().st_size==4608 and paths[6].stat().st_size==4608)
    def variant_exists(self,row,bit_depth=8): return self.image_path(row,bit_depth).exists()
    def group_complete(self,g): return all(self.exists(r) for r in g.rows)
    def group_count(self,g): return sum(1 for r in g.rows if self.exists(r))

    def _write_atomic(self,path,data):
        path.parent.mkdir(parents=True,exist_ok=True); tmp=path.with_suffix(path.suffix+".part"); tmp.write_bytes(data); tmp.replace(path)

    def write_image(self,row,camera_gray,camera_status_line,rig_status_line,acquisition):
        if not self.configuration_locked: raise ValueError("Datensatzkonfiguration ist nicht eingefroren.")
        self.verify_hardware_configuration(camera_status_line,rig_status_line)
        self.verify_acquisition_configuration(acquisition)
        image=build_variants(camera_gray)
        if (image.source_width,image.source_height)!=(1600,1200):
            raise ValueError(f"Erwartetes 1600x1200 Y-Grauframe, erhalten {image.source_width}x{image.source_height}")
        payloads=[image.source_gray_png,image.master_gray_png,image.image8_png,image.image4_png,
                  image.image4_packed,image.dither4_png,image.dither4_packed]
        targets=self._all_variant_paths(row)
        for path,data in zip(targets,payloads):self._write_atomic(path,data)
        if row.verification:
            for source,target in zip(targets,self._all_variant_paths(row,True)):
                shutil.copy2(source,target)
        fp=self.configuration_fingerprint()
        self._remove_active_metadata(row.image_number)
        with self.metadata_path.open("a",newline="",encoding="utf-8") as f:
            csv.writer(f).writerow([
                _now(),row.image_number,row.output_filename,row.group_id,row.state_id,row.split,row.camera_id,row.camera_angle,camera_status_line,
                row.turntable_id,row.turntable_angle_deg,rig_status_line,row.light_id,row.light_active_leds,row.light_pwm_percent,row.light_command,
                acquisition["turn_settle_s"],acquisition["light_settle_s"],acquisition["post_capture_light_s"],
                "OV2640 Y via YUV422 -> Y8 1600x1200 -> Y8 crop 1200x1200 -> Lanczos 96x96",
                "q4=round(15*x/255); xhat=17*q4",4608,fp,
                image.source_width,image.source_height,1,1,"Floyd-Steinberg deterministic 16 levels",4608,
            ])
        self._active_numbers().add(row.image_number)
        self.log("CAPTURE_OK",row,f"gray={len(camera_gray)} master={len(image.master_gray_png)} 8bit={len(image.image8_png)} 4bit=4608 dither4=4608 config={fp}")

    def sync_derived_variants(self):
        """Recreate missing derivatives ONLY from archived lossless sensor Y PNG."""
        for row in self.protocol.rows:
            if row.image_number not in self._active_numbers():
                continue  # orphaned source from a failed transaction; do not complete it
            source=self.variant_path(row,"gray")
            if not source.exists():
                continue
            targets=self._all_variant_paths(row)
            if all(t.is_file() and t.stat().st_size > 0 for t in targets) and \
               targets[4].stat().st_size == 4608 and targets[6].stat().st_size == 4608:
                continue
            try:
                image=build_variants_from_source_png(source.read_bytes())
                if (image.source_width,image.source_height)!=(1600,1200):
                    raise ValueError("Original-Graubild hat keine UXGA-Auflösung")
                payloads=[image.source_gray_png,image.master_gray_png,image.image8_png,
                          image.image4_png,image.image4_packed,image.dither4_png,image.dither4_packed]
                for idx,(path,data) in enumerate(zip(targets,payloads)):
                    if (not path.is_file() or path.stat().st_size == 0 or
                            (idx in (4,6) and path.stat().st_size != 4608)):
                        self._write_atomic(path,data)
            except Exception as exc:
                self.log("DERIVE_ERROR",row,str(exc))

    def _remove_active_metadata(self, image_number):
        if not self.metadata_path.exists(): return
        with self.metadata_path.open("r",newline="",encoding="utf-8") as f:
            records=list(csv.reader(f))
        if not records: return
        kept=[records[0]] + [r for r in records[1:] if len(r)<2 or r[1]!=str(image_number)]
        tmp=self.metadata_path.with_suffix(".csv.part")
        with tmp.open("w",newline="",encoding="utf-8") as f: csv.writer(f).writerows(kept)
        tmp.replace(self.metadata_path)
        self._active_numbers().discard(image_number)

    def reject_image(self,row,reason="manual"):
        if not any(p.exists() for p in self._all_variant_paths(row)):return None
        stamp=datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        srcs=self._all_variant_paths(row)
        for src in srcs:
            if src.exists():
                rejected=src.parents[1]/'rejected'/(src.stem+'_'+stamp+src.suffix)
                rejected.parent.mkdir(parents=True,exist_ok=True);shutil.move(str(src),str(rejected))
        for path in self._all_variant_paths(row,True):
            if path.exists():path.unlink()
        self._remove_active_metadata(row.image_number)
        self.log('REJECTED',row,reason)
        return True

    def delete_image(self,row):
        if not any(p.exists() for p in self._all_variant_paths(row)):return False
        for p in self._all_variant_paths(row)+self._all_variant_paths(row,True):
            if p.exists():p.unlink()
        self._remove_active_metadata(row.image_number)
        self.log('DELETED',row,'permanent');return True

    def reject_group(self,g,reason="manual_group"):
        return sum(1 for r in g.rows if self.reject_image(r,reason) is not None)
    def log(self,event,row,detail=""):
        with self.log_path.open("a",newline="",encoding="utf-8") as f:
            csv.writer(f).writerow([_now(),event,row.image_number,row.group_id,row.split,row.output_filename,detail])
    def missing_rows(self,g): return [r for r in g.rows if not self.exists(r)]
    def first_incomplete_group(self):
        for gid in self.protocol.group_order:
            g=self.protocol.groups[gid]
            if not self.group_complete(g): return g
        return None
    def completed_images(self): return sum(1 for r in self.protocol.rows if self.exists(r))

    def sync_verification_copies(self,remove_stale=True):
        selected={r.output_filename:r for r in self.protocol.rows if r.verification}
        for row in self.protocol.rows:
            if not row.verification:continue
            committed = self.exists(row)
            for source,target in zip(self._all_variant_paths(row),self._all_variant_paths(row,True)):
                if committed and source.exists() and not target.exists():
                    target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,target)
                elif (not committed or not source.exists()) and target.exists():target.unlink()
        if remove_stale:
            for d in (self.verification8_dir,self.verification4_dir,self.packed4_verification_dir,
                      self.verification_original_dir,self.verification_gray_master_dir,self.verification_dither_dir,self.verification_dither_packed_dir):
                for p in d.iterdir():
                    if p.is_file() and (p.stem+'.png') not in selected:p.unlink()

def state_order(protocol: CaptureProtocol) -> list[tuple[str, str]]:
    seen = set()
    out = []
    for r in protocol.rows:
        key = (r.state_id, r.state_name)
        if key not in seen:
            seen.add(key)
            out.append(key)
    return out

def unique_in_order(values: Iterable[str]) -> list[str]:
    seen = set()
    out = []
    for v in values:
        if v not in seen:
            seen.add(v)
            out.append(v)
    return out