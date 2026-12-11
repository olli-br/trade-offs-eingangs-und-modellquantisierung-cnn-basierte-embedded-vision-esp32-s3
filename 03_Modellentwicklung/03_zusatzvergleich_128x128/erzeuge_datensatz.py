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
#   03_Modellentwicklung/03_zusatzvergleich_128x128/erzeuge_datensatz.py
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
import argparse
import hashlib
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path
import numpy as np
import PIL
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.dataset import (load_dataset_index, load_packed4_u8, load_u8,
                         quantize_4bit_u8, quantize_4bit_cut_u8, pack_4bit_u8,
                         quantize_floyd_steinberg_u8)

QUELLGROESSE = 96
ORDNER = ("dataset_8bit_master", "dataset_4bit_round", "dataset_4bit_cut")

def verkleinern(gray_master, groesse):

    return np.asarray(gray_master.resize((groesse, groesse), Image.Resampling.LANCZOS), dtype=np.uint8)

def packen(bild_4bit):

    codes = (np.asarray(bild_4bit, dtype=np.uint8) // 17).ravel()
    if codes.size % 2 or np.any(np.asarray(bild_4bit).ravel() % 17):
        raise ValueError("4-Bit-Bild nicht auf 16 Stufen quantisiert")
    return ((codes[0::2] << 4) | codes[1::2]).astype(np.uint8).tobytes()

def varianten(gray_master, groesse):
    acht = verkleinern(gray_master, groesse)
    vier = quantize_4bit_u8(acht)
    return acht, vier

def png_lesen(pfad):
    with Image.open(pfad) as bild:
        if bild.format != "PNG" or bild.mode != "L":
            raise ValueError(f"Erwartet 8-Bit-Grau-PNG: {pfad}")
        return np.asarray(bild, dtype=np.uint8)

def png_schreiben(pfad, array):
    pfad.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(array, dtype=np.uint8)).save(pfad, format="PNG")

def main():
    parser = argparse.ArgumentParser(description="Datensatz in anderer Eingangsgröße aus den 1200x1200-Mastern.")
    parser.add_argument("--quelle", required=True, help="vorhandener Datensatzordner (01_Datensatz, 96 x 96)")
    parser.add_argument("--ziel", required=True, help="neuer Datensatzordner, darf noch nicht existieren")
    parser.add_argument("--groesse", type=int, default=128, help="Kantenlänge der neuen Bilder (Standard 128)")
    args = parser.parse_args()
    quelle = Path(args.quelle).expanduser().resolve()
    ziel = Path(args.ziel).expanduser().resolve()
    groesse = int(args.groesse)
    if groesse <= 0 or groesse % 2:
        sys.exit("ABBRUCH: --groesse muss eine positive gerade Zahl sein")
    if ziel.exists() and any(ziel.iterdir()):
        sys.exit(f"ABBRUCH: {ziel} existiert bereits und ist nicht leer. Nichts wird überschrieben.")
    master_root = quelle / "dataset_gray_master"
    if not master_root.is_dir():
        sys.exit(f"ABBRUCH: {master_root} fehlt (1200 x 1200-Grauwert-Master der Datenerfassung)")
    index = load_dataset_index(quelle, strict_schema=True)
    if index.four_root is None:
        sys.exit('ABBRUCH: Im Quelldatensatz fehlt dataset_4bit')
    frame = index.frame.sort_values("image_id").reset_index(drop=True)
    print(f"{len(frame)} Bilder, Pillow {PIL.__version__}. Prüfe 96 x 96 und erzeuge {groesse} x {groesse} ...")
    abweichungen = []
    tmp = ziel.parent / (ziel.name + ".unfertig")
    if tmp.exists():
        shutil.rmtree(tmp)
    try:
        for nr, zeile in enumerate(frame.itertuples(index=False), start=1):
            rel = Path(zeile.path8).relative_to(index.eight_root)
            master_pfad = master_root / rel
            if not master_pfad.is_file():
                raise FileNotFoundError(f"Grauwert-Master fehlt: {master_pfad}")
            with Image.open(master_pfad) as gm:
                if gm.mode != "L" or gm.size[0] != gm.size[1]:
                    raise ValueError(f"Grauwert-Master ist kein quadratisches 8-Bit-Graubild: {master_pfad}")
                gm.load()
                acht96, vier96 = varianten(gm, QUELLGROESSE)
                acht, vier = varianten(gm, groesse)
                cut = quantize_4bit_cut_u8(acht)
            vergleiche = (
                ("8-Bit-Master", acht96, load_u8(zeile.path8)),
                ("4 Bit PNG", vier96, png_lesen(zeile.path4)),
                ("4 Bit BIN", vier96, load_packed4_u8(zeile.path4bin, QUELLGROESSE, QUELLGROESSE)),
            )
            for name, neu, alt in vergleiche:
                if not np.array_equal(neu, alt):
                    abweichungen.append((zeile.image_id, name, int(np.count_nonzero(neu != alt))))
            for ordner, bild, methode in zip(ORDNER, (acht, vier, cut),
                                             (None, '4bit_round', '4bit_cut')):
                png_schreiben(tmp / ordner / rel, bild)
                if methode is not None:
                    pfad = tmp / ordner / "packed" / rel.parent / (rel.stem + ".bin")
                    pfad.parent.mkdir(parents=True, exist_ok=True)
                    packed = pack_4bit_u8(bild, methode)
                    if len(packed) != groesse * groesse // 2:
                        raise RuntimeError(f'Falsche 4-Bit-BIN-Groesse: {pfad}')
                    pfad.write_bytes(packed)
            if nr % 200 == 0 or nr == len(frame):
                print(f"  {nr}/{len(frame)} Bilder, Abweichungen bei 96 x 96 bisher: {len(abweichungen)}")
        if abweichungen:
            beispiele = "\n".join(f"  {b} {n}: {k} Pixel" for b, n, k in abweichungen[:10])
            raise RuntimeError(
                f"{len(abweichungen)} Abweichungen beim Nachrechnen von 96 x 96, z. B.:\n{beispiele}\n"
                "Die Verarbeitung entspricht nicht exakt der Datenerfassung (oft eine andere Pillow-Version "
                "als bei der Aufnahme). Es wurde nichts angelegt.")
        for datei in ("capture_plan.csv", "verification_24.csv", "image_metadata.csv"):
            if (quelle / datei).is_file():
                shutil.copy2(quelle / datei, tmp / datei)
        shutil.copytree(quelle / "configuration", tmp / "configuration")
        skript = Path(__file__).resolve()
        (tmp / "configuration" / "abgeleitete_groesse.json").write_text(json.dumps({
            "eingangsgroesse": [groesse, groesse],
            "quelle": str(quelle),
            "quelle_grauwert_master": "dataset_gray_master (1200 x 1200, 8 Bit)",
            "verarbeitung": "Lanczos-Resampling wie 02_Datenerfassung/imaging.build_variants, "
                            "danach Round (15*x+127)//255 und Cut x>>4, beide als PNG/BIN",
            "pruefung_96x96": f"alle {len(frame)} Bilder bitgleich mit dem vorhandenen Datensatz",
            "pillow": PIL.__version__,
            "skript": str(skript.relative_to(ROOT)),
            "skript_sha256": hashlib.sha256(skript.read_bytes()).hexdigest(),
            "erstellt": datetime.now().isoformat(timespec="seconds"),
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        ziel.parent.mkdir(parents=True, exist_ok=True)
        if ziel.exists():
            ziel.rmdir()
        tmp.rename(ziel)
    except BaseException:
        if tmp.exists():
            shutil.rmtree(tmp)
        raise
    print(f"FERTIG: {ziel}")
    print(f"Prüfung 96 x 96: alle {len(frame)} Bilder bitgleich mit dem vorhandenen Datensatz.")

if __name__ == "__main__":
    main()