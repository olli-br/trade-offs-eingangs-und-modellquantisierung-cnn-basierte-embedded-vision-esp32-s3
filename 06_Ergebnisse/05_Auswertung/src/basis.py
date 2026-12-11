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
#   Auswertung 
#
# Projektpfad:
#   06_Ergebnisse/05_Auswertung/src/basis.py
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
import json
import math
from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
import numpy as np
import pandas as pd

VERFAHREN = ("FP32", "PTQ", "QAT")
EINGAENGE = ("8bit", "4bit_round", "4bit_cut")
VIER_BIT = ("4bit_round", "4bit_cut")
EINGANG_CODE = {"8bit": "8", "4bit_round": "4r", "4bit_cut": "4c"}
EINGANG_DE = {"8bit": "8 Bit", "4bit_round": "4 Bit R", "4bit_cut": "4 Bit A"}
EINGANG_LANG = {"8bit": "8 Bit", "4bit_round": "4 Bit durch Rundung", "4bit_cut": "4 Bit durch Abschneiden"}
VARIANTEN = tuple(EINGANG_CODE[e] + v.lower() for e in EINGAENGE for v in VERFAHREN)
QAT_VARIANTEN = ("8qat", "4rqat", "4cqat")
ZUSTAENDE = ("S000", "S001", "S010", "S011", "S100", "S101", "S110", "S111")
KLASSEN = ("screw", "nut", "washer")
KLASSEN_DE = {"screw": "Schraube", "nut": "Mutter", "washer": "Unterlegscheibe"}
DITHER = ("4bit_dithered", "4bit_cut_dithered")
DITHER_DE = {"4bit_dithered": "4 Bit R mit FS", "4bit_cut_dithered": "4 Bit A mit FS"}
O_LATEX = "1_LaTeX_fuer_die_Arbeit"
O_DATEN = "2_Daten_zu_Abbildungen_und_Tabellen"
O_BILDER = "3_Abbildungen_und_Tabellen_als_Bild"
O_WEITERE = "4_Weitere_Auswertungen"
O_ROH = "5_Rohdaten"
O_PRUEF = "6_Pruefprotokoll"

class AuswertungsFehler(RuntimeError):
    """Abbruch mit verständlicher Meldung statt stiller Fehlauswertung."""

def fail(meldung: str):
    raise AuswertungsFehler(meldung)

def variante(eingang: str, verfahren: str) -> str:
    """'4bit_cut', 'QAT' -> '4cqat' (Benennung der Mikrocontroller-Messungen)."""
    return EINGANG_CODE[eingang] + verfahren.lower()

def zerlege(var: str):
    """'4cqat_sram' -> ('4bit_cut', 'QAT'); Zusätze nach '_' werden ignoriert."""
    kern = var.split("_")[0]
    for e, c in EINGANG_CODE.items():
        if kern.startswith(c) and kern[len(c):].upper() in VERFAHREN:
            return e, kern[len(c):].upper()
    fail(f"Unbekannte Variante: {var}")

def anzeige(var: str) -> str:
    """'4cqat' -> '4 Bit A · QAT'."""
    e, v = zerlege(var)
    return f"{EINGANG_DE[e]} · {v}"


def anzeige_tex(var: str) -> str:
    e, v = zerlege(var)
    return EINGANG_DE[e].replace(" ", "~", 1) + r"\,$\cdot$\," + v

def lies_csv(pfad: Path, spalten=None, **kw) -> pd.DataFrame:
    pfad = Path(pfad)
    if not pfad.is_file():
        fail(f"Eingabedatei fehlt: {pfad}")
    df = pd.read_csv(pfad, **kw)
    if spalten:
        fehlend = set(spalten) - set(df.columns)
        if fehlend:
            fail(f"Spalten fehlen in {pfad}: {sorted(fehlend)}")
    return df

def lies_json(pfad: Path):
    pfad = Path(pfad)
    if not pfad.is_file():
        fail(f"Eingabedatei fehlt: {pfad}")
    return json.loads(pfad.read_text(encoding="utf-8"))

def schreibe_csv(df: pd.DataFrame, pfad: Path):
    pfad.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(pfad, index=False, float_format="%.10g", encoding="utf-8")

def runde_text(x, stellen=2, vorzeichen=False) -> str:
    """Kaufmännisch gerundete Zahl als Text mit Punkt (eine 5 an der ersten wegfallenden Stelle rundet vom
    Betrag her auf, z. B. 0,125 -> 0,13 und 136,595 -> 136,60). Ausgangspunkt ist die Dezimaldarstellung
    mit 12 signifikanten Stellen, damit Werte wie 136,595 oder −5,625 nicht durch die Binärdarstellung oder
    Rundungsrauschen der Mittelwertbildung abgerundet werden. Python rundet mit format() dagegen zur geraden Ziffer."""
    if not math.isfinite(float(x)):
        return f"{float(x)}"
    d = Decimal(format(float(x), ".12g")).quantize(Decimal(1).scaleb(-stellen), rounding=ROUND_HALF_UP)
    if d == 0:
        d = abs(d)
    text = f"{d:.{stellen}f}"
    if vorzeichen and d > 0:
        text = "+" + text
    return text

def zahl(x, stellen=2, vorzeichen=False, einheit="") -> str:
    """Deutsches Zahlenformat mit Dezimalkomma, echtem Minus und optionalem Vorzeichen."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "\u2013"
    text = runde_text(x, stellen, vorzeichen)
    if vorzeichen and not text.startswith(("+", "-")):
        text = "+" + text
    if float(text.replace("+", "")) == 0:
        text = text.replace("-", "").replace("+", "\u00b1" if vorzeichen else "")
    text = gruppieren(text).replace(".", ",").replace("-", "\u2212")
    return text + (f"\u202f{einheit}" if einheit else "")

def gruppieren(text: str) -> str:
    """Tausendergruppen wie siunitx (locale=DE): schmales Leerzeichen erst ab fünf Ziffern."""
    vz = text[0] if text[:1] in "+-\u00b1" else ""
    rumpf = text[len(vz):]
    ganz, _, rest = rumpf.partition(".")
    if len(ganz) >= 5:
        gruppen = []
        while ganz:
            gruppen.insert(0, ganz[-3:])
            ganz = ganz[:-3]
        ganz = "\u2009".join(gruppen)
    return vz + ganz + (("." + rest) if rest else "")

def ganzzahl(x) -> str:
    return gruppieren(runde_text(x, 0)).replace("-", "\u2212")

@dataclass
class Eintrag:
    kapitel: str        
    datei: str
    art: str            
    inhalt: str
    quelle: str = ""
    empfehlung: str = ""

@dataclass
class Register:
    """Sammelt alle erzeugten Dateien für README und Vollständigkeitsprüfung."""
    eintraege: list = field(default_factory=list)
    readme_abschnitte: dict = field(default_factory=dict)

    def add(self, *args, **kw):
        self.eintraege.append(Eintrag(*args, **kw))

    def abschnitt(self, schluessel: str, text: str):
        self.readme_abschnitte.setdefault(schluessel, []).append(text)

def markdown_tabelle(df: pd.DataFrame) -> str:
    kopf = "| " + " | ".join(str(c) for c in df.columns) + " |"
    trenner = "|" + "|".join("---" for _ in df.columns) + "|"
    zeilen = ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([kopf, trenner, *zeilen])

def pruefe(bedingung: bool, meldung: str):
    if not bool(bedingung):
        fail(meldung)

def np_float(x) -> float:
    return float(np.asarray(x, dtype=float))

def chiprevision(wert) -> str:
    """esp_chip_info() liefert die Revision im Format MXX (M = Hauptversion, XX = Nebenversion), z. B. 2 -> v0.2."""
    r = int(wert)
    return f"v{r // 100}.{r % 100}"