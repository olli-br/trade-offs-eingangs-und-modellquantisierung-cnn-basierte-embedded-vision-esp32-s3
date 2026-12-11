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
#   06_Ergebnisse/05_Auswertung/src/start.py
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
import json
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from . import (abbildungen, ausgabe, k00_pruefung, k01_rohdaten, k02_methodik, k03_guete, k04_quantisierung,
               k05_kreuzbetrieb, k06_ressourcen, k07_systembewertung, k08_zusatzversuche, k09_kennzahlen, k10_abdeckung,
               k11_kameratest, kameratest_ausgaben, readme,
               tabellen, anhang)
from .basis import AuswertungsFehler, Register, fail
from .laden import lade_alles
from .statistik import GekreuzterBootstrap

KENNUNG = "AUSWERTUNG_VERSION: BA_ERGEBNISSE"
WURZEL = Path(__file__).resolve().parents[1]
EINGABEN = ("datensatz", "modelle", "mcu", "stabilitaet")

@dataclass
class Kontext:
    daten: dict
    out: Path
    reg: Register
    boot: GekreuzterBootstrap
    schwelle: float
    konfig: dict
    def ordner(self, relativ: str) -> Path:
        p = self.out / relativ
        p.mkdir(parents=True, exist_ok=True)
        return p

def _bootstrap(daten, konfig) -> GekreuzterBootstrap:
    tabellen = {}
    for groesse, lauf in list(daten["lauf"].items()) + [(96, daten["dither_lauf"])]:
        for (var, met), g in lauf.vorhersagen.groupby(["input_variant", "method"], sort=True):
            tabellen[f"{groesse}|{var}|{met}"] = g
    return GekreuzterBootstrap(tabellen, int(konfig["bootstrap_ziehungen"]), int(konfig["bootstrap_startwert"]))

def _relevanzschwelle(daten) -> float:
    werte = set()
    for groesse in daten["summary"]:
        for name in ("main_effects", "method_effects", "cross_input"):
            werte |= set(daten["summary"][groesse][name].relevance_margin_pp.round(9))
    if len(werte) != 1:
        fail(f"Uneinheitliche Relevanzschwelle in der Modellentwicklung: {werte}")
    return float(werte.pop())

def _ausgabe_vorbereiten(out: Path):
    if out.exists() and any(out.iterdir()):
        marker = out / "README.md"
        if not marker.is_file() and (out / "README_AUSWERTUNG.md").is_file():
            marker = out / "README_AUSWERTUNG.md"
        if not marker.is_file() or "AUSWERTUNG_VERSION:" not in marker.read_text(encoding="utf-8"):
            fail("Der Ausgabeordner enthält fremde oder ältere Dateien. Bitte einen neuen, leeren "
                 "Ordner angeben (verhindert, dass alte Grafiken und Tabellen zurückbleiben).")
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)

def main(args):
    pfade = {k: Path(getattr(args, k)).expanduser().resolve() for k in EINGABEN + ("ausgabe",)}
    for k in EINGABEN:
        if not pfade[k].is_dir():
            fail(f"Eingabeordner fehlt: {k} = {pfade[k]}")
        if pfade["ausgabe"] == pfade[k] or pfade[k] in pfade["ausgabe"].parents:
            fail("Der Ausgabeordner darf nicht innerhalb eines Eingabeordners liegen.")
    if WURZEL in pfade["ausgabe"].parents or pfade["ausgabe"] == WURZEL:
        fail("Der Ausgabeordner darf nicht im Ordner Auswertung liegen.")
    konfig = json.loads((WURZEL / "config" / "auswertung.json").read_text(encoding="utf-8"))
    print("Lese Eingaben …", flush=True)
    daten = lade_alles(pfade["datensatz"], pfade["modelle"], pfade["mcu"], pfade["stabilitaet"], konfig)
    print(f"Gekreuzter Bootstrap ({konfig['bootstrap_ziehungen']} Ziehungen) …", flush=True)
    boot = _bootstrap(daten, konfig)
    _ausgabe_vorbereiten(pfade["ausgabe"])
    k = Kontext(daten, pfade["ausgabe"], Register(), boot, _relevanzschwelle(daten), konfig)
    for modul in (k00_pruefung, k01_rohdaten, k02_methodik, k03_guete, k04_quantisierung,
                  k05_kreuzbetrieb, k06_ressourcen, k07_systembewertung, k08_zusatzversuche, k11_kameratest):
        print("  ->", modul.__name__.rsplit(".", 1)[-1], flush=True)
        modul.run(k)
    print("  -> Abbildungen und Tabellen", flush=True)
    k.ausgaben = abbildungen.alle(k) + tabellen.alle(k) + anhang.alle(k) + kameratest_ausgaben.alle(k)
    ausgabe.schreiben(k, KENNUNG, kompilieren=not getattr(args, "ohne_vorschau", False))
    print("  -> Kennzahlen je Ziel und Forschungsfrage", flush=True)
    k09_kennzahlen.run(k, WURZEL)
    print("  -> Abdeckung der Ziele und Forschungsfragen", flush=True)
    k10_abdeckung.run(k)
    readme.run(k, KENNUNG, pfade)
    print(f"Fertig: {pfade['ausgabe']}")

def cli():
    p = argparse.ArgumentParser(description="Auswertung der Bachelorarbeit (nur lesender Zugriff auf die Eingaben)")
    for name in EINGABEN + ("ausgabe",):
        p.add_argument("--" + name)
    p.add_argument("--config", default=None, help="JSON mit den fünf Ordnerpfaden (relativ zu Auswertung/)")
    p.add_argument("--ohne-vorschau", dest="ohne_vorschau", action="store_true",
                   help="LaTeX-Vorschau (PDF/SVG) nicht kompilieren")
    a = p.parse_args()
    if a.config:
        v = json.loads(Path(a.config).read_text(encoding="utf-8"))
        for k in EINGABEN + ("ausgabe",):
            if getattr(a, k) is None:
                pp = Path(v[k]).expanduser()
                setattr(a, k, str(pp if pp.is_absolute() else WURZEL / pp))
    if not all(getattr(a, k) for k in EINGABEN + ("ausgabe",)):
        p.error("Fünf Ordnerpfade benötigt (Parameter oder config/pfade.json)")
    try:
        main(a)
    except AuswertungsFehler as e:
        print(f"FEHLER: {e}", file=sys.stderr)
        sys.exit(1)

if __name__ == "__main__":
    cli()