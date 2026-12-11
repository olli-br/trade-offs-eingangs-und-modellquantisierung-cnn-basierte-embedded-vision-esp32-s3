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
#   06_Ergebnisse/05_Auswertung/src/k07_systembewertung.py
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
import pandas as pd
from .basis import O_WEITERE, VARIANTEN, anzeige, ganzzahl, pruefe, schreibe_csv, zahl, zerlege

ORDNER = f"{O_WEITERE}/06_Systembewertung"
ZIELE = [("makro_f1_prozent", "max", "Makro-F1", "pp"), ("gesamtzeit_ms", "min", "Gesamtzeit", "ms"),
         ("arena_bytes", "min", "Arena", "B"), ("modelldatei_bytes", "min", "Modelldatei", "B"),
         ("bildquellpuffer_bytes", "min", "Bildquellpuffer", "B")]

def _besser(a, b, spalte, richtung, tol_abs=0.0, tol_rel=0.0):
    """+1: a besser als b, -1: schlechter, 0: gleich (innerhalb der Toleranz)."""
    d = a[spalte] - b[spalte]
    grenze = max(tol_abs, tol_rel * max(abs(a[spalte]), abs(b[spalte])))
    if abs(d) <= grenze:
        return 0
    return (1 if d > 0 else -1) * (1 if richtung == "max" else -1)

def _dominanz(df, tol_f1=0.0, tol_rel=0.0):
    erg = {}
    for i, a in df.iterrows():
        dominiert_von = []
        for j, b in df.iterrows():
            if i == j:
                continue
            vgl = [_besser(b, a, s, r, tol_f1 if s == "makro_f1_prozent" else 0.0,
                           0.0 if s == "makro_f1_prozent" else tol_rel) for s, r, _, _ in ZIELE]
            if all(v >= 0 for v in vgl) and any(v > 0 for v in vgl):
                dominiert_von.append(b.variante)
        erg[a.variante] = dominiert_von
    return erg

def run(k):
    o = k.ordner(ORDNER)
    pruefe(int(k.daten["mcu"][96]["manifest"]["seed"]) == int(k.mcu_seed),
           f"Messartefakte von Seed {k.daten['mcu'][96]['manifest']['seed']}, Auswahl der Auswertung {k.mcu_seed}")
    m = k.daten["mcu"][96]["haupt"].set_index("variant").loc[list(VARIANTEN)].reset_index()
    g = k.guete_je_seed
    g = g[(g.aufloesung == 96) & (g.split == "test") & (g.betrieb == "regulär")]
    zeilen = []
    for r in m.itertuples(index=False):
        bit, met = zerlege(r.variant)
        mcu_f1 = float(g[(g.seed == k.mcu_seed) & (g.eingabe_schluessel == bit) & (g.verfahren == met)].makro_f1_prozent.iloc[0])
        alle = g[(g.eingabe_schluessel == bit) & (g.verfahren == met)].makro_f1_prozent
        zeilen.append({"variante": r.variant, "konfiguration": anzeige(r.variant), "makro_f1_prozent": mcu_f1,
                       "makro_f1_fuenf_seeds_mittel": alle.mean(), "makro_f1_fuenf_seeds_min": alle.min(),
                       "makro_f1_fuenf_seeds_max": alle.max(), "gesamtzeit_ms": r.total_us_median / 1000,
                       "arena_bytes": r.arena_used_bytes, "modelldatei_bytes": r.model_bytes,
                       "bildquellpuffer_bytes": r.source_buffer_bytes})
    df = pd.DataFrame(zeilen)
    strikt = _dominanz(df)
    tol = k.konfig["pareto_toleranzen"]
    tolerant = _dominanz(df, float(tol["makro_f1_pp"]), float(tol["ressourcen_relativ_prozent"]) / 100)
    df["strikt_dominiert"] = df.variante.map(lambda v: bool(strikt[v]))
    df["strikt_dominiert_von"] = df.variante.map(lambda v: ", ".join(anzeige(x) for x in strikt[v]))
    df["toleranz_dominiert"] = df.variante.map(lambda v: bool(tolerant[v]))
    df["toleranz_dominiert_von"] = df.variante.map(lambda v: ", ".join(anzeige(x) for x in tolerant[v]))
    schreibe_csv(df, o / "pareto_auswertung.csv")
    k.reg.add(ORDNER, "pareto_auswertung.csv", "Detail",
              "Fünf Zielgrößen je Konfiguration (Makro-F1 des MCU-Seeds, Gesamtzeit, Arena, Modelldatei, Bildquellpuffer), "
              "strikte Pareto-Prüfung nach Z7 und ergänzende Toleranzbetrachtung; zusätzlich Mittel und Spanne des "
              "Makro-F1 über fünf Seeds zur Einordnung")
    beg = []
    for _, a in df[~df.strikt_dominiert].iterrows():
        for _, b in df.iterrows():
            if a.variante == b.variante or b.makro_f1_prozent <= a.makro_f1_prozent:
                continue
            vorteile = []
            for s, r, name, einheit in ZIELE[1:]:
                if _besser(a, b, s, r) > 0:
                    diff = abs(a[s] - b[s])
                    vorteile.append(f"{name} −{zahl(diff, 3) if einheit == 'ms' else ganzzahl(diff)} {einheit}")
            beg.append({"nicht_dominiert": anzeige(a.variante), "gegenueber_besserem_f1": anzeige(b.variante),
                        "f1_nachteil_pp": b.makro_f1_prozent - a.makro_f1_prozent,
                        "ressourcenvorteile": "; ".join(vorteile)})
    beg = pd.DataFrame(beg)
    schreibe_csv(beg, o / "pareto_ressourcenvergleich.csv")
    k.reg.add(ORDNER, "pareto_ressourcenvergleich.csv", "Detail",
              "Für jede nicht dominierte Konfiguration: Makro-F1-Abstand und Ressourcenunterschiede gegenüber jeder "
              "Konfiguration mit höherem Makro-F1")
    k.pareto = df
    k.pareto_ressourcenvergleich = beg