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
#   06_Ergebnisse/05_Auswertung/src/k09_kennzahlen.py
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
from pathlib import Path
import pandas as pd
from .basis import O_DATEN, O_ROH, O_WEITERE, ganzzahl, schreibe_csv, zahl

DATEI_CSV = "Kennzahlen_je_Ziel_und_Forschungsfrage.csv"
DATEI_XLSX = "Kennzahlen_je_Ziel_und_Forschungsfrage.xlsx"

ZIELE = {
    "Z1": ("Grundlage für FF1 und FF2", "Kontrollierte Datenerhebung und Datenvorverarbeitung"),
    "Z2": ("FF1", "Einfluss der Bildquelle (Bittiefe und 4-Bit-Kennlinie)"),
    "Z3": ("FF1", "Einfluss der Modellquantisierung"),
    "Z4": ("FF1", "Wechselwirkung beider Quantisierungsebenen"),
    "Z5": ("FF2", "Empfindlichkeit gegenüber einem Wechsel der Bildquelle"),
    "Z6": ("FF1", "Ressourcenbedarf und Ausführungszeit"),
    "Z7": ("FF1", "Gemeinsame Bewertung der Trade-offs"),
    "Zusatz": ("ergänzend", "Zusatzversuche ohne eigenes Ziel"),
}

SPALTEN = ["ziel", "forschungsfrage", "ziel_titel", "kennzahl", "konfiguration", "wert", "einheit", "anzeige",
           "ki90_unten", "ki90_oben", "ki95_unten", "ki95_oben", "einordnung", "abschnitt_vorschau", "beleg_vorschau",
           "latex_labels", "datei"]

EINORDNUNG_KURZ = {"relevanter Unterschied": "relevant", "nachweisbar, Relevanz offen": "nachweisbar",
                   "nachweisbar, kleiner als Relevanzschwelle": "nachweisbar",
                   "praktisch äquivalent": "äquivalent", "nicht entscheidbar": "nicht entscheidbar"}

class Sammler:
    def __init__(self, k, nummern):
        self.k = k
        self.v = nummern
        self.zeilen = []

    def beleg(self, *labels):
        teile = []
        for lab in labels:
            nr = self.v.get(lab)
            art = {"sec": "Abschnitt", "fig": "Abbildung", "tab": "Tabelle", "eq": "Gleichung"}[lab.split(":")[0]]
            teile.append(f"{art} {nr}" if nr else lab)
        return ", ".join(teile)

    def add(self, ziel, kennzahl, konfiguration, wert, einheit, anzeige=None, ki90=(None, None), ki95=(None, None),
            einordnung="", abschnitt="", belege=(), datei=""):
        ff, titel = ZIELE[ziel]
        if anzeige is None:
            anzeige = (zahl(wert, 2) + (f" {einheit}" if einheit else "")) if isinstance(wert, (int, float)) else str(wert)
        self.zeilen.append({
            "ziel": ziel, "forschungsfrage": ff, "ziel_titel": titel, "kennzahl": kennzahl,
            "konfiguration": konfiguration, "wert": wert, "einheit": einheit, "anzeige": anzeige,
            "ki90_unten": ki90[0], "ki90_oben": ki90[1], "ki95_unten": ki95[0], "ki95_oben": ki95[1],
            "einordnung": EINORDNUNG_KURZ.get(einordnung, einordnung),
            "abschnitt_vorschau": self.beleg(abschnitt) if abschnitt else "",
            "beleg_vorschau": self.beleg(*belege) if belege else "",
            "latex_labels": ", ".join(([abschnitt] if abschnitt else []) + list(belege)), "datei": datei})

    def kontrast(self, ziel, kennzahl, konfiguration, r, abschnitt, belege, datei, em=None):
        anzeige = f"{zahl(r.delta_pp, 2, True)} pp [{zahl(r.ki95_unten_pp, 2, True)}; {zahl(r.ki95_oben_pp, 2, True)}]"
        self.add(ziel, kennzahl, konfiguration, float(r.delta_pp), "pp", anzeige,
                 (float(r.ki90_unten_pp), float(r.ki90_oben_pp)), (float(r.ki95_unten_pp), float(r.ki95_oben_pp)),
                 r.einordnung, abschnitt, belege, datei)
        if em is not None:
            self.add(ziel, kennzahl.replace("Makro-F1", "Exact Match") + " (deskriptiv)", konfiguration, float(em), "pp",
                     zahl(em, 2, True) + " pp", abschnitt=abschnitt, belege=belege, datei=datei)

def _datei(a_name, k):
    for a in k.ausgaben:
        if a.name == a_name:
            return f"{O_DATEN}/{a.csv_name}"
    return ""

def sammeln(k, nummern) -> pd.DataFrame:
    s = Sammler(k, nummern)
    b = k.bildliste
    sp = k.methodik["split"].set_index("teil")
    datei_bilder = f"{O_ROH}/01_Bildliste_und_Aufteilung.csv"
    je_zustand = b.groupby("belegungszustand").size()
    je_gruppe = b.groupby("aufnahmegruppe").size()
    s.add("Z1", "Bilder im Datensatz", "gesamt", int(len(b)), "Bilder", ganzzahl(len(b)) + " Bilder",
          abschnitt="sec:ergebnisse_datensatz", belege=("tab:datensatz",), datei=datei_bilder)
    s.add("Z1", "Bilder je Belegungszustand", f"{len(je_zustand)} Zustände", int(je_zustand.min()), "Bilder",
          (f"je {ganzzahl(je_zustand.min())} Bilder" if je_zustand.min() == je_zustand.max()
           else f"{ganzzahl(je_zustand.min())} bis {ganzzahl(je_zustand.max())} Bilder je Zustand"),
          abschnitt="sec:ergebnisse_datensatz", belege=("tab:datensatz",), datei=datei_bilder)
    s.add("Z1", "Aufnahmegruppen", "gesamt", int(je_gruppe.size), "Gruppen",
          f"{ganzzahl(je_gruppe.size)} Gruppen mit je {ganzzahl(je_gruppe.min())} Bildern",
          abschnitt="sec:ergebnisse_datensatz", belege=("tab:datensatz",), datei=datei_bilder)
    szenen = b[b.belegungszustand != "S000"].szene.nunique()
    s.add("Z1", "Szenen mit Objekten", "gesamt", int(szenen), "Szenen", f"{ganzzahl(szenen)} Szenen",
          abschnitt="sec:ergebnisse_datensatz", belege=("tab:datensatz",), datei=datei_bilder)
    for teil in ("Training", "Validierung", "Test"):
        s.add("Z1", "Szenengetrennte Teilmenge: Bilder", teil, int(sp.loc[teil, "bilder"]), "Bilder",
              f"{ganzzahl(sp.loc[teil, 'bilder'])} Bilder, {ganzzahl(sp.loc[teil, 'unabhaengige_einheiten'])} unabhängige Einheiten",
              abschnitt="sec:ergebnisse_datensatz", belege=("tab:datensatz",), datei=_datei("datensatz", k))
    mehrfach = int((b.groupby("szene").teilmenge.nunique() > 1).sum())
    s.add("Z1", "Szenen in mehr als einer Teilmenge", "Prüfung", mehrfach, "Szenen", f"{mehrfach} Szenen",
          abschnitt="sec:ergebnisse_datensatz", belege=("sec:methodik_aufteilung",), datei=datei_bilder)
    ver = b[b.verifikationsbild]
    s.add("Z1", "Verifikationsbilder für den ESP32-S3", "alle aus der Validierung" if ver.teilmenge.eq("Validierung").all()
          else "Teilmengen gemischt", int(len(ver)), "Bilder", f"{ganzzahl(len(ver))} Bilder",
          abschnitt="sec:ergebnisse_datensatz", belege=("tab:verifikationsbilder",), datei=datei_bilder)
    q = k.kontraste96
    em = k.kontraste96_em
    dk = _datei("kontraste", k)
    g96 = k.guete96
    for r in g96.itertuples():
        s.add("Z2", "Makro-F1-Wert (Mittel ± SD über fünf Seeds)", f"{r.bildquelle} · {r.verfahren}",
              float(r.makro_f1_mittel_prozent), "%",
              f"{zahl(r.makro_f1_mittel_prozent, 2)} ± {zahl(r.makro_f1_sd_pp, 2)} %",
              abschnitt="sec:ergebnisse_modelle", belege=("tab:testguete", "fig:guete"),
              datei=_datei("testguete", k))
    for r in q.itertuples():
        e = em[em.kontrast == r.kontrast].delta_pp
        kennzahl = {"Z2": "Makro-F1-Änderung durch die Bildquelle", "Z3": "Makro-F1-Änderung INT8 − FP32",
                    "Z4": "Makro-F1-Wechselwirkung (Differenz der Differenzen)",
                    "QAT/PTQ": "Makro-F1-Änderung QAT − PTQ"}[r.ziel]
        s.kontrast("Z3" if r.ziel == "QAT/PTQ" else r.ziel, kennzahl, r.kontrast, r, "sec:ergebnisse_quantisierung",
                   ("tab:kontraste", "fig:quantisierungseffekte"), dk, float(e.iloc[0]) if len(e) else None)
    kl = k.klassen_f1
    if {"klasse", "bildquelle", "verfahren"}.issubset(kl.columns):
        spalte = next(c for c in kl.columns if c.startswith("f1") and c.endswith("prozent"))
        for r in kl.itertuples():
            s.add("Z2", "F1-Wert je Objektart (Fehleranalyse)", f"{r.bildquelle} · {r.verfahren} · {r.klasse}",
                  float(getattr(r, spalte)), "%", abschnitt="sec:ergebnisse_modelle", belege=("tab:klassen_pr",),
                  datei=f"{O_WEITERE}/02_Klassifikationsguete/klassen_f1.csv")
    kr, kem = k.kreuzbetrieb["f1"], k.kreuzbetrieb["em"]
    dkr = _datei("kreuzbetrieb", k)
    for r in kr.itertuples():
        haupt = r.wechsel.startswith("8")
        name = (f"Kreuzbetrieb ({r.gruppe}) minus regulär" if haupt else f"ergänzend: Kreuzbetrieb ({r.gruppe}) minus regulär")
        e = kem[(kem.wechsel == r.wechsel) & (kem.verfahren == r.verfahren)].delta_pp
        s.kontrast("Z5", "Makro-F1-Änderung im " + name, r.verfahren, r, "sec:ergebnisse_kreuzbetrieb",
                   ("tab:kreuzbetrieb", "fig:kreuzbetrieb"), dkr, float(e.iloc[0]) if len(e) else None)
        s.add("Z5", "Gewinn durch eigenes Training auf der Zielbildquelle gegenüber Kreuzbetrieb (" + r.wechsel + ")",
              r.verfahren, float(r.eigenes_training_gewinn_pp), "pp",
              f"{zahl(r.eigenes_training_gewinn_pp, 2, True)} pp [{zahl(r.eigenes_training_ki95_unten_pp, 2, True)}; "
              f"{zahl(r.eigenes_training_ki95_oben_pp, 2, True)}]",
              ki95=(float(r.eigenes_training_ki95_unten_pp), float(r.eigenes_training_ki95_oben_pp)),
              einordnung=r.eigenes_training_einordnung, abschnitt="sec:ergebnisse_kreuzbetrieb",
              belege=("tab:kreuzbetrieb", "tab:kreuz_absolut"), datei=dkr)
    mc = k.kreuzbetrieb["mcu"]
    for r in mc.itertuples():
        s.add("Z5", "ESP32-S3: abweichende Entscheidungen zur PC-Referenz im Kreuzbetrieb", f"{r.modell} mit {r.bildquelle}",
              int(r.abweichende_entscheidungen), "von " + ganzzahl(r.aufrufe),
              f"{ganzzahl(r.abweichende_entscheidungen)} von {ganzzahl(r.aufrufe)} Aufrufen",
              abschnitt="sec:ergebnisse_kreuzbetrieb", belege=("tab:pc_mcu",),
              datei=f"{O_WEITERE}/04_Kreuzbetrieb/kreuzbetrieb_esp32s3_pruefung.csv")
    lz, spr, mq, ab = (k.ressourcen[x] for x in ("laufzeit", "speicher", "modell", "bit"))
    for r in lz.itertuples():
        kon = f"{r.bildquelle} · {r.verfahren}"
        for spalte, name in (("gesamt_median_ms", "Gesamtverarbeitungszeit (Median)"),
                             ("inferenz_median_ms", "Inferenzzeit (Median)"),
                             ("eingabe_median_ms", "Eingabebereitstellung (Median)")):
            s.add("Z6", name, kon, float(getattr(r, spalte)), "ms", zahl(getattr(r, spalte), 2) + " ms",
                  abschnitt="sec:ergebnisse_laufzeit", belege=("tab:laufzeit", "fig:laufzeit"), datei=_datei("laufzeit", k))
    for r in spr.itertuples():
        kon = f"{r.bildquelle} · {r.verfahren}"
        for spalte, name in (("modelldatei_bytes", "Modelldatei"), ("bildquellpuffer_bytes", "Bildquellpuffer"),
                             ("eingabetensor_bytes", "Eingabetensor"), ("arena_genutzt_bytes", "Tensor-Arena genutzt"),
                             ("arena_reserviert_bytes", "Tensor-Arena reserviert"),
                             ("heap_spitze_psram_bytes", "Heap-Spitze PSRAM"),
                             ("heap_spitze_intern_bytes", "Heap-Spitze intern")):
            s.add("Z6", name, kon, int(getattr(r, spalte)), "Byte", ganzzahl(getattr(r, spalte)) + " Byte",
                  abschnitt="sec:ergebnisse_speicher", belege=("tab:speicher", "fig:speicher"), datei=_datei("speicher", k))
    for r in mq.itertuples():
        kon = f"{r.bildquelle} · {r.verfahren}"
        s.add("Z6", "Beschleunigung der Gesamtzeit INT8 gegenüber FP32", kon, float(r.beschleunigung_gesamt_faktor), "Faktor",
              zahl(r.beschleunigung_gesamt_faktor, 2) + "-fach", abschnitt="sec:ergebnisse_laufzeit", belege=("tab:laufzeit",),
              datei=f"{O_WEITERE}/05_Ressourcen_ESP32S3/aenderung_int8_gegenueber_fp32.csv")
        s.add("Z6", "Modelldatei INT8 in Prozent von FP32", kon, float(r.modelldatei_anteil_prozent), "%",
              abschnitt="sec:ergebnisse_speicher", belege=("tab:speicher",),
              datei=f"{O_WEITERE}/05_Ressourcen_ESP32S3/aenderung_int8_gegenueber_fp32.csv")
        s.add("Z6", "Tensor-Arena INT8 in Prozent von FP32", kon, float(r.arena_anteil_prozent), "%",
              abschnitt="sec:ergebnisse_speicher", belege=("tab:speicher",),
              datei=f"{O_WEITERE}/05_Ressourcen_ESP32S3/aenderung_int8_gegenueber_fp32.csv")
    for r in ab.itertuples():
        s.add("Z6", f"Änderung Gesamtzeit {r.vergleich}", r.verfahren, float(r.delta_gesamt_ms), "ms",
              zahl(r.delta_gesamt_ms, 3, True) + " ms", abschnitt="sec:ergebnisse_laufzeit", belege=("tab:laufzeit",),
              datei=f"{O_WEITERE}/05_Ressourcen_ESP32S3/aenderung_bildquelle.csv")
        s.add("Z6", f"Änderung Eingabebereitstellung {r.vergleich}", r.verfahren, float(r.delta_eingabe_ms), "ms",
              zahl(r.delta_eingabe_ms, 3, True) + " ms", abschnitt="sec:ergebnisse_laufzeit", belege=("tab:laufzeit",),
              datei=f"{O_WEITERE}/05_Ressourcen_ESP32S3/aenderung_bildquelle.csv")
        s.add("Z6", f"Änderung Bildquellpuffer {r.vergleich}", r.verfahren, int(r.delta_bildquellpuffer_bytes), "Byte",
              ganzzahl(r.delta_bildquellpuffer_bytes) + " Byte", abschnitt="sec:ergebnisse_speicher", belege=("tab:speicher",),
              datei=f"{O_WEITERE}/05_Ressourcen_ESP32S3/aenderung_bildquelle.csv")
    qz = k.quantisierung_zeit["zeiten"]
    for r in qz.itertuples():
        s.add("Z6", "Rechenzeit der Grauwertquantisierung je Kamerabild (Median)",
              f"{r.bildquelle} {r.ausfuehrung}, {r.aufloesung} × {r.aufloesung}, Ziel {r.zielspeicher}", float(r.median_us), "µs",
              abschnitt="sec:ergebnisse_laufzeit", belege=("tab:rechenzeit_quantisierung",), datei=_datei("rechenzeit_quantisierung", k))
    pc = pd.read_csv(k.out / O_WEITERE / "05_Ressourcen_ESP32S3" / "pc_mcu_abgleich.csv")
    for r in pc.itertuples():
        s.add("Z6", "ESP32-S3: abweichende Entscheidungen zur PC-Referenz", f"{r.bildquelle} · {r.verfahren}",
              int(r.abweichende_entscheidungen), "", f"{ganzzahl(r.abweichende_entscheidungen)}",
              abschnitt="sec:ergebnisse_laufzeit", belege=("tab:pc_mcu",),
              datei=f"{O_WEITERE}/05_Ressourcen_ESP32S3/pc_mcu_abgleich.csv")
    sram = getattr(k, "sram", None)
    if sram is not None:
        for r in sram.itertuples():
            s.add("Z6", "ergänzend: Verkürzung der Gesamtzeit mit Arena im internen SRAM", r.konfiguration,
                  float(r.verkuerzung_gesamt_prozent), "%", abschnitt="sec:ergebnisse_robustheit",
                  belege=("tab:sram_psram",), datei=_datei("sram_psram", k))
    dt = getattr(k, "dauertest", None)
    if dt is not None:
        for r in dt.itertuples():
            s.add("Z6", "Inferenz-Dauertest 30 min, Fehlerereignisse", f"{r.konfiguration} ({r.aufloesung} × {r.aufloesung}, {r.arena_ort})",
                  int(r.fehlerereignisse), "", f"{ganzzahl(r.fehlerereignisse)} Fehler in {ganzzahl(r.zyklen)} Zyklen",
                  abschnitt="sec:zusatz_dauertest", belege=("tab:dauertests",),
                  datei=f"{O_WEITERE}/07_Zusatzversuche/04_Dauertest/dauertest.csv")
    kt = getattr(k, "kameratest", None)
    if kt is not None:
        datei_kt = f"{O_WEITERE}/07_Zusatzversuche/07_Kamera_Dauertest/kameratest_zusammenfassung.csv"
        zt = k.kameratest_zeiten
        for r in kt.itertuples():
            fehler = int(r.kamerafehler + r.crc_fehler + r.zyklusluecken + r.neustart_oder_panic + r.registerabweichungen
                         + r.heap_integritaet_fehler)
            s.add("Z6", "Kamera-Dauertest 30 min, Fehler und Neustarts", f"{r.konfiguration}, {r.rolle} ({r.lauf})", fehler, "",
                  f"{ganzzahl(fehler)} Fehler in {ganzzahl(r.zyklen)} Zyklen, Entscheidungen zu {zahl(r.anteil_wie_erwartet_prozent, 2)} % "
                  "wie Zustand der Szene", abschnitt="sec:zusatz_dauertest", belege=("tab:dauertests", "tab:kameratest_entscheidungen"),
                  datei=datei_kt)
            if r.rolle != "Hauptlauf":
                continue
            for spalte, text in (("preprocess_us", "Zuschnitt und Lanczos-Verkleinerung"), ("input_us", "Befüllen des Eingabetensors"),
                                 ("invoke_us", "Inferenz"), ("verarbeitung_us", "Verarbeitung eines Bildes")):
                m = float(zt[(zt.variante == r.variante) & (zt.messgroesse == spalte)].median_ms.iloc[0])
                s.add("Z6", f"Kamera-Dauertest, {text} (Median)", r.konfiguration, m, "ms",
                      abschnitt="sec:zusatz_dauertest", belege=("tab:kameratest_zeiten",),
                      datei=f"{O_WEITERE}/07_Zusatzversuche/07_Kamera_Dauertest/kameratest_zeiten.csv")
    for r in k.pareto.itertuples():
        text = ("dominiert von " + r.strikt_dominiert_von) if bool(r.strikt_dominiert) else "nicht dominiert"
        s.add("Z7", "Strikte Pareto-Prüfung über fünf Zielgrößen", r.konfiguration, bool(r.strikt_dominiert), "", text,
              abschnitt="sec:ergebnisse_speicher", belege=("tab:systemvergleich",), datei=_datei("systemvergleich", k))
        s.add("Z7", "Test-Makro-F1-Wert des Messseeds", r.konfiguration, float(r.makro_f1_prozent), "%",
              abschnitt="sec:ergebnisse_speicher", belege=("tab:systemvergleich",), datei=_datei("systemvergleich", k))
        text = ("dominiert von " + r.toleranz_dominiert_von) if bool(r.toleranz_dominiert) else "nicht dominiert"
        tol = f"{float(k.konfig['pareto_toleranzen']['ressourcen_relativ_prozent']):g}".replace(".", ",")
        s.add("Z7", f"ergänzend: Pareto-Prüfung mit {tol} % Toleranz bei den Ressourcen", r.konfiguration,
              bool(r.toleranz_dominiert), "", text, abschnitt="sec:ergebnisse_speicher", belege=("tab:systemvergleich",),
              datei=f"{O_WEITERE}/06_Systembewertung/pareto_auswertung.csv")
    fd = k.fehlerdiffusion["kontraste"]
    for r in fd.itertuples():
        anzeige = f"{zahl(r.delta_pp, 2, True)} pp [{zahl(r.ki95_unten_pp, 2, True)}; {zahl(r.ki95_oben_pp, 2, True)}]"
        s.add("Zusatz", f"Fehlerdiffusion, Makro-F1: {r.gruppe}", r.verfahren, float(r.delta_pp),
              "pp", anzeige, (float(r.ki90_unten_pp), float(r.ki90_oben_pp)), (float(r.ki95_unten_pp), float(r.ki95_oben_pp)),
              r.einordnung, "sec:ergebnisse_robustheit", ("tab:fehlerdiffusion",), _datei("fehlerdiffusion", k))
    vg = k.aufloesung["vergleich"]
    for r in vg.itertuples():
        anzeige = f"{zahl(r.delta_pp, 2, True)} pp [{zahl(r.ki95_unten_pp, 2, True)}; {zahl(r.ki95_oben_pp, 2, True)}]"
        s.add("Zusatz", "128 × 128 minus 96 × 96 Pixel: Makro-F1", f"{r.bildquelle} · {r.verfahren}", float(r.delta_pp),
              "pp", anzeige, (float(r.ki90_unten_pp), float(r.ki90_oben_pp)), (float(r.ki95_unten_pp), float(r.ki95_oben_pp)),
              r.einordnung, "sec:ergebnisse_robustheit", ("tab:aufloesung_guete",), _datei("aufloesung_guete", k))
    pz = k.perzentil["vergleich"]
    for r in pz.itertuples():
        s.add("Z1", "Vorversuch Wertebereich und Kennlinie: RMSE der Netzeingabe", r.intervall,
              float(r.rmse_netzeingabe_grauwerte), "Grauwerte", abschnitt="sec:ergebnisse_vorversuch",
              belege=("tab:perzentil",), datei=_datei("perzentil", k))
    fest = pz.set_index("intervall")
    v, a = fest.loc["fest 0–255, Rundung (R)"], fest.loc["fest 0–255, Abschneiden (A)"]
    s.add("Z1", "Abschneiden statt Rundung: Pixel mit anderem Code", "fest 0–255",
          float(a.anderer_code_als_rundung_prozent), "%", abschnitt="sec:ergebnisse_vorversuch",
          belege=("tab:perzentil",), datei=_datei("perzentil", k))
    s.add("Z1", "Pixel genau bei 0 oder 255", "fest 0–255", float(v.pixel_bei_0_oder_255_prozent), "%",
          abschnitt="sec:ergebnisse_vorversuch", belege=("tab:perzentil",), datei=_datei("perzentil", k))
    for r in k.ptq_diagnose["vergleich"].itertuples():
        s.add("Zusatz", "PTQ-Diagnose (Validierung, ein Seed): Makro-F1", f"{r.bildquelle} · {r.export}", float(r.makro_f1_prozent),
              "%", abschnitt="sec:ergebnisse_quantisierung", belege=("tab:ptq_diagnose",), datei=_datei("ptq_diagnose", k))
    return pd.DataFrame(s.zeilen, columns=SPALTEN)

def run(k, wurzel: Path):
    df = sammeln(k, k.nummern)
    schreibe_csv(df, k.out / DATEI_CSV)
    k.reg.add(".", DATEI_CSV, "Kennzahlen",
              "Alle Kennzahlen, mit denen die Arbeit Z1 bis Z7 belegt und FF1 und FF2 beantwortet, je Zeile mit "
              "Abschnitt und Beleg in der Vorschau (Nummern beim Lauf gezählt), LaTeX-Label für die Arbeit und Quelldatei im Ergebnisordner")
    k.kennzahlen = df
    try:
        import openpyxl  # noqa: F401
    except ImportError:
        return
    with pd.ExcelWriter(k.out / DATEI_XLSX, engine="openpyxl") as w:
        uebersicht = pd.DataFrame([{"Blatt": z, "Forschungsfrage": ff, "Ziel": t,
                                    "Kennzahlen": int((df.ziel == z).sum())} for z, (ff, t) in ZIELE.items()])
        uebersicht.to_excel(w, sheet_name="Inhalt", index=False)
        df.to_excel(w, sheet_name="Alle", index=False)
        for z in ZIELE:
            df[df.ziel == z].to_excel(w, sheet_name=z, index=False)
        for blatt in w.book.worksheets:
            blatt.freeze_panes = "A2"
            for spalte in blatt.columns:
                breite = max(len(str(c.value)) if c.value is not None else 0 for c in spalte[:80])
                blatt.column_dimensions[spalte[0].column_letter].width = min(max(8, breite + 2), 70)
            for zeile in blatt.iter_rows(min_row=2):
                for c in zeile:
                    if isinstance(c.value, float):
                        c.number_format = "0.000"
    k.reg.add(".", DATEI_XLSX, "Kennzahlen", "Dieselben Kennzahlen als Excel-Datei mit einem Blatt je Ziel")