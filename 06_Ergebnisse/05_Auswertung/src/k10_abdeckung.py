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
#   06_Ergebnisse/05_Auswertung/src/k10_abdeckung.py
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
import numpy as np
import pandas as pd
from .basis import O_DATEN, O_PRUEF, O_ROH, O_WEITERE, VARIANTEN, fail, schreibe_csv

DATEI = "Abdeckung_Ziele_und_Forschungsfragen.csv"
ZIELE_FF = {"Z1": "Grundlage für FF1 und FF2", "Z2": "FF1", "Z3": "FF1", "Z4": "FF1", "Z5": "FF2", "Z6": "FF1",
            "Z7": "FF1", "Zusatz": "ergänzend"}
FORSCHUNGSFRAGEN = {"FF1": ["Z2", "Z3", "Z4", "Z6", "Z7"], "FF2": ["Z5"]}

def _endlich(df, spalten):
    werte = df[list(spalten)].to_numpy(dtype=float)
    return bool(len(df)) and bool(np.isfinite(werte).all())

def _kontrast(df, ziel, n, em=None, nur_em=False):
    t = df[df.ziel == ziel]
    sp = ["delta_pp", "ki90_unten_pp", "ki90_oben_pp", "ki95_unten_pp", "ki95_oben_pp"]
    ok_f1 = len(t) == n and _endlich(t, sp) and t.einordnung.notna().all()
    if nur_em:
        e = em[em.ziel == ziel]
        return len(e) == n and _endlich(e, ["delta_pp", "sd_seeds_pp"]), \
            f"{len(e)} von {n} Exact-Match-Kontrasten mit Mittel und SD über fünf Seeds"
    ok = ok_f1
    text = f"{len(t)} von {n} Makro-F1-Kontrasten mit 90-/95-%-Intervall und Einordnung"
    if em is not None:
        e = em[em.ziel == ziel]
        ok = ok and len(e) == n and _endlich(e, ["delta_pp", "sd_seeds_pp"])
        text += f", {len(e)} Exact-Match-Kontraste"
    return ok, text

def anforderungen(k):
    """Liste der Anforderungen je Ziel: (Ziel, Anforderung aus der Zielsetzung, Prüffunktion, Belege, Dateien)."""
    b = k.bildliste
    sp = k.daten["split"]
    mcu = k.mcu_messungen
    m96 = mcu[mcu.aufloesung == 96]
    haupt = m96[m96.rolle == "Hauptmessung"]
    kreuz_mcu_df = m96[m96.rolle == "Kreuzbetrieb"]
    sram = m96[m96.rolle == "SRAM-Zusatz"]
    g = k.guete_je_seed
    g96t = g[(g.aufloesung == 96) & (g.split == "test")]
    kb = k.kreuzbetrieb
    rs = k.ressourcen
    d_daten = lambda name: f"{O_DATEN}/{name}"  # noqa: E731
    w = lambda pfad: f"{O_WEITERE}/{pfad}"  # noqa: E731

    def szenen_getrennt():
        je_szene = sp.groupby("scene_id").split.nunique()
        return bool((je_szene == 1).all()), f"{len(je_szene)} Szenen bzw. Gruppen, jede in genau einer Teilmenge"

    def puffer():
        p8 = set(haupt[haupt.bildquelle == "8 Bit"].source_buffer_bytes)
        p4 = set(haupt[haupt.bildquelle.isin(["4 Bit R", "4 Bit A"])].source_buffer_bytes)
        n4 = haupt.bildquelle.isin(["4 Bit R", "4 Bit A"]).sum()
        return p8 == {96 * 96} and p4 == {96 * 96 // 2} and n4 == 6, \
            f"Bildquellpuffer 8 Bit: {', '.join(str(int(x)) for x in sorted(p8))} Byte, 4 Bit R und A: {', '.join(str(int(x)) for x in sorted(p4))} Byte"

    def zeiten():
        sp_ = ["eingabe_median_ms", "inferenz_median_ms", "gesamt_median_ms"]
        return len(haupt) == 9 and _endlich(haupt, sp_), f"{len(haupt)} von 9 Konfigurationen, je {', '.join(str(int(x)) for x in sorted(set(haupt.n_aufrufe)))} Aufrufe"

    def speicher():
        sp_ = ["model_bytes", "source_buffer_bytes", "input_tensor_bytes", "arena_used_bytes", "arena_reserved_bytes",
               "internal_peak_used", "psram_peak_used"]
        return len(haupt) == 9 and _endlich(haupt, sp_), f"{len(haupt)} von 9 Konfigurationen, 7 Speichergrößen"

    def klassen():
        kf = k.klassen_f1
        return len(kf) == 27 and _endlich(kf, ["f1_mittel_prozent"]), f"{len(kf)} von 27 Werten (9 Konfigurationen × 3 Objektarten)"

    def groesse_zustand():
        g, z = k.guete_groesse["groesse"], k.guete_groesse["zustand_groesse"]
        g96 = g[(g.aufloesung == 96) & g.eingabe_schluessel.isin(["8bit", "4bit_round", "4bit_cut"])]
        ok = (len(g96) == 45 and len(z) == 29 * 9 and _endlich(g96, ["exact_match_mittel_prozent"])
              and _endlich(z, ["exact_match_mittel_prozent"]) and int(z.bilder.sum()) == 9 * 480)
        return ok, f"{len(g96) // 9} Nenngrößen bzw. ohne Objekte, {len(z) // 9} Kombinationen aus Zustand und Nenngröße, je 9 Konfigurationen"

    def seeds_test():
        n = g96t[(g96t.betrieb == "regulär") & g96t.eingabe_schluessel.isin(["8bit", "4bit_round", "4bit_cut"])].groupby(["eingabe_schluessel", "verfahren"]).seed.nunique()
        return len(n) == 9 and bool((n == 5).all()), f"{len(n)} Konfigurationen, je {', '.join(str(int(x)) for x in sorted(set(n)))} Seeds"

    def kreuz(richtung):
        f = kb["f1"][kb["f1"].richtung == richtung]
        e = kb["em"][kb["em"].wechsel.isin(f.wechsel)]
        ok = len(f) == 6 and len(e) == 6 and _endlich(f, ["delta_pp", "ki90_unten_pp", "ki90_oben_pp", "ki95_unten_pp",
                                                           "ki95_oben_pp", "eigenes_training_gewinn_pp"]) and _endlich(e, ["delta_pp"])
        return ok, f"{len(f)} von 6 Fällen (zwei 4-Bit-Kennlinien × drei Verfahren; Makro-F1 mit Intervallen, Exact Match, Gewinn durch eigenes Training)"

    def kreuz_mcu():
        m = kb["mcu"]
        return len(kreuz_mcu_df) == 12 and len(m) == 12 and _endlich(m, ["aufrufe", "abweichende_entscheidungen"]), \
            f"{len(m)} von 12 Fällen mit unveränderter Modelldatei, je {', '.join(str(int(x)) for x in sorted(set(kreuz_mcu_df.n_aufrufe)))} Aufrufe"

    def sram_check():
        return len(sram) == 6 and _endlich(k.sram, ["gesamtzeit_psram_ms", "gesamtzeit_sram_ms"]), \
            f"{len(sram)} von 6 INT8-Konfigurationen mit Arena im internen SRAM"

    def bit_aenderung():
        a = rs["bit"]
        return len(a) == 9 and _endlich(a, ["delta_bildquellpuffer_bytes", "delta_arena_bytes", "delta_gesamt_ms"]), \
            f"{len(a)} von 9 Vergleichen (R − 8, A − 8, A − R je Verfahren; Speicher und Zeit)"

    def dauertest():
        d = k.dauertest
        ok = len(d) == 9 and _endlich(d, ["dauer_s", "zyklen", "fehlerereignisse", "bootvorgaenge"]) and float(d.dauer_s.min()) >= 1800
        return ok, f"{len(d)} von 9 Läufen (drei QAT-Konfigurationen mit Arena im PSRAM und SRAM sowie bei 128 × 128)"

    def kameratest():
        d = k.kameratest
        h = d[d.rolle == "Hauptlauf"]
        ok = (len(h) == 9 and float(h.dauer_s.min()) >= 1800 and
              _endlich(h, ["zyklen", "kamerafehler", "intern_spitze_bytes", "psram_spitze_bytes", "invoke_kamera_median_ms"]))
        return ok, f"Hauptlauf mit {len(h)} von 9 Konfigurationen, {len(d) - len(h)} Wiederholungsläufe"

    def pareto():
        p = k.pareto
        sp_ = ["makro_f1_prozent", "gesamtzeit_ms", "arena_bytes", "modelldatei_bytes", "bildquellpuffer_bytes"]
        return len(p) == 9 and _endlich(p, sp_) and p.strikt_dominiert.notna().all(), \
            f"{len(p)} von 9 Konfigurationen, 5 Zielgrößen, Dominanz streng und mit Toleranz"

    def pareto_seeds():
        p = k.pareto
        return len(p) == 9 and _endlich(p, ["makro_f1_fuenf_seeds_mittel", "makro_f1_fuenf_seeds_min", "makro_f1_fuenf_seeds_max"]), \
            "Mittel, Minimum und Maximum über fünf Seeds je Konfiguration"

    def perzentil():
        v = k.perzentil["vergleich"]
        return len(v) == 5 and _endlich(v, ["rmse_rueckabbildung_grauwerte", "genutzte_stufen_mittel"]), \
            f"{len(v)} Wertebereiche bzw. Kennlinien einschließlich Abschneiden"

    def rechenzeit_4bit():
        r = k.quantisierung_zeit["zeiten"]
        return len(r) == 20 and _endlich(r, ["median_us"]) and int(r.abweichende_pixel.sum()) == 0, \
            f"{len(r)} Messreihen (5 Vorschriften × 2 Auflösungen × 2 Zielspeicher), je {int(r.kamerabilder.min())} Kamerabilder"

    def aufloesung():
        a = k.aufloesung
        ok = len(a["guete128"]) == 9 and len(a["ressourcen"]) == 9 and _endlich(a["vergleich"], ["delta_pp"])
        return ok, f"{len(a['guete128'])} Konfigurationen bei 128 × 128, {len(a['vergleich'])} Vergleiche"

    def diffusion():
        f = k.fehlerdiffusion["kontraste"]
        return len(f) == 9 and _endlich(f, ["delta_pp", "ki95_unten_pp", "ki95_oben_pp"]), f"{len(f)} Kontraste"

    pz = lambda name: w(f"07_Zusatzversuche/{name}")  # noqa: E731
    t = lambda nr, name: d_daten(f"Tabelle_{nr}_{name}.csv")  # noqa: E731
    return [
        ("Z1", "2400 Originalaufnahmen aus acht Belegungszuständen mit je 300 Bildern",
         lambda: (len(b) == 2400 and set(b.belegungszustand.value_counts()) == {300},
                  f"{len(b)} Bilder, {b.belegungszustand.nunique()} Zustände"),
         ("tab:datensatz",), [f"{O_ROH}/01_Bildliste_und_Aufteilung.csv"]),
        ("Z1", "480 Aufnahmegruppen mit je fünf Bildern",
         lambda: (b.aufnahmegruppe.nunique() == 480 and set(b.groupby("aufnahmegruppe").size()) == {5},
                  f"{b.aufnahmegruppe.nunique()} Gruppen"),
         ("tab:datensatz",), [f"{O_ROH}/01_Bildliste_und_Aufteilung.csv"]),
        ("Z1", "Kamerawinkel, Drehtellerstellungen und Beleuchtungsprofile nach Aufnahmeplan variiert",
         lambda: (b.kamerawinkel_grad.nunique() == 3 and b.lichtprofil.nunique() == 5
                  and k.daten["aufnahmeplan"].turntable_id.nunique() == 5,
                  f"{b.kamerawinkel_grad.nunique()} Winkel, {k.daten['aufnahmeplan'].turntable_id.nunique()} Drehtellerstellungen, "
                  f"{b.lichtprofil.nunique()} Lichtprofile"),
         ("tab:kamerakonfiguration",), [f"{O_ROH}/01_Bildliste_und_Aufteilung.csv"]),
        ("Z1", "8-Bit-Bildquelle und bitgepackte 4-Bit-Bildquellen durch Rundung und Abschneiden mit 96 × 96 Pixeln", puffer,
         ("tab:speicher",), [t("04_09", "speicher")]),
        ("Z1", "Beide 4-Bit-Kennlinien im Vorversuch charakterisiert (Stufen, Quantisierungsfehler, abweichende Codes)", perzentil,
         ("tab:perzentil",), [t("04_02", "perzentil")]),
        ("Z1", "Aufteilung nach Anordnungen getrennt (keine Szene in mehreren Teilmengen)", szenen_getrennt,
         ("tab:datensatz", "tab:zustand_groesse"), [t("04_01", "datensatz"), t("A_01", "zustand_groesse")]),
        ("Z2", "Gepaarte Makro-F1-Unterschiede 4 Bit R − 8 Bit, 4 Bit A − 8 Bit und A − R für FP32, PTQ und QAT mit Unsicherheitsintervallen",
         lambda: _kontrast(k.kontraste96, "Z2", 9), ("tab:kontraste", "fig:quantisierungseffekte"), [t("04_05", "kontraste")]),
        ("Z2", "Exact-Match-Unterschiede der Bildquellen (deskriptiv über Seeds)",
         lambda: _kontrast(k.kontraste96, "Z2", 9, k.kontraste96_em, nur_em=True), ("tab:kontraste",),
         [w("03_Quantisierungseffekte/kontraste_exact_match.csv")]),
        ("Z2", "Klassenbezogene F1-Werte für die Fehleranalyse", klassen, ("tab:klassen_pr",),
         [w("02_Klassifikationsguete/klassen_f1.csv")]),
        ("Z2", "Exact-Match-Rate je Nenngröße und je Belegungszustand und Nenngröße für die Fehleranalyse", groesse_zustand,
         ("tab:nenngroesse", "tab:zustand_nenngroesse"),
         [w("02_Klassifikationsguete/exact_match_je_nenngroesse.csv"),
          w("02_Klassifikationsguete/exact_match_je_zustand_und_nenngroesse.csv")]),
        ("Z3", "PTQ − FP32 und QAT − FP32 getrennt für die drei Bildquellen (Makro-F1 und Exact Match)",
         lambda: _kontrast(k.kontraste96, "Z3", 6, k.kontraste96_em), ("tab:kontraste", "fig:quantisierungseffekte"),
         [t("04_05", "kontraste")]),
        ("Z3", "QAT − PTQ je Bildquelle",
         lambda: _kontrast(k.kontraste96, "QAT/PTQ", 3, k.kontraste96_em), ("tab:kontraste",), [t("04_05", "kontraste")]),
        ("Z4", "Interaktionskontraste (Differenz der Differenzen) für PTQ und QAT, je 4-Bit-Kennlinie und für A gegenüber R",
         lambda: _kontrast(k.kontraste96, "Z4", 6, k.kontraste96_em), ("tab:kontraste", "fig:quantisierungseffekte"),
         [t("04_05", "kontraste")]),
        ("Z2–Z5", "Fünf Trainingsseeds je Konfiguration auf den Testdaten", seeds_test, ("tab:testguete",),
         [f"{O_ROH}/03_Guete_je_Seed.csv"]),
        ("Z5", "8-Bit-Artefakte mit 4-Bit-Eingaben (R und A): Änderung von Makro-F1 und Exact Match gegenüber dem regulären Betrieb",
         lambda: kreuz("8→4"), ("tab:kreuzbetrieb", "fig:kreuzbetrieb"), [t("04_06", "kreuzbetrieb")]),
        ("Z5", "Ergänzend: 4-Bit-Artefakte (R und A) mit 8-Bit-Eingaben", lambda: kreuz("4→8"),
         ("tab:kreuzbetrieb", "tab:kreuz_absolut"), [t("04_06", "kreuzbetrieb")]),
        ("Z5", "Technische Prüfung aller Kreuzbetriebsfälle auf dem ESP32-S3 mit festen Verifikationsbildern", kreuz_mcu,
         ("tab:pc_mcu",), [w("04_Kreuzbetrieb/kreuzbetrieb_esp32s3_pruefung.csv")]),
        ("Z6", "Ausführbarkeit und Laufzeit aller neun Hauptkonfigurationen (Eingabe einschließlich Entpacken, Inferenz, Gesamtzeit)",
         zeiten, ("tab:laufzeit", "fig:laufzeit"), [t("04_07", "laufzeit")]),
        ("Z6", "Rechenzeit der Grauwertquantisierung auf dem ESP32-S3 (8 Bit, R, A; direkt und gepackt)", rechenzeit_4bit,
         ("tab:rechenzeit_quantisierung",), [t("04_08", "rechenzeit_quantisierung")]),
        ("Z6", "Modelldatei, Bildquellpuffer, Eingabetensor, Arena genutzt und reserviert, Heap-Spitzen SRAM und PSRAM",
         speicher, ("tab:speicher", "fig:speicher"), [t("04_09", "speicher")]),
        ("Z6", "Änderung von Speicher und Laufzeit durch die 4-Bit-Bildquellen je Verfahren", bit_aenderung, ("tab:speicher", "tab:laufzeit"),
         [w("05_Ressourcen_ESP32S3/aenderung_bildquelle.csv")]),
        ("Z6", "Sechs INT8-Konfigurationen mit Arena im internen SRAM und Laufzeitunterschied zu PSRAM", sram_check,
         ("tab:sram_psram",), [t("04_14", "sram_psram")]),
        ("Z6", "30-minütige Inferenz-Dauertests der drei QAT-Konfigurationen mit protokollierten Fehlern und Neustarts", dauertest,
         ("tab:dauertests",), [pz("04_Dauertest/dauertest.csv")]),
        ("Z6", "30-minütige Kamera-Dauertests der drei QAT-Konfigurationen mit Bildaufnahme, Vorverarbeitung und Inferenz",
         kameratest, ("tab:kameratest_zeiten", "tab:kameratest", "tab:kameratest_entscheidungen"),
         [pz("07_Kamera_Dauertest/kameratest_zusammenfassung.csv"), pz("07_Kamera_Dauertest/kameratest_zeiten.csv")]),
        ("Z7", "Fünf Zielgrößen je Konfiguration und Dominanzprüfung für den Messseed", pareto, ("tab:systemvergleich",),
         [t("04_10", "systemvergleich")]),
        ("Z7", "Unterschiede über die fünf Trainingsläufe getrennt ausgewiesen", pareto_seeds, ("tab:systemvergleich", "tab:testguete"),
         [w("06_Systembewertung/pareto_auswertung.csv")]),
        ("Zusatz", "Höhere Auflösung 128 × 128 (Güte und Ressourcen)", aufloesung, ("tab:aufloesung_guete", "tab:aufloesung_ressourcen"),
         [t("04_11", "aufloesung_guete"), t("04_12", "aufloesung_ressourcen")]),
        ("Zusatz", "Fehlerdiffusion vor beiden 4-Bit-Kennlinien", diffusion, ("tab:fehlerdiffusion",),
         [t("04_13", "fehlerdiffusion")]),
    ]

def run(k):
    nummern = k.nummern

    def beleg(labels):
        art = {"sec": "Abschnitt", "fig": "Abbildung", "tab": "Tabelle"}
        return ", ".join(f"{art[l.split(':')[0]]} {nummern[l]}" if l in nummern else l for l in labels)

    zeilen = []
    for ziel, text, pruef, labels, dateien in anforderungen(k):
        try:
            ok, detail = pruef()
        except Exception as e:  # fehlende Spalte oder leere Tabelle gilt als nicht abgedeckt
            ok, detail = False, f"nicht auswertbar: {type(e).__name__}: {e}"
        fehlend = [d for d in dateien if not (k.out / d).is_file()]
        if fehlend:
            ok, detail = False, f"{detail}; Datei fehlt: {', '.join(fehlend)}"
        zeilen.append({"ziel": ziel, "forschungsfrage": ZIELE_FF.get(ziel, "FF1, FF2"), "anforderung": text,
                       "vollstaendig": bool(ok), "umfang": detail, "beleg_vorschau": beleg(labels),
                       "latex_labels": ", ".join(labels),
                       "dateien": ", ".join(dateien)})
    df = pd.DataFrame(zeilen)
    for ff, ziele in FORSCHUNGSFRAGEN.items():
        t = df[df.ziel.isin(ziele) | df.ziel.str.startswith("Z2–")]
        zeilen.append({"ziel": ff, "forschungsfrage": ff, "anforderung": f"alle Anforderungen von {', '.join(ziele)}",
                       "vollstaendig": bool(t.vollstaendig.all()), "umfang": f"{int(t.vollstaendig.sum())} von {len(t)} Anforderungen",
                       "beleg_vorschau": "", "latex_labels": "", "dateien": ""})
    df = pd.DataFrame(zeilen)
    schreibe_csv(df, k.ordner(O_PRUEF) / DATEI)
    k.reg.add(O_PRUEF, DATEI, "Abdeckung", "Je Anforderung aus der Zielsetzung: Umfang der vorhandenen Daten, Fundstelle in "
              "der Arbeit und Datei im Ergebnisordner")
    k.abdeckung = df
    pr = k.pruefungen
    neu = [{"nr": len(pr) + i + 1, "bereich": "Abdeckung", "pruefung": f"{r.ziel}: {r.anforderung}",
            "ergebnis": "bestanden" if r.vollstaendig else "FEHLER", "detail": r.umfang}
           for i, r in enumerate(df[df.ziel.str.startswith("Z")].itertuples())]
    k.pruefungen = pd.concat([pr, pd.DataFrame(neu)], ignore_index=True)
    schreibe_csv(k.pruefungen, k.ordner(O_PRUEF) / "pruefungen.csv")
    if not df.vollstaendig.all():
        fail("Für folgende Anforderungen fehlen Daten:\n" + df[~df.vollstaendig].to_string(index=False))
    return df

__all__ = ["run", "anforderungen", "VARIANTEN"]