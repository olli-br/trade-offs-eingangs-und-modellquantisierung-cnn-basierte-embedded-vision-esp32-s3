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
#   06_Ergebnisse/05_Auswertung/src/tabellen.py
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
from .basis import EINGAENGE, EINGANG_DE, VERFAHREN, anzeige, chiprevision, ganzzahl, pruefe, zahl
from .latexhilfe import ABSTAND, Ausgabe, ganz, ki, kopf, num, num_pm, tabelle, tex

KURZ = {"relevanter Unterschied": "relevant", "nachweisbar, Relevanz offen": "nachweisbar",
        "nachweisbar, kleiner als Relevanzschwelle": "nachweisbar",
        "praktisch äquivalent": "äquivalent", "nicht entscheidbar": "unentschieden"}

ZAHLWORT = {1: "eine", 2: "zwei", 3: "drei", 4: "vier", 5: "fünf", 6: "sechs", 7: "sieben", 8: "acht", 9: "neun",
            10: "zehn", 11: "elf", 12: "zwölf"}

def zahlwort(n) -> str:
    """Kleine Anzahlen als Wort (wie im Fließtext der Arbeit), größere als Zahl."""
    n = int(n)
    return ZAHLWORT.get(n, rf"\num{{{n}}}")

def _eindeutig(werte) -> int:
    """Wert, der in allen Zeilen gleich sein muss (sonst Abbruch)."""
    w = sorted({int(x) for x in werte})
    pruefe(len(w) == 1, f"Wert in der Tabelle nicht einheitlich: {w}")
    return w[0]

def _aufrufe(k, groesse=96) -> int:
    """Aufrufe je Messkonfiguration auf dem ESP32-S3 aus run.json (Verifikationsbilder mal Messrunden)."""
    run = k.daten["mcu"][groesse]["run"]
    return int(run["verification_images"]) * int(run["measurement_rounds"])

def _quellpuffer(k, groesse, variante) -> int:
    return int(k.daten["mcu"][groesse]["haupt"].set_index("variant").loc[variante, "source_buffer_bytes"])

def _pixelfaktor(k) -> float:
    a, b = k.daten["mcu"][96]["run"]["resolution"], k.daten["mcu"][128]["run"]["resolution"]
    return (int(b[0]) * int(b[1])) / (int(a[0]) * int(a[1]))

def einordnung_text(k) -> str:
    """Einordnungsregel für Bildunterschriften, Relevanzschwelle aus den Daten (k.schwelle)."""
    d = rf"$\pm$\num{{{k.schwelle:g}}}~Prozentpunkt"
    return (r"Einordnung: \emph{relevant}, wenn das 95-\%-Intervall die Null ausschließt und das 90-\%-Intervall "
            rf"vollständig jenseits von {d} liegt, \emph{{nachweisbar}}, wenn das 95-\%-Intervall die Null "
            rf"ausschließt, ohne dass ein relevanter Unterschied vorliegt, \emph{{äquivalent}}, wenn das 95-\%-Intervall die Null "
            rf"einschließt und das 90-\%-Intervall vollständig innerhalb von {d} liegt, sonst \emph{{unentschieden}} "
            r"(nicht entscheidbar, \cref{tab:einordnung}).")

def intervall_text(k) -> str:
    """Herkunft der Intervalle, Zahl der Ziehungen aus der Konfiguration."""
    return (r"Intervalle aus dem gekreuzten Bootstrap über Testszenen und Trainingsseeds "
            rf"(\num{{{int(k.konfig['bootstrap_ziehungen'])}}} Ziehungen).")

BIT = EINGANG_DE
REIHE_BILD = {v: i for i, v in enumerate(EINGANG_DE.values())}

def _reihenfolge(df, verfahren="verfahren", bild="bildquelle"):
    o = {m: i for i, m in enumerate(VERFAHREN)}
    return df.assign(_o=df[verfahren].map(o) * 10 + df[bild].map(REIHE_BILD)).sort_values("_o").drop(columns="_o").reset_index(drop=True)

def _verfahrensblock(df, zelle, verfahren="verfahren"):
    """Zeilen je Verfahren, Verfahrensname nur in der ersten Zeile, Leerzeile zwischen Blöcken."""
    zeilen, letzt = [], None
    for r in df.itertuples(index=False):
        met = getattr(r, verfahren)
        if letzt is not None and met != letzt:
            zeilen.append(ABSTAND)
        zeilen.append([met if met != letzt else ""] + zelle(r))
        letzt = met
    return zeilen

def trainingsplan(k) -> Ausgabe:
    p = k.methodik["plan"]
    lr = lambda x: rf"\num{{{float(x):.0e}}}".replace("e-0", "e-")  # noqa: E731
    zeilen = []
    for r in p.itertuples(index=False):
        kl = (", ".join(lr(x) for x in r.kandidaten_lernrate.split(", "))
              if r.kandidaten_lernrate != "wie Fine-Tuning" else "wie Fine-Tuning")
        zeilen.append([tex(r.phase).replace("block_13_expand", r"\texttt{block\_13\_expand}"), ganz(r.epochen), lr(r.lernrate),
                       ganz(r.optimizer_updates), tex(r.kandidaten_epochen), kl, num(r.mittlere_validierungs_bce, 4)])
    code = tabelle("YrrrL{20mm}L{30mm}r",
                   [kopf("Phase"), kopf("Epochen", ausrichtung="r"), kopf("Lernrate", ausrichtung="r"),
                    kopf("Updates", ausrichtung="r"), kopf("geprüfte", "Epochen", ausrichtung="l"),
                    kopf("geprüfte", "Lernraten", ausrichtung="l"), kopf("Validierungs-", "BCE", ausrichtung="r")],
                   zeilen, spaltenabstand="4pt")
    d = p.rename(columns={"mittlere_validierungs_bce": "mittlere_validierungs_bce_pilot"})
    return Ausgabe(
        "Tabelle", "03_01", "trainingsplan", "methodik_training",
        "In der Pilotstudie festgelegter Trainingsplan",
        r"In der Pilotstudie (nur Trainings- und Validierungsdaten, zwei Pilotseeds) festgelegter und anschließend "
        rf"eingefrorener Trainingsplan. Batchgröße {int(p.batchgroesse.iloc[0])}, {int(p.updates_je_epoche.iloc[0])} "
        rf"Optimierungsschritte je Epoche, insgesamt \num{{{int(p.updates_gesamt.iloc[0])}}} Schritte je Modell. "
        r"Validierungs-BCE: mittlere binäre Kreuzentropie der gewählten Einstellung.",
        "tab:trainingsplan", code, d, "Trainingsplan aus der Pilotstudie (alle Kandidaten: 4_Weitere_Auswertungen)",
        rolle="Methodik")

def _int8_stufen(k) -> int:
    """Toleranz des PC-Abgleichs bei INT8 in Quantisierungsstufen der Ausgabe (aus den Gerätemeldungen)."""
    stufen = set()
    for meta in k.daten["mcu"][96]["meta"].values():
        ot, eq = meta.get("output_tensor", {}), meta.get("equivalence", {})
        if int(ot.get("type", 0)) == 9 and "tolerance" in eq and float(ot.get("scale", 0)) > 0:
            stufen.add(round(float(eq["tolerance"]) / float(ot["scale"])))
    pruefe(len(stufen) == 1, f"INT8-Toleranz des PC-Abgleichs nicht einheitlich: {stufen}")
    return int(stufen.pop())

def messbedingungen(k) -> Ausgabe:
    run = k.daten["mcu"][96]["run"]
    meta = k.daten["mcu"][96]["meta"]["8qat"]["device"]
    werte = [
        ("Mikrocontroller", rf"ESP32-S3 (Chiprevision {chiprevision(meta['chip_revision'])}), {meta['cores']} Kerne, \qty{{{meta['cpu_mhz']}}}{{\mega\hertz}}"),
        ("Messbilder", rf"{run['verification_images']} feste Verifikationsbilder aus der Validierung, als konstante Daten im Flash, "
                       r"vor jedem Aufruf in den Bildquellpuffer kopiert"),
        ("Messablauf", rf"{run['warmup_rounds']} Aufwärmrunden, {run['measurement_rounds']} Messrunden, "
                       rf"\num{{{run['verification_images'] * run['measurement_rounds']}}} Aufrufe je Konfiguration"),
        ("Tensor-Arena", rf"{str(run['primary_arena_location']).upper()}, Größe nach TFLM-Bedarf plus "
                         rf"\num{{{run['arena_safety_margin_bytes']}}}~Byte Reserve"),
        ("Bildquellpuffer", f"{str(run['measurement_buffer_location']).upper()}, in allen Konfigurationen"),
        ("Eingabebereitstellung", "Übertragung aus dem Bildquellpuffer in den Eingabetensor, bei 4~Bit einschließlich Entpacken"),
        ("Inferenz", r"nur \texttt{Interpreter.Invoke()} von TensorFlow Lite Micro"),
        ("Gesamtverarbeitungszeit", "Eingabebereitstellung, Inferenz, Auswertung der Ausgabe und Entscheidung, "
                                    "ohne Laden des Bildes und ohne Datenübertragung"),
        ("Kennzahl", r"Median über alle Aufrufe, ergänzend 95.~Perzentil"),
        ("Speicherspitzen", "Heap-Spitze im internen SRAM und im PSRAM während Modellaufbau, erstem Aufruf, "
                            "Aufwärmen und erster Messrunde"),
        ("Abgleich mit dem PC", rf"Ausgaben gegen gespeicherte Referenzausgaben, bei FP32 mit Toleranz \num{{{run['fp32_equivalence_atol']:g}}}, "
                                f"bei INT8 bis auf {_int8_stufen(k)} Quantisierungsstufe{'n' if _int8_stufen(k) != 1 else ''}"),
    ]
    code = tabelle("L{40mm}Y", [kopf("Merkmal"), kopf("Festlegung")], [[a, b] for a, b in werte])
    d = pd.DataFrame(werte, columns=["merkmal", "festlegung_latex"])
    return Ausgabe(
        "Tabelle", "03_02", "messbedingungen", "methodik_embedded",
        "Messbedingungen auf dem ESP32-S3",
        r"Einheitliche Messbedingungen für die Laufzeit- und Speichermessungen auf dem ESP32-S3.",
        "tab:messbedingungen", code, d, "Messbedingungen (aus run.json und der Gerätemeldung)", rolle="Methodik")

def datensatz(k) -> Ausgabe:
    s = k.methodik["split"]
    zeilen = [[r.teil, ganz(r.bilder), num(r.anteil_prozent, 0), ganz(r.aufnahmegruppen), ganz(r.szenen_mit_objekten),
               ganz(r.gruppen_ohne_objekte), ganz(r.unabhaengige_einheiten)] for r in s.itertuples(index=False)]
    zeilen.append(r"\midrule")
    zeilen.append(["Gesamt", ganz(s.bilder.sum()), num(100, 0), ganz(s.aufnahmegruppen.sum()), ganz(s.szenen_mit_objekten.sum()),
                   ganz(s.gruppen_ohne_objekte.sum()), ganz(s.unabhaengige_einheiten.sum())])
    code = tabelle("Yrrrrrr",
                   [kopf("Teil"), kopf("Bilder", ausrichtung="r"), kopf("Anteil", r"in \%", ausrichtung="r"),
                    kopf("Aufnahme-", "gruppen", ausrichtung="r"), kopf("Szenen mit", "Objekten", ausrichtung="r"),
                    kopf("Gruppen ohne", "Objekte", ausrichtung="r"), kopf("unabhängige", "Einheiten", ausrichtung="r")],
                   zeilen)
    zg = k.methodik["zustand_groesse"]
    p = k.pruefungen
    return Ausgabe(
        "Tabelle", "04_01", "datensatz", "datensatz",
        "Aufteilung des Datensatzes",
        r"Szenengetrennte Aufteilung des Datensatzes. Eine Szene ist ein Bauteilset in einer Platzierung, im Zustand "
        r"ohne Objekte bildet jede Aufnahmegruppe eine eigene Einheit. Unabhängige Einheiten sind die Ziehungseinheiten "
        r"des Bootstraps.",
        "tab:datensatz", code, s, "Bilder, Gruppen, Szenen und unabhängige Einheiten je Teil")

def testguete(k) -> Ausgabe:
    g = k.guete96.copy()
    g["bildquelle"] = g.eingabe_schluessel.map(BIT)
    kl = k.klassen_f1.pivot_table(index=["bildquelle", "verfahren"], columns="klasse", values="f1_mittel_prozent").reset_index()
    g = _reihenfolge(g.merge(kl, on=["bildquelle", "verfahren"]))
    zeilen = _verfahrensblock(g, lambda r: [r.bildquelle, num_pm(r.makro_f1_mittel_prozent, r.makro_f1_sd_pp),
                                            num_pm(r.exact_match_mittel_prozent, r.exact_match_sd_pp),
                                            num(r.Schraube), num(r.Mutter), num(r.Unterlegscheibe)])
    gk = (r" & & & & \multicolumn{3}{c}{\textbf{F1-Wert je Objektart in \%}} \\" + "\n" + r"\cmidrule(l){5-7}")
    code = tabelle("lYrrrrr",
                   [kopf("Verfahren", ausrichtung="l"), kopf("Bildquelle", ausrichtung="l"), kopf("Makro-F1", r"in \%", ausrichtung="r"),
                    kopf("Exact Match", r"in \%", ausrichtung="r"), kopf("Schraube", ausrichtung="r"),
                    kopf("Mutter", ausrichtung="r"), kopf("Unterleg-", "scheibe", ausrichtung="r")],
                   zeilen, gruppenkopf=gk)
    d = g[["verfahren", "bildquelle", "makro_f1_mittel_prozent", "makro_f1_sd_pp", "makro_f1_min_prozent", "makro_f1_max_prozent",
           "makro_f1_ki95_szenen_seeds_unten", "makro_f1_ki95_szenen_seeds_oben", "exact_match_mittel_prozent", "exact_match_sd_pp",
           "exact_match_min_prozent", "exact_match_max_prozent", "Schraube", "Mutter", "Unterlegscheibe"]].rename(
        columns={"Schraube": "f1_schraube_prozent", "Mutter": "f1_mutter_prozent", "Unterlegscheibe": "f1_unterlegscheibe_prozent"})
    return Ausgabe(
        "Tabelle", "04_03", "testguete", "modelle",
        "Testgüte der neun Hauptkonfigurationen",
        r"Testgüte der neun Hauptkonfigurationen ($96\times96$ Pixel): Makro-F1-Wert und Exact-Match-Rate als "
        r"Mittelwert $\pm$ Standardabweichung über fünf Trainingsseeds, F1-Wert je Objektart als Mittelwert.",
        "tab:testguete", code, d, "Mittel, SD, Spanne und 95-%-Intervall (Szenen und Seeds) je Konfiguration; Klassen-F1")

def _kurz_quelle(text: str) -> str:
    """Kurzform der Bildquellen in Vergleichstexten: 4 Bit R -> R, 4 Bit A -> A (in der Bildunterschrift erklärt)."""
    return text.replace("4 Bit R", "R").replace("4 Bit A", "A")

def _kontrastzeilen(df, em, block_spalte, text_spalte, ziel_text):
    zeilen, letzt = [], None
    for (_, r), (_, e) in zip(df.iterrows(), em.iterrows()):
        blk = r[block_spalte]
        if letzt is not None and blk != letzt:
            zeilen.append(ABSTAND)
        zeilen.append([ziel_text(blk) if blk != letzt else "", tex(_kurz_quelle(r[text_spalte])),
                       f"{num(r.delta_pp, 2, True)} {ki(r.ki95_unten_pp, r.ki95_oben_pp)}",
                       ki(r.ki90_unten_pp, r.ki90_oben_pp), KURZ[r.einordnung], num_pm(e.delta_pp, e.sd_seeds_pp, 2, True)])
        letzt = blk
    return zeilen

KOEPFE_KONTRAST = [kopf(r"$\Delta$ Makro-F1 in pp", r"(95-\%-Intervall)", ausrichtung="r"),
                   kopf(r"90-\%-Intervall", "in pp", ausrichtung="c"), kopf("Einordnung", ausrichtung="l"),
                   kopf(r"$\Delta$ Exact Match", r"in pp", ausrichtung="r")]

def kontraste(k) -> Ausgabe:
    q = k.kontraste96.copy()
    em = k.kontraste96_em.copy()
    q["block"] = q.ziel
    zeilen = _kontrastzeilen(q, em, "block", "kontrast", lambda b: b)
    code = tabelle("lYrclr", [kopf("Ziel", ausrichtung="l"), kopf("Vergleich", ausrichtung="l")] + KOEPFE_KONTRAST,
                   zeilen, spaltenabstand="3.2pt")
    d = q.drop(columns=["block"]).merge(
        em[["delta_pp", "sd_seeds_pp", "min_seed_pp", "max_seed_pp"]].add_prefix("exact_match_"), left_index=True, right_index=True)
    d = d.drop(columns=[c for c in d.columns if c.startswith("z_")])
    return Ausgabe(
        "Tabelle", "04_05", "kontraste", "quantisierung",
        "Gepaarte Effekte der Eingangs- und Modellquantisierung",
        r"Gepaarte Änderungen (Ziel minus Referenz) in Prozentpunkten (pp), Mittel über fünf Trainingsseeds. "
        r"R: 4~Bit durch Rundung, A: 4~Bit durch Abschneiden. Z4: Änderung der Bildquelle unter PTQ bzw. QAT minus derselben "
        r"Änderung unter FP32 (Differenz der Differenzen), für 4~Bit R und 4~Bit A jeweils gegenüber 8~Bit sowie für "
        r"A gegenüber R. " + intervall_text(k) + " " + einordnung_text(k) +
        r" Exact Match: Mittelwert $\pm$ Standardabweichung der gepaarten Seed-Differenzen.",
        "tab:kontraste", code, d, "Alle Kontraste mit 90-/95-%-Intervallen, Einordnung, Seed-Vorzeichen und Exact Match")

def kreuzbetrieb(k) -> Ausgabe:
    kb = k.kreuzbetrieb
    f1, em = kb["f1"].copy(), kb["em"].copy()
    titel = {w: rf"\multicolumn{{6}}{{@{{}}l}}{{\textit{{{tex(g)}{' (FF2)' if w.startswith('8') else ' (ergänzend)'}}}}} \\"
             for w, g in zip(f1.wechsel, f1.gruppe)}
    zeilen, letzt = [], None
    for (_, r), (_, e) in zip(f1.iterrows(), em.iterrows()):
        if r.wechsel != letzt:
            if letzt is not None:
                zeilen.append(ABSTAND)
            zeilen.append(titel[r.wechsel])
            letzt = r.wechsel
        zeilen.append([r.verfahren, f"{num(r.delta_pp, 2, True)} {ki(r.ki95_unten_pp, r.ki95_oben_pp)}",
                       ki(r.ki90_unten_pp, r.ki90_oben_pp), KURZ[r.einordnung], num_pm(e.delta_pp, e.sd_seeds_pp, 2, True),
                       num(r.eigenes_training_gewinn_pp, 2, True)])
    code = tabelle("Yrclrr", [kopf("Verfahren", ausrichtung="l")] + KOEPFE_KONTRAST +
                   [kopf("Gewinn durch", "eigenes Training", ausrichtung="r")], zeilen, spaltenabstand="3.5pt")
    d = f1.merge(
        em[["delta_pp", "sd_seeds_pp", "min_seed_pp", "max_seed_pp"]].add_prefix("exact_match_"), left_index=True, right_index=True)
    return Ausgabe(
        "Tabelle", "04_06", "kreuzbetrieb", "kreuzbetrieb",
        "Änderung der Klassifikationsgüte bei geänderter Bildquelle",
        r"Änderung gegenüber dem regulären Betrieb desselben Modells in Prozentpunkten (pp), wenn die unveränderten "
        r"Modellartefakte Bilder einer anderen Bildquelle erhalten (ohne Nachtraining, Neukalibrierung oder "
        r"Schwellenwertanpassung). Gewinn durch eigenes Training: eigenes Modell der neuen Bildquelle minus Kreuzbetrieb. "
        + intervall_text(k) + " " + einordnung_text(k),
        "tab:kreuzbetrieb", code, d, "Kreuzbetrieb in beide Richtungen mit Intervallen, Einordnung, Exact Match und Gewinn durch eigenes Training")

def laufzeit(k) -> Ausgabe:
    lz = _reihenfolge(k.ressourcen["laufzeit"].copy())
    zeilen = _verfahrensblock(lz, lambda r: [r.bildquelle, num(r.eingabe_median_ms, 3), num(r.inferenz_median_ms, 2),
                                             num(r.gesamt_median_ms, 2), num(r.gesamt_p95_ms, 2), num(r.inferenzen_pro_sekunde, 2)])
    gk = r" & & \multicolumn{3}{c}{\textbf{Median in ms}} & & \\" + "\n" + r"\cmidrule(lr){3-5}"
    code = tabelle("lYrrrrr",
                   [kopf("Verfahren", ausrichtung="l"), kopf("Bildquelle", ausrichtung="l"), kopf("Eingabe", ausrichtung="r"),
                    kopf("Inferenz", ausrichtung="r"), kopf("Gesamt", ausrichtung="r"),
                    kopf("Gesamt", "95. Perzentil", ausrichtung="r"), kopf("Inferenzen", "je Sekunde", ausrichtung="r")],
                   zeilen, gruppenkopf=gk)
    return Ausgabe(
        "Tabelle", "04_07", "laufzeit", "laufzeit",
        "Laufzeiten der neun Hauptkonfigurationen auf dem ESP32-S3",
        r"Laufzeiten auf dem ESP32-S3 (Tensor-Arena im PSRAM, Modellartefakte des Messseeds): Median über je "
        rf"\num{{{_aufrufe(k)}}} Aufrufe für Eingabebereitstellung einschließlich Entpacken, reine Inferenz und "
        r"Gesamtverarbeitungszeit, Inferenzen je Sekunde aus dem Median der Gesamtzeit.",
        "tab:laufzeit", code, lz, "Median, 95. Perzentil, Minimum und Maximum je Zeitanteil und Konfiguration")

def _reserve_text(k) -> str:
    """Zusammensetzung der reservierten Arena aus run.json und den Gerätemeldungen; die Aufrundung wird nur genannt,
    wenn sie für alle Messkonfigurationen nachgerechnet zutrifft."""
    m = k.daten["mcu"][96]
    reserve = int(m["run"]["arena_safety_margin_bytes"])
    ok = True
    for v, meta in m["meta"].items():
        mem = meta.get("memory", {})
        if "arena_probe_used_bytes" in mem and "arena_reserved_bytes" in mem:
            ok &= -(-(int(mem["arena_probe_used_bytes"]) + reserve) // 16) * 16 == int(mem["arena_reserved_bytes"])
    rund = ", auf 16~Byte aufgerundet" if ok else ""
    return rf"(im Probelauf ermittelter Bedarf plus \num{{{reserve}}}~Byte Reserve{rund})"

def speicher(k) -> Ausgabe:
    sp = _reihenfolge(k.ressourcen["speicher"].copy())
    zeilen = _verfahrensblock(sp, lambda r: [r.bildquelle, ganz(r.modelldatei_bytes), ganz(r.bildquellpuffer_bytes),
                                             ganz(r.eingabetensor_bytes), ganz(r.arena_genutzt_bytes), ganz(r.arena_reserviert_bytes),
                                             ganz(r.heap_spitze_psram_bytes), ganz(r.heap_spitze_intern_bytes)])
    gk = (r" & & & & & \multicolumn{2}{c}{\textbf{Tensor-Arena}} & \multicolumn{2}{c}{\textbf{Heap-Spitze}} \\" + "\n"
          + r"\cmidrule(lr){6-7}\cmidrule(l){8-9}")
    code = tabelle("lYrrrrrrr",
                   [kopf("Verfahren", ausrichtung="l"), kopf("Bild-", "quelle", ausrichtung="l"), kopf("Modell-", "datei", ausrichtung="r"),
                    kopf("Bildquell-", "puffer", ausrichtung="r"), kopf("Eingabe-", "tensor", ausrichtung="r"),
                    kopf("genutzt", ausrichtung="r"), kopf("reserviert", ausrichtung="r"), kopf("PSRAM", ausrichtung="r"),
                    kopf("intern", ausrichtung="r")],
                   zeilen, gruppenkopf=gk, spaltenabstand="4pt")
    return Ausgabe(
        "Tabelle", "04_09", "speicher", "speicher",
        "Speicherbedarf der neun Hauptkonfigurationen auf dem ESP32-S3",
        r"Speicherbedarf in Byte auf dem ESP32-S3: Modelldatei im Flash, Bildquellpuffer, Eingabetensor, von TFLM "
        r"gemeldete genutzte Tensor-Arena, reservierte Arena " + _reserve_text(k) + r" sowie die "
        r"Heap-Spitzen im PSRAM und im internen SRAM.",
        "tab:speicher", code, sp, "Alle Speichergrößen in Byte (zusätzlich KiB-Spalten zur Kontrolle)")

def systemvergleich(k) -> Ausgabe:
    pa = k.pareto.copy()
    pa["verfahren"] = pa.konfiguration.str.split(" · ").str[1]
    pa["bildquelle"] = pa.konfiguration.str.split(" · ").str[0]
    pa = _reihenfolge(pa)
    zeilen = _verfahrensblock(pa, lambda r: [r.bildquelle, num(r.makro_f1_prozent), num(r.gesamtzeit_ms, 2), ganz(r.arena_bytes),
                                             ganz(r.modelldatei_bytes), ganz(r.bildquellpuffer_bytes),
                                             "ja" if r.strikt_dominiert else r"\textbf{nein}",
                                             "ja" if r.toleranz_dominiert else r"\textbf{nein}"])
    tol = k.konfig["pareto_toleranzen"]["ressourcen_relativ_prozent"]
    gk = (r" & & & & & & & \multicolumn{2}{c}{\textbf{dominiert}} \\" + "\n" + r"\cmidrule(l){8-9}")
    code = tabelle("Ylrrrrrrr",
                   [kopf("Verfahren", ausrichtung="l"), kopf("Bild-", "quelle", ausrichtung="l"),
                    kopf("Makro-F1", "Messseed", r"in \%", ausrichtung="r"),
                    kopf("Gesamt-", "zeit", "in ms", ausrichtung="r"), kopf("Arena", "in Byte", ausrichtung="r"),
                    kopf("Modell-", "datei", "in Byte", ausrichtung="r"), kopf("Quell-", "puffer", "in Byte", ausrichtung="r"),
                    kopf("ohne", "Toleranz", ausrichtung="r"), kopf("mit", "Toleranz", ausrichtung="r")],
                   zeilen, gruppenkopf=gk, spaltenabstand="3.5pt")
    return Ausgabe(
        "Tabelle", "04_10", "systemvergleich", "speicher",
        "Gemeinsame Bewertung der Konfigurationen nach Z7",
        r"Fünf Zielgrößen der auf dem ESP32-S3 gemessenen Modellartefakte des Messseeds: Test-Makro-F1-Wert (höher ist "
        r"besser), Median der Gesamtverarbeitungszeit, genutzte Tensor-Arena, Modelldatei und Bildquellpuffer (kleiner "
        r"ist besser). Streng dominiert ist eine Konfiguration, wenn eine andere in keiner Größe schlechter und in "
        r"mindestens einer besser ist. Bei der Toleranzbetrachtung gelten Ressourcenunterschiede bis "
        rf"\num{{{tol:g}}}~\% als gleichwertig.",
        "tab:systemvergleich", code, pa.drop(columns=["variante"]),
        "Zielgrößen, Dominanz streng und mit Toleranz, dominierende Konfigurationen; Begründungen in 4_Weitere_Auswertungen")

def aufloesung_guete(k) -> Ausgabe:
    a = k.aufloesung
    vg = a["vergleich"].copy()
    g96, g128 = k.guete96, a["guete128"]
    w = lambda g, bit, met: float(g[(g.eingabe_schluessel == bit) & (g.verfahren == met)].makro_f1_mittel_prozent.iloc[0])  # noqa: E731
    gleich = vg[vg.vergleich == "128 × 128 − 96 × 96"].copy()
    inv = {v: kk for kk, v in EINGANG_DE.items()}
    gleich["f1_96"] = [w(g96, inv[b], m) for b, m in zip(gleich.bildquelle, gleich.verfahren)]
    gleich["f1_128"] = [w(g128, inv[b], m) for b, m in zip(gleich.bildquelle, gleich.verfahren)]
    gleich = _reihenfolge(gleich)
    puffer = vg[vg.vergleich != "128 × 128 − 96 × 96"].copy()
    puffer["f1_96"] = [w(g96, "8bit", m) for m in puffer.verfahren]
    puffer["f1_128"] = [w(g128, "4bit_round" if "R" in b else "4bit_cut", m) for b, m in zip(puffer.bildquelle, puffer.verfahren)]
    puffer["quelle128"] = ["4 Bit R" if "R gegen" in b else "4 Bit A" for b in puffer.bildquelle]
    puffer = puffer.assign(_o=puffer.verfahren.map({m: i for i, m in enumerate(VERFAHREN)}) * 10
                           + puffer.quelle128.map(REIHE_BILD)).sort_values("_o").drop(columns="_o")
    zelle = lambda r: [r.bildquelle, num(r.f1_96), num(r.f1_128), f"{num(r.delta_pp, 2, True)} {ki(r.ki95_unten_pp, r.ki95_oben_pp)}",  # noqa: E731
                       ki(r.ki90_unten_pp, r.ki90_oben_pp), KURZ[r.einordnung]]
    zeilen = _verfahrensblock(gleich, zelle)
    zeilen.append(r"\midrule")
    zeilen.append(r"\multicolumn{7}{@{}l}{\textit{Ähnlich großer Bildquellpuffer: $128\times128$ mit 4~Bit "
                  rf"(\num{{{_quellpuffer(k, 128, '4rqat')}}}~Byte) gegenüber $96\times96$ mit 8~Bit "
                  rf"(\num{{{_quellpuffer(k, 96, '8qat')}}}~Byte)}}}} \\")
    letzt = None
    for r in puffer.itertuples(index=False):
        if letzt is not None and r.verfahren != letzt:
            zeilen.append(ABSTAND)
        zeilen.append([r.verfahren if r.verfahren != letzt else "", rf"8 / {r.quelle128[2:]}", num(r.f1_96), num(r.f1_128),
                       f"{num(r.delta_pp, 2, True)} {ki(r.ki95_unten_pp, r.ki95_oben_pp)}", ki(r.ki90_unten_pp, r.ki90_oben_pp),
                       KURZ[r.einordnung]])
        letzt = r.verfahren
    gk = (r" & & \multicolumn{2}{c}{\textbf{Makro-F1 in \%}} & & & \\" + "\n" + r"\cmidrule(lr){3-4}")
    code = tabelle("llrrrcY",
                   [kopf("Verfahren", ausrichtung="l"), kopf("Bild-", "quelle", ausrichtung="l"),
                    kopf(r"$96\times96$", ausrichtung="r"), kopf(r"$128\times128$", ausrichtung="r"),
                    kopf(r"$\Delta$ in pp", r"(95-\%-Intervall)", ausrichtung="r"),
                    kopf(r"90-\%-Intervall", "in pp", ausrichtung="c"), kopf("Einordnung", ausrichtung="l")],
                   zeilen, gruppenkopf=gk, spaltenabstand="3.5pt")
    d = pd.concat([gleich, puffer], ignore_index=True)
    return Ausgabe(
        "Tabelle", "04_11", "aufloesung_guete", "zusatz",
        r"Klassifikationsgüte bei $128\times128$ gegenüber $96\times96$ Pixeln",
        r"Makro-F1-Wert (Mittel über fünf Trainingsseeds) bei $96\times96$ und $128\times128$ Pixeln und gepaarte "
        r"Differenz $128\times128$ minus $96\times96$ in Prozentpunkten (pp) mit 95- und 90-\%-Intervall aus dem gekreuzten "
        r"Bootstrap. Einordnung wie in \cref{tab:kontraste}.",
        "tab:aufloesung_guete", code, d, "Gepaarte Differenzen 128 − 96 und ähnlicher Quellpuffer (128/4 Bit gegen 96/8 Bit)", rolle="Zusatz")

def aufloesung_ressourcen(k) -> Ausgabe:
    rs = k.aufloesung["ressourcen"].copy()
    rs["verfahren"] = rs.konfiguration.str.split(" · ").str[1]
    rs["bildquelle"] = rs.konfiguration.str.split(" · ").str[0]
    rs = _reihenfolge(rs)
    zeilen = _verfahrensblock(rs, lambda r: [r.bildquelle, num(r.gesamtzeit_96_ms, 1), num(r.gesamtzeit_128_ms, 1), num(r.zeitfaktor, 2),
                                             ganz(r.arena_96_kib * 1024), ganz(r.arena_128_kib * 1024), num(r.arenafaktor, 2)])
    gk = (r" & & \multicolumn{3}{c}{\textbf{Gesamtzeit in ms}} & \multicolumn{3}{c}{\textbf{Arena in Byte}} \\" + "\n"
          + r"\cmidrule(lr){3-5}\cmidrule(l){6-8}")
    code = tabelle("lYrrrrrr",
                   [kopf("Verfahren", ausrichtung="l"), kopf("Bildquelle", ausrichtung="l"), kopf(r"$96\times96$", ausrichtung="r"),
                    kopf(r"$128\times128$", ausrichtung="r"), kopf("Faktor", ausrichtung="r"), kopf(r"$96\times96$", ausrichtung="r"),
                    kopf(r"$128\times128$", ausrichtung="r"), kopf("Faktor", ausrichtung="r")],
                   zeilen, gruppenkopf=gk, spaltenabstand="4pt")
    return Ausgabe(
        "Tabelle", "04_12", "aufloesung_ressourcen", "zusatz",
        r"Ressourcenbedarf bei $128\times128$ gegenüber $96\times96$ Pixeln",
        r"Median der Gesamtverarbeitungszeit und genutzte Tensor-Arena auf dem ESP32-S3 (PSRAM, Messseed) bei "
        r"$96\times96$ und $128\times128$ Pixeln sowie Faktor $128\times128$ zu $96\times96$. Die Pixelzahl steigt um den "
        rf"Faktor \num{{{_pixelfaktor(k):.2f}}}.",
        "tab:aufloesung_ressourcen", code, rs, "Gesamtzeit, Arena, Quellpuffer und Modelldatei bei 96 und 128 Pixeln",
        rolle="Zusatz")

def fehlerdiffusion(k) -> Ausgabe:
    fd = k.fehlerdiffusion["kontraste"].copy()
    em = pd.DataFrame({"delta_pp": fd.exact_match_delta_pp, "sd_seeds_pp": fd.exact_match_sd_pp})
    fd["block"] = fd.gruppe.map({"4 Bit R: mit − ohne Fehlerdiffusion": r"R: mit $-$ ohne FS",
                                 "4 Bit A: mit − ohne Fehlerdiffusion": r"A: mit $-$ ohne FS",
                                 "mit Fehlerdiffusion: A − R": r"mit FS: A $-$ R"})
    fd["text"] = fd.verfahren
    zeilen = _kontrastzeilen(fd, em, "block", "text", lambda b: b)
    code = tabelle("lYrclr", [kopf("Vergleich", ausrichtung="l"), kopf("Verfahren", ausrichtung="l")] + KOEPFE_KONTRAST,
                   zeilen, spaltenabstand="3.5pt")
    return Ausgabe(
        "Tabelle", "04_13", "fehlerdiffusion", "zusatz",
        "Einfluss der Fehlerdiffusion bei 4-Bit-Bildquellen",
        r"Gepaarte Änderung des Makro-F1-Werts in Prozentpunkten (pp) durch Floyd-Steinberg-Fehlerdiffusion (FS) vor "
        r"der 4-Bit-Quantisierung durch Rundung (R) oder Abschneiden (A), jeweils mit eigenem Training auf der Bildvariante. "
        + intervall_text(k) + r" Einordnung wie in \cref{tab:kontraste}.",
        "tab:fehlerdiffusion", code, fd.drop(columns=["block", "text"]),
        "Kontraste mit Intervallen und Einordnung; absolute Güte und MCU-Prüfung in 4_Weitere_Auswertungen", rolle="Zusatz")

def sram_psram(k) -> Ausgabe:
    df = k.sram.copy()
    df["verfahren"] = df.konfiguration.str.split(" · ").str[1]
    df["bildquelle"] = df.konfiguration.str.split(" · ").str[0]
    df = _reihenfolge(df)
    zeilen = _verfahrensblock(df, lambda r: [r.bildquelle, num(r.gesamtzeit_psram_ms, 2), num(r.gesamtzeit_sram_ms, 2),
                                             num(-r.verkuerzung_gesamt_prozent, 1, True), ganz(r.arena_reserviert_sram_bytes),
                                             ganz(r.intern_rest_nach_arena_bytes), ganz(r.abweichende_entscheidungen)])
    gk = r" & & \multicolumn{3}{c}{\textbf{Gesamtzeit}} & & & \\" + "\n" + r"\cmidrule(lr){3-5}"
    code = tabelle("lYrrrrrr",
                   [kopf("Verfahren", ausrichtung="l"), kopf("Bildquelle", ausrichtung="l"), kopf("PSRAM", "in ms", ausrichtung="r"),
                    kopf("SRAM", "in ms", ausrichtung="r"), kopf("Änderung", r"in \%", ausrichtung="r"),
                    kopf("Arena", "in Byte", ausrichtung="r"), kopf("freier interner", "SRAM in Byte", ausrichtung="r"),
                    kopf("abweichende", "Entscheidungen", ausrichtung="r")],
                   zeilen, gruppenkopf=gk, spaltenabstand="4pt")
    return Ausgabe(
        "Tabelle", "04_14", "sram_psram", "zusatz",
        "Tensor-Arena im internen SRAM gegenüber PSRAM",
        rf"Gesamtverarbeitungszeit (Median über \num{{{_aufrufe(k)}}} Aufrufe) der {zahlwort(len(df))} INT8-Konfigurationen mit der Tensor-Arena im "
        r"PSRAM und im internen SRAM, reservierte Arena im SRAM und kleinster gemessener freier interner SRAM nach Aufbau "
        r"von Modell, Interpreter und Arena.",
        "tab:sram_psram", code, df, "Zeiten, Verkürzung, Arena und verbleibender interner Speicher", rolle="Zusatz")

def perzentil(k) -> Ausgabe:
    df = k.perzentil["vergleich"].copy()
    zeilen = [[tex(r.intervall), tex(r.grenzen), num(r.stufenweite_grauwerte, 1), num(r.genutzte_stufen_mittel, 1),
               num(r.rmse_rueckabbildung_grauwerte, 2), num(r.abgeschnitten_szenen_mit_bauteilen_prozent, 2),
               num(r.anderer_code_als_rundung_prozent, 1) if r.anderer_code_als_rundung_prozent == r.anderer_code_als_rundung_prozent else "--"]
              for r in df.itertuples(index=False)]
    code = tabelle("Yrrrrrr",
                   [kopf("Wertebereich"), kopf("Grenzen", ausrichtung="r"), kopf("Stufenweite", "in Grauwerten", ausrichtung="r"),
                    kopf("genutzte", "Stufen", ausrichtung="r"), kopf("RMSE in", "Grauwerten", ausrichtung="r"),
                    kopf("begrenzte", r"Pixel in \%", ausrichtung="r"), kopf("anderer Code", r"als R in \%", ausrichtung="r")],
                   zeilen, spaltenabstand="4pt")
    return Ausgabe(
        "Tabelle", "04_02", "perzentil", "vorversuch",
        "Kennlinien und Wertebereiche der 4-Bit-Quantisierung",
        r"Vergleich der beiden Kennlinien im festen Wertebereich 0 bis 255, Rundung (R, Rückabbildung $17q_\mathrm{R}$) und "
        r"Abschneiden der unteren vier Bit (A, Rückabbildung $16q_\mathrm{A}+8$), mit Perzentilbereichen für die 4-Bit-Quantisierung. "
        rf"Grenzen aus den Trainingsbildern, Kennzahlen über Trainings- und Validierungsbilder (\num{{{_eindeutig(df.n_bilder)}}} Bilder). "
        r"RMSE: mittlerer Quantisierungsfehler nach Rückabbildung, begrenzte Pixel: Anteil in Bildern mit Bauteilen, "
        r"anderer Code: Anteil der Pixel, die einer anderen Stufe als bei R zugeordnet werden.",
        "tab:perzentil", code, df, "Kennzahlen je Wertebereich; Abhängigkeit von der Bauteilzahl in 4_Weitere_Auswertungen", rolle="Vorversuch")

GROESSE_TEXT = {"–": "ohne Objekte", "M2": "M2", "M3": "M3", "M4": "M4", "M5": "M5"}

def em_je_groesse_tabelle(g, aufloesung, schluessel=EINGAENGE):
    """Zeilen: Nenngröße; Spalten: Bildquelle × Verfahren (Mittel über fünf Seeds)."""
    sub = g[(g.aufloesung == aufloesung) & g.eingabe_schluessel.isin(schluessel)]
    zeilen, daten = [], []
    for gr in ["–", "M2", "M3", "M4", "M5"]:
        z = sub[sub.nenngroesse == gr]
        if z.empty:
            continue
        werte = []
        for schl in schluessel:
            for met in VERFAHREN:
                r = z[(z.eingabe_schluessel == schl) & (z.verfahren == met)].iloc[0]
                werte.append(num(r.exact_match_mittel_prozent, 1))
                daten.append({"aufloesung": aufloesung, "nenngroesse": GROESSE_TEXT[gr], "bildquelle": BIT[schl],
                              "verfahren": met, "bilder": int(r.bilder), "szenen": int(r.szenen),
                              "exact_match_mittel_prozent": r.exact_match_mittel_prozent,
                              "exact_match_sd_pp": r.exact_match_sd_pp,
                              "exact_match_min_prozent": r.exact_match_min_prozent,
                              "exact_match_max_prozent": r.exact_match_max_prozent})
        zeilen.append([GROESSE_TEXT[gr], ganz(z.bilder.iloc[0])] + werte)
    gk = (r" & & \multicolumn{3}{c}{\textbf{8 Bit}} & \multicolumn{3}{c}{\textbf{4 Bit R}} & \multicolumn{3}{c}{\textbf{4 Bit A}} \\ "
          r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(l){9-11}")
    code = tabelle("Yrrrrrrrrrr", [kopf("Nenngröße"), kopf("Bilder", ausrichtung="r")]
                   + [kopf(m, ausrichtung="r") for m in VERFAHREN] * 3, zeilen, gruppenkopf=gk, spaltenabstand="3.5pt")
    return code, pd.DataFrame(daten)

def _testeinheiten_text(df) -> str:
    """Testszenen und Bilder je Nenngröße sowie Aufnahmegruppen ohne Objekte aus den Tabellendaten."""
    mit = df[df.nenngroesse != "ohne Objekte"]
    ohne = df[df.nenngroesse == "ohne Objekte"]
    return (rf"Je Nenngröße {zahlwort(_eindeutig(mit.szenen))} Testszenen mit zusammen \num{{{_eindeutig(mit.bilder)}}} Bildern, "
            rf"ohne Objekte {zahlwort(_eindeutig(ohne.szenen))} Aufnahmegruppen.")

def nenngroesse(k) -> Ausgabe:
    code, df = em_je_groesse_tabelle(k.guete_groesse["groesse"], 96)
    return Ausgabe(
        "Tabelle", "04_04", "nenngroesse", "modelle",
        "Exact-Match-Rate je Nenngröße",
        r"Exact-Match-Rate in Prozent je Nenngröße der Bauteile auf den Testdaten ($96\times96$ Pixel), Mittel über fünf "
        r"Trainingsseeds. " + _testeinheiten_text(df),
        "tab:nenngroesse", code, df, "Exact Match je Nenngröße, Bildquelle und Verfahren mit SD, Minimum und Maximum über Seeds")

def rechenzeit_quantisierung(k) -> Ausgabe:
    z = k.quantisierung_zeit["zeiten"].copy()
    folge = ["8bit_direct", "round_direct", "cut_direct", "round_packed", "cut_packed"]
    text = {"8bit_direct": ("8 Bit", r"$x-128$"), "round_direct": ("4 Bit R", r"$17\lfloor(15x+127)/255\rfloor-128$"),
            "cut_direct": ("4 Bit A", r"$((x\,\&\,\mathrm{F0_{16}})\,|\,8)-128$"),
            "round_packed": ("4 Bit R gepackt", "Codes packen, entpacken"), "cut_packed": ("4 Bit A gepackt", "Codes packen, entpacken")}
    spalten = [(96, "SRAM"), (96, "PSRAM"), (128, "SRAM"), (128, "PSRAM")]
    zeilen, daten = [], []
    for met in folge:
        werte = []
        for aufl, ort in spalten:
            r = z[(z.aufloesung == aufl) & (z.zielspeicher == ort) & (z.vorschrift == met)]
            werte.append(num(float(r.median_us.iloc[0]), 1) if len(r) else "--")
            if len(r):
                daten.append(r.iloc[0].to_dict())
        zeilen.append([text[met][0], text[met][1]] + werte)
    gk = (r" & & \multicolumn{2}{c}{\textbf{$96\times96$}} & \multicolumn{2}{c}{\textbf{$128\times128$}} \\" + "\n"
          + r"\cmidrule(lr){3-4}\cmidrule(l){5-6}")
    code = tabelle("lYrrrr", [kopf("Bildquelle", ausrichtung="l"), kopf("Rechenschritt je Pixel", ausrichtung="l"),
                              kopf("SRAM", ausrichtung="r"), kopf("PSRAM", ausrichtung="r"),
                              kopf("SRAM", ausrichtung="r"), kopf("PSRAM", ausrichtung="r")],
                   zeilen, gruppenkopf=gk)
    n = int(z.kamerabilder.max())
    wdh = sorted({int(q["json"]["reps_per_frame"]) for q in k.daten["kameratest"]["quant"].values()})
    return Ausgabe(
        "Tabelle", "04_08", "rechenzeit_quantisierung", "laufzeit",
        "Rechenzeit der Grauwertquantisierung auf dem ESP32-S3",
        rf"Rechenzeit in Mikrosekunden, um ein verkleinertes Kamerabild in den INT8-Eingabetensor zu übertragen, direkt "
        rf"mit der jeweiligen Kennlinie oder über gepackte 4-Bit-Codes. Median über {n} Live-Kamerabilder, je Bild Mittel aus "
        rf"{' bzw. '.join(map(str, wdh))} Wiederholungen nach vorangehenden Aufwärmdurchläufen. SRAM und PSRAM bezeichnen den "
        r"Speicherort des Zielpuffers."
        + (r" Alle Ergebnisse stimmten pixelgenau mit der Rechenvorschrift überein." if int(z.abweichende_pixel.sum()) == 0
           else rf" \num{{{int(z.abweichende_pixel.sum())}}} Pixel wichen von der Rechenvorschrift ab."),
        "tab:rechenzeit_quantisierung", code, pd.DataFrame(daten), "Median, Minimum und Maximum je Vorschrift, Auflösung und Zielspeicher")

def alle(k) -> list:
    return [trainingsplan(k), messbedingungen(k), datensatz(k), perzentil(k), testguete(k), nenngroesse(k), kontraste(k),
            kreuzbetrieb(k), laufzeit(k), rechenzeit_quantisierung(k), speicher(k), systemvergleich(k), aufloesung_guete(k),
            aufloesung_ressourcen(k), fehlerdiffusion(k), sram_psram(k)]