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
#   06_Ergebnisse/05_Auswertung/src/anhang.py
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
from .basis import EINGAENGE, EINGANG_DE, KLASSEN, KLASSEN_DE, VARIANTEN, VERFAHREN, anzeige, fail
from .latexhilfe import ABSTAND, MITTE, Ausgabe, ganz, ki, kopf, num, num_pm, tabelle, tex, zahltext
from .tabellen import BIT, GROESSE_TEXT, KURZ, em_je_groesse_tabelle

ZUSTAND_TEXT = {"S000": "ohne Objekte", "S100": "Schraube", "S010": "Mutter", "S001": "Unterlegscheibe",
                "S110": "Schraube, Mutter", "S101": "Schraube, Scheibe", "S011": "Mutter, Scheibe",
                "S111": "alle drei"}
ZUSTAND_REIHE = ("S000", "S100", "S010", "S001", "S110", "S101", "S011", "S111")

def _kurz(text):
    return KURZ.get(str(text), str(text))

def zustand_groesse(k) -> Ausgabe:
    zg = k.methodik["zustand_groesse"].copy()
    teile = ("Training", "Validierung", "Test")
    zeilen, daten = [], []
    for st in ZUSTAND_REIHE:
        z = zg[zg.state == st]
        zelle = []
        for g in ("M2", "M3", "M4", "M5"):
            s = [int(z[(z.split == t) & (z.groesse == g)].szenen.sum()) for t in teile]
            zelle.append("--" if st == "S000" else " / ".join(str(x) for x in s))
        bilder = [int(z[z.split == t].bilder.sum()) for t in teile]
        einheiten = [int(z[z.split == t].szenen.sum()) for t in teile]
        zeilen.append([st, tex(ZUSTAND_TEXT[st])] + zelle + [" / ".join(str(x) for x in einheiten),
                                                              " / ".join(ganz(x) for x in bilder)])
        daten.append({"zustand": st, **{f"szenen_{g}": c for g, c in zip(("M2", "M3", "M4", "M5"), zelle)},
                      "einheiten_training": einheiten[0], "einheiten_validierung": einheiten[1],
                      "einheiten_test": einheiten[2], "bilder_training": bilder[0],
                      "bilder_validierung": bilder[1], "bilder_test": bilder[2]})
    code = tabelle("llccccrr", [kopf("Zustand"), kopf("Objekte"), kopf("M2"), kopf("M3"), kopf("M4"), kopf("M5"),
                                kopf("Einheiten", ausrichtung="r"), kopf("Bilder", ausrichtung="r")], zeilen,
                   gruppenkopf=r" & & \multicolumn{4}{c}{\textbf{Szenen je Nenngröße}} & & \\ \cmidrule(lr){3-6}",
                   spaltenabstand="4pt").replace(r"\begin{tabularx}{\linewidth}{@{}llccccrr@{}}",
                                                  r"\begin{tabularx}{\linewidth}{@{}lYccccrr@{}}")
    return Ausgabe(
        "Tabelle", "A_01", "zustand_groesse", "anhang",
        "Aufteilung nach Belegungszustand und Nenngröße",
        r"Szenen je Belegungszustand und Nenngröße sowie unabhängige Einheiten und Bilder, jeweils in der Form "
        r"Training\,/\,Validierung\,/\,Test. Im Zustand ohne Objekte ist jede Aufnahmegruppe eine Einheit.",
        "tab:zustand_groesse", code, pd.DataFrame(daten), "Szenen, Einheiten und Bilder je Zustand und Teil", rolle="Anhang")

def verifikationsbilder(k) -> Ausgabe:
    sp = k.daten["split"]
    v = sp[sp.verification.astype(str).str.lower().isin(["true", "1"])].copy()
    if len(v) != 24 or set(v.split) != {"validation"}:
        fail("Verifikationsbilder: erwartet 24 Bilder aus der Validierung")
    v["reihe"] = v.state.map({s: i for i, s in enumerate(ZUSTAND_REIHE)})
    v = v.sort_values(["reihe", "camera_angle", "image_id"])
    v["groesse_text"] = v["size"].fillna("--").astype(str).replace({"nan": "--", "": "--"})
    v["winkel"] = v.camera_angle.astype(float).round().astype(int)
    v["drehteller"] = v.image_id.str.extract(r"_(D\d)_")[0]
    zeilen = []
    eintraege = list(v.itertuples(index=False))
    haelfte = 12
    for i in range(haelfte):
        a, b = eintraege[i], eintraege[i + haelfte]
        zeilen.append([rf"\texttt{{{tex(a.image_id)}}}", a.state, tex(a.groesse_text),
                       rf"\texttt{{{tex(b.image_id)}}}", b.state, tex(b.groesse_text)])
    code = tabelle("lll@{\\hspace{8mm}}lll",
                   [kopf("Bild"), kopf("Zustand"), kopf("Größe"), kopf("Bild"), kopf("Zustand"), kopf("Größe")],
                   zeilen, spaltenabstand="4pt").replace(r"\begin{tabularx}{\linewidth}", r"\begin{tabular*}{\linewidth}") \
        .replace(r"\end{tabularx}", r"\end{tabular*}")
    code = code.replace(r"\begin{tabular*}{\linewidth}{@{}", r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}")
    daten = v[["image_id", "state", "groesse_text", "winkel", "light_id", "drehteller"]].rename(
        columns={"image_id": "bild", "state": "zustand", "groesse_text": "groesse", "light_id": "licht"})
    return Ausgabe(
        "Tabelle", "A_02", "verifikationsbilder", "anhang",
        "Verifikationsbilder für die Messungen auf dem ESP32-S3",
        r"Die 24 Verifikationsbilder aus der Validierung, je Zustand drei Bilder aus drei Szenen und je Kamerawinkel eines, "
        r"alle an der Drehtellerstellung D2. Kamerawinkel (W) und Lichtprofil (L) sind in der Bildkennung enthalten. Die Bilder "
        r"dienen dem Abgleich mit der PC-Referenz und als Bildsatz der Laufzeitmessung.",
        "tab:verifikationsbilder", code, daten.reset_index(drop=True), "Bildkennung, Zustand, Größe, Winkel und Licht", rolle="Anhang")

def kamerakonfiguration(k) -> Ausgabe:
    cfg = k.daten["kamera"]
    st = cfg["camera"]["frozen_status"]
    eintraege = [
        ("Sensor und Board", f"{cfg['camera']['sensor']}, {cfg['camera']['board']}"),
        ("Bildformat", f"{st['frame']} Pixel, {st['pixfmt']}, Bildpuffer im {st['fb_location']}"),
        ("Kamera-Takt", f"{int(st['xclk_hz']) // 1_000_000} MHz"),
        ("Automatische Belichtung (AEC, AEC2)", f"aus ({st['aec']}, {st['aec2']}), Belichtungswert {st['aec_value']}"),
        ("Automatische Verstärkung (AGC)", f"aus ({st['agc']}), Verstärkung {st['agc_gain']}, Obergrenze {st['gainceiling']}"),
        ("Automatischer Weißabgleich (AWB)", f"aus ({st['awb']}), Weißabgleich-Verstärkungen aktiv ({st['awb_gain']})"),
        ("Weißabgleich-Register R, G, B", f"{st['reg_wb_r']}, {st['reg_wb_g']}, {st['reg_wb_b']}"),
        ("Helligkeit, Kontrast, Sättigung, Schärfe", f"{st['brightness']}, {st['contrast']}, {st['saturation']}, {st['sharpness']}"),
        ("Gammakorrektur (raw_gma), Linsenkorrektur (lenc)", f"{st['raw_gma']}, {st['lenc']}"),
        ("Pixelkorrektur weiß (wpc), schwarz (bpc)", f"{st['wpc']}, {st['bpc']}"),
        ("Spiegelung horizontal, vertikal", f"{st['hmirror']}, {st['vflip']}"),
        ("Registerprüfung", "manuelle Register bestätigt (reg_manual_ok = 1), vor und nach jeder Aufnahme verglichen"),
        ("Wartezeiten", f"{str(cfg['acquisition']['turn_settle_s']).replace('.', ',')} s nach dem Drehen, "
                        f"{str(cfg['acquisition']['light_settle_s']).replace('.', ',')} s nach dem Einschalten"),
    ]
    wartezeiten = (rf"\qty{{{cfg['acquisition']['turn_settle_s']}}}{{\second}} nach dem Drehen, "
                   rf"\qty{{{cfg['acquisition']['light_settle_s']}}}{{\second}} nach dem Einschalten")
    zeilen = [[tex(a), wartezeiten if a == "Wartezeiten" else tex(b)] for a, b in eintraege]
    code = tabelle("L{62mm}Y", [kopf("Einstellung"), kopf("Wert")], zeilen)
    return Ausgabe(
        "Tabelle", "A_03", "kamerakonfiguration", "anhang",
        "Eingefrorene Kamerakonfiguration der Datenerfassung",
        r"Eingefrorene Kamerakonfiguration des OV2640 laut Statusmeldung der Kamerafirmware beim Sperren des Datensatzes. "
        r"Werte 0 und 1 stehen für ausgeschaltete beziehungsweise eingeschaltete Funktionen.",
        "tab:kamerakonfiguration", code, pd.DataFrame(eintraege, columns=["einstellung", "wert"]),
        "Kameraeinstellungen aus configuration/dataset_config.json", rolle="Anhang")

def pilot_kandidaten(k) -> Ausgabe:
    p = k.daten["pilot"]
    zeilen, daten = [], []
    stufen = (("Kopftraining", "head_selection"), ("Fine-Tuning", "finetune_selection"), ("Abschlussphase", "final_selection"))
    for i, (stufe, schl) in enumerate(stufen):
        c = pd.DataFrame(p[schl]["all_candidate_scores"])
        c["learning_rate"] = c.get("learning_rate", np.nan)
        best = c.loc[c.mean_val_loss.idxmin()]
        epochen = sorted(c.epoch.unique())
        if i:
            zeilen.append(MITTE)
        zeilen.append(rf"\multicolumn{{7}}{{@{{}}l}}{{\textit{{{stufe}}}: Epochen {', '.join(str(int(e)) for e in epochen)}}} \\")
        if c.learning_rate.isna().all():
            wert = {int(r.epoch): r.mean_val_loss for r in c.itertuples()}
            zellen = [("\\textbf{" + num(wert[e], 4) + "}") if e == int(best.epoch) else num(wert[e], 4) for e in epochen]
            zeilen.append(["wie Fine-Tuning"] + zellen + [""] * (6 - len(zellen)))
            daten += [{"stufe": stufe, "lernrate": np.nan, "epochen": e, "validierungs_bce": wert[e]} for e in epochen]
            continue
        for lr in sorted(c.learning_rate.unique()):
            z = c[c.learning_rate == lr].set_index("epoch").mean_val_loss
            zellen = []
            for e in epochen:
                t = num(z[e], 4)
                if lr == best.learning_rate and e == best.epoch:
                    t = r"\textbf{" + t + "}"
                zellen.append(t)
            zeilen.append([rf"\num{{{lr:.0e}}}".replace("e-0", "e-")] + zellen + [""] * (6 - len(zellen)))
            daten += [{"stufe": stufe, "lernrate": lr, "epochen": int(e), "validierungs_bce": float(z[e])} for e in epochen]
    code = tabelle("Yrrrrrr", [kopf("Lernrate"), kopf("1. Epochenwert", ausrichtung="r"), kopf("2.", ausrichtung="r"),
                               kopf("3.", ausrichtung="r"), kopf("4.", ausrichtung="r"), kopf("5.", ausrichtung="r"),
                               kopf("6.", ausrichtung="r")], zeilen)
    return Ausgabe(
        "Tabelle", "B_01", "pilot_kandidaten", "anhang",
        "Mittlere Validierungs-BCE aller Kandidaten der Pilotstudie",
        r"Mittlere binäre Kreuzentropie auf den Validierungsdaten für alle Kandidaten der Pilotstudie, gewichtet über die drei "
        r"Bildquellen (8~Bit mit \num{0,5}, 4~Bit R und 4~Bit A mit je \num{0,25}), gemittelt über beide Pilotseeds und in der "
        r"Abschlussphase über den FP32- und den QAT-Zweig. Die Spalten "
        r"folgen den in der Zeile über jedem Block genannten Epochenzahlen, fett ist der gewählte Kandidat.",
        "tab:pilot_kandidaten", code, pd.DataFrame(daten), "Validierungs-BCE je Stufe, Lernrate und Epochenzahl", rolle="Anhang")

def qat_export(k) -> Ausgabe:
    q = k.methodik["qat_export"].copy()
    q["bild"] = q.input_variant.map(EINGANG_DE)
    q["o"] = q.input_variant.map({e: i for i, e in enumerate(EINGAENGE)})
    q = q.sort_values(["aufloesung", "o"])
    zeilen = []
    for i, r in enumerate(q.itertuples(index=False)):
        if i == 3:
            zeilen.append(ABSTAND)
        zeilen.append([rf"${r.aufloesung}\times{r.aufloesung}$", r.bild, ganz(r.korrigierte_biaskanaele_je_modell),
                       num(r.max_abweichung_labelgenauigkeit_pp, 2), num(r.max_anteil_abweichender_entscheidungen_prozent, 2)])
    code = tabelle("lYrrr", [kopf("Auflösung"), kopf("Bildquelle"), kopf("korrigierte", "Biaskanäle", ausrichtung="r"),
                             kopf("max. Abweichung", "Genauigkeit in pp", ausrichtung="r"),
                             kopf("max. abweichende", r"Entscheidungen in \%", ausrichtung="r")], zeilen)
    return Ausgabe(
        "Tabelle", "B_02", "qat_export", "anhang",
        "Prüfung der QAT-Exporte",
        r"Abgleich des Keras-QAT-Modells mit der INT8-Datei auf allen 480 Validierungsbildern, größter Wert über die fünf "
        r"Seeds, und Zahl der beim Export korrigierten 32-Bit-Biaswerte je Modell. Abbruchgrenzen: \num{1,0}~pp Unterschied "
        r"in der Labelgenauigkeit und \qty{3}{\percent} abweichende Entscheidungen.",
        "tab:qat_export", code, q.drop(columns=["o"]), "Exportprüfung je Auflösung und Bildquelle",
        rolle="Anhang")

def messseed(k) -> Ausgabe:
    s = k.methodik["seed"].copy()
    zeilen = [[ganz(r.seed), num(r.mittlerer_validierungs_makro_f1_prozent, 2), num(r.abstand_zum_median_pp, 2),
               "ja" if r.gewaehlt else "nein"] for r in s.itertuples(index=False)]
    code = tabelle("Yrrr", [kopf("Seed"), kopf("mittlerer Validierungs-", r"Makro-F1 in \%", ausrichtung="r"),
                            kopf("Abstand zum", "Median in pp", ausrichtung="r"), kopf("gewählt", ausrichtung="r")], zeilen)
    return Ausgabe(
        "Tabelle", "B_03", "messseed", "anhang",
        "Auswahl des Messseeds",
        r"Gewichteter mittlerer Validierungs-Makro-F1-Wert der neun Hauptkonfigurationen je Trainingsseed (8~Bit mit \num{0,5}, "
        r"4~Bit R und 4~Bit A mit je \num{0,25}). Gewählt wird der Seed mit dem Median der fünf Werte, Testdaten gehen nicht ein.",
        "tab:messseed", code, s, "Mittlerer Validierungs-Makro-F1 je Seed", rolle="Anhang")

def int8_je_quelle(k) -> Ausgabe:
    pv = k.int8_je_quelle
    pv = pv[pv.aufloesung == 96].copy()
    pv["o"] = pv.bildquelle.map({e: i for i, e in enumerate(EINGAENGE)})
    pv = pv.sort_values(["o", "verfahren"])
    zeilen, alt = [], None
    for r in pv.itertuples(index=False):
        if alt is not None and r.bildquelle != alt:
            zeilen.append(ABSTAND)
        zeilen.append([EINGANG_DE[r.bildquelle] if r.bildquelle != alt else "", r.verfahren, num(r.validierungs_makro_f1_prozent, 2),
                       num(r.validierungs_bce, 3), r"\textbf{ja}" if r.bevorzugt else "nein"])
        alt = r.bildquelle
    i8 = k.methodik["int8"]
    i8 = i8[i8.aufloesung == 96]
    zeilen.append(r"\midrule")
    for j, r in enumerate(i8.itertuples(index=False)):
        zeilen.append(["gewichtet" if j == 0 else "", r.verfahren, num(r.validierungs_makro_f1_prozent, 2),
                       num(r.validierungs_bce, 3), r"\textbf{ja}" if r.bevorzugt else "nein"])
    code = tabelle("lYrrr", [kopf("Bildquelle"), kopf("INT8-Verfahren"), kopf("Makro-F1", r"in \%", ausrichtung="r"),
                             kopf("binäre", "Kreuzentropie", ausrichtung="r"), kopf("bevorzugt", ausrichtung="r")], zeilen)
    return Ausgabe(
        "Tabelle", "B_04", "int8_auswahl", "anhang",
        "Validierungsbasierte Wahl des INT8-Verfahrens",
        r"Makro-F1-Wert und binäre Kreuzentropie von PTQ und QAT auf den Validierungsdaten, Mittel über fünf Trainingsseeds, "
        r"je Bildquelle und gewichtet über alle drei Bildquellen (8~Bit mit \num{0,5}, 4~Bit R und 4~Bit A mit je \num{0,25}). "
        r"Das je Bildquelle bevorzugte Verfahren bestimmt die Modelle der Dauertests. Testdaten gehen nicht ein.",
        "tab:int8_auswahl", code, pv.drop(columns=["o"]), "Validierungswerte PTQ/QAT je Bildquelle und gewichtet", rolle="Anhang")

def ptq_diagnose(k) -> Ausgabe:
    t = k.ptq_diagnose["vergleich"]
    reihe = ["hauptlauf_fp32", "hauptlauf_ptq", "320_mit_randpixeln", "320_ohne_randpixel", "640_mit_randpixeln"]
    text = {"hauptlauf_fp32": "FP32 (Hauptlauf)", "hauptlauf_ptq": "PTQ (Hauptlauf)",
            "320_mit_randpixeln": "PTQ neu, 320 Bilder wie Hauptlauf", "320_ohne_randpixel": "PTQ neu, ohne Extremwerte",
            "640_mit_randpixeln": "PTQ neu, 640 Bilder"}
    zeilen, alt, daten = [], None, []
    for e in ("4bit_round", "4bit_cut"):
        if alt is not None:
            zeilen.append(ABSTAND)
        for j, kenn in enumerate(reihe):
            r = t[(t.bildquelle == EINGANG_DE[e]) & (t.kennung == kenn)].iloc[0]
            zeilen.append([EINGANG_DE[e] if j == 0 else "", text[kenn], num(r.makro_f1_prozent, 2), num(r.exact_match_prozent, 2),
                           ganz(r.fp_unterlegscheibe), ganz(r.fn_unterlegscheibe), ganz(r.fp_mutter), ganz(r.fp_schraube)])
            daten.append(r.to_dict())
        alt = e
    gk = (r" & & & & \multicolumn{2}{c}{\textbf{Unterlegscheibe}} & \textbf{Mutter} & \textbf{Schraube} \\" + "\n"
          + r"\cmidrule(lr){5-6}\cmidrule(lr){7-7}\cmidrule(l){8-8}")
    code = tabelle("lYrrrrrr", [kopf("Bildquelle"), kopf("Modell"), kopf("Makro-F1", r"in \%", ausrichtung="r"),
                                kopf("Exact Match", r"in \%", ausrichtung="r"), kopf("FP", ausrichtung="r"),
                                kopf("FN", ausrichtung="r"), kopf("FP", ausrichtung="r"), kopf("FP", ausrichtung="r")],
                   zeilen, gruppenkopf=gk, spaltenabstand="4pt")
    rep = k.ptq_diagnose["reproduktion"]
    seed = k.daten["ptq_diagnose"]["konfig"]["seed"]
    return Ausgabe(
        "Tabelle", "B_05", "ptq_diagnose", "anhang",
        "Prüfung der PTQ-Kalibrierung bei 4-Bit-Bildquellen",
        rf"Prüfung der PTQ-Kalibrierung an Seed \num{{{seed}}} auf den 480 Validierungsbildern, aus den Einzelvorhersagen "
        r"berechnet: FP32- und PTQ-Modell des Hauptlaufs sowie neu erzeugte PTQ-Exporte derselben, neu trainierten Gewichte mit der "
        r"Kalibrierung der Hauptserie (320 Trainingsbilder, das erste mit künstlich eingefügten Grauwerten 0 und 255), ohne diese "
        r"Extremwerte und mit 640 Kalibrierbildern. FP und FN: falsch positive und falsch negative Entscheidungen. Größte "
        rf"Abweichung der Ausgaben vom Hauptlauf: neu trainiertes FP32-Modell \num{{{float(rep.max_abs_probability_diff.max()):.6g}}}"
        rf", neuer Standardexport \num{{{k.ptq_reproduktion_ptq_max:.6g}}}. Testdaten wurden nicht verwendet.",
        "tab:ptq_diagnose", code, pd.DataFrame(daten), "Validierungsgüte je Kalibrierbedingung (Diagnose, ein Seed)", rolle="Anhang")

def klassen_pr(k) -> Ausgabe:
    kl = k.klassen_f1.copy()
    zeilen, daten = [], []
    for i, met in enumerate(VERFAHREN):
        if i:
            zeilen.append(ABSTAND)
        for j, bit in enumerate(EINGANG_DE.values()):
            z = kl[(kl.verfahren == met) & (kl.bildquelle == bit)].set_index("klasse")
            werte = []
            for c in KLASSEN:
                r = z.loc[KLASSEN_DE[c]]
                werte += [num(r.praezision_mittel_prozent, 2), num(r.recall_mittel_prozent, 2)]
                daten.append({"verfahren": met, "bildquelle": bit, "objektart": KLASSEN_DE[c],
                              "praezision_prozent": r.praezision_mittel_prozent, "recall_prozent": r.recall_mittel_prozent,
                              "f1_prozent": r.f1_mittel_prozent})
            zeilen.append([met if j == 0 else "", bit] + werte)
    gk = (r" & & \multicolumn{2}{c}{\textbf{Schraube}} & \multicolumn{2}{c}{\textbf{Mutter}} & "
          r"\multicolumn{2}{c}{\textbf{Unterlegscheibe}} \\ \cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(l){7-8}")
    code = tabelle("lYrrrrrr", [kopf("Verfahren"), kopf("Bildquelle")] + [kopf("P", ausrichtung="r"), kopf("R", ausrichtung="r")] * 3,
                   zeilen, gruppenkopf=gk)
    return Ausgabe(
        "Tabelle", "C_01", "klassen_pr", "anhang",
        "Präzision und Recall je Objektart",
        r"Präzision (P) und Recall (R) je Objektart in Prozent auf den Testdaten, Mittel über fünf Trainingsseeds ($96\times96$ Pixel)",
        "tab:klassen_pr", code, pd.DataFrame(daten), "Präzision, Recall und F1 je Konfiguration und Objektart", rolle="Anhang")

def wahrscheinlichkeit(k) -> Ausgabe:
    pr = k.proper.copy()
    zeilen = []
    for i, met in enumerate(VERFAHREN):
        if i:
            zeilen.append(ABSTAND)
        for j, bit in enumerate(EINGANG_DE.values()):
            r = pr[(pr.verfahren == met) & (pr.bildquelle == bit)].iloc[0]
            zeilen.append([met if j == 0 else "", bit, num_pm(r.test_bce_mittel, r.test_bce_sd, 3),
                           num_pm(r.brier_mittel, r.brier_sd, 4)])
    code = tabelle("lYrr", [kopf("Verfahren"), kopf("Bildquelle"), kopf("binäre Kreuzentropie", ausrichtung="r"),
                            kopf("Brier-Score", ausrichtung="r")], zeilen)
    return Ausgabe(
        "Tabelle", "C_02", "wahrscheinlichkeit", "anhang",
        "Binäre Kreuzentropie und Brier-Score auf den Testdaten",
        r"Binäre Kreuzentropie und Brier-Score der Ausgabewahrscheinlichkeiten auf den Testdaten, Mittelwert $\pm$ "
        r"Standardabweichung über fünf Trainingsseeds. Kleinere Werte sind besser.",
        "tab:wahrscheinlichkeit", code, pr, "BCE und Brier-Score je Konfiguration",
        rolle="Anhang")

def entscheidungswechsel(k) -> Ausgabe:
    n_test = int(k.daten["lauf"][96].vorhersagen.image_id.nunique())
    fl = k.entscheidungswechsel.copy()
    reihen = (("FP32", "PTQ"), ("FP32", "QAT"), ("PTQ", "QAT"))
    zeilen = []
    for i, (a, b) in enumerate(reihen):
        if i:
            zeilen.append(ABSTAND)
        for j, bit in enumerate(EINGANG_DE.values()):
            r = fl[(fl.referenz == a) & (fl.verglichen == b) & (fl.bildquelle == bit)].iloc[0]
            zeilen.append([f"{a} $\\rightarrow$ {b}" if j == 0 else "", bit, num(r.geaenderte_labelentscheidungen_prozent, 2),
                           num(r.geaenderte_zustandsvorhersagen_prozent, 2), num(r.richtig_zu_falsch_labelentscheidungen, 1),
                           num(r.falsch_zu_richtig_labelentscheidungen, 1), num(r.mittlere_wahrscheinlichkeitsaenderung, 3)])
    code = tabelle("lYrrrrr", [kopf("Vergleich"), kopf("Bildquelle"), kopf("geänderte", r"Labels in \%", ausrichtung="r"),
                               kopf("geänderte", r"Zustände in \%", ausrichtung="r"), kopf("richtig", r"$\rightarrow$ falsch", ausrichtung="r"),
                               kopf("falsch", r"$\rightarrow$ richtig", ausrichtung="r"), kopf("mittlere", r"$|\Delta p|$", ausrichtung="r")],
                   zeilen, spaltenabstand="4pt")
    return Ausgabe(
        "Tabelle", "C_03", "entscheidungswechsel", "anhang",
        "Entscheidungswechsel zwischen FP32, PTQ und QAT",
        rf"Entscheidungswechsel zwischen zwei Modellen derselben Bildquelle auf den \num{{{n_test}}} Testbildern, Mittel über fünf Seeds: Anteil "
        rf"geänderter Labelentscheidungen (\num{{{n_test * len(KLASSEN)}}} je Seed) und Zustandsvorhersagen, Zahl der Labelentscheidungen je Seed, die "
        r"von richtig zu falsch beziehungsweise umgekehrt wechseln, und mittlere absolute Änderung der Wahrscheinlichkeiten.",
        "tab:entscheidungswechsel", code, fl, "Wechselraten und Richtung der Wechsel", rolle="Anhang")

def kreuz_absolut(k) -> Ausgabe:
    a = k.kreuzbetrieb["absolut"].copy()
    zeilen = []
    gruppen = k.kreuzbetrieb["f1"][["wechsel", "gruppe"]].drop_duplicates().itertuples(index=False)
    for i, (w, titel) in enumerate(gruppen):
        if i:
            zeilen.append(MITTE)
        zeilen.append(rf"\multicolumn{{7}}{{@{{}}l}}{{\textit{{{tex(titel)}}}}} \\")
        for met in VERFAHREN:
            z = a[(a.wechsel == w) & (a.verfahren == met)].set_index("betrieb")
            reg, kr, eig = (z.loc["regulär (Trainingsbittiefe)"], z.loc["Kreuzbetrieb"], z.loc["eigenes Training auf Zielbittiefe"])
            zeilen.append([met, num(reg.makro_f1_mittel_prozent, 2), num_pm(kr.makro_f1_mittel_prozent, kr.makro_f1_sd_pp, 2),
                           num(eig.makro_f1_mittel_prozent, 2), num(reg.exact_match_mittel_prozent, 2),
                           num_pm(kr.exact_match_mittel_prozent, kr.exact_match_sd_pp, 2), num(eig.exact_match_mittel_prozent, 2)])
    gk = (r" & \multicolumn{3}{c}{\textbf{Makro-F1 in \%}} & \multicolumn{3}{c}{\textbf{Exact Match in \%}} \\ "
          r"\cmidrule(lr){2-4}\cmidrule(l){5-7}")
    code = tabelle("Yrrrrrr", [kopf("Verfahren"), kopf("regulär", ausrichtung="r"), kopf("Kreuzbetrieb", ausrichtung="r"),
                               kopf("eigenes", "Training", ausrichtung="r"), kopf("regulär", ausrichtung="r"),
                               kopf("Kreuzbetrieb", ausrichtung="r"), kopf("eigenes", "Training", ausrichtung="r")],
                   zeilen, gruppenkopf=gk, spaltenabstand="4pt")
    return Ausgabe(
        "Tabelle", "C_04", "kreuz_absolut", "anhang",
        "Absolute Klassifikationsgüte im Kreuzbetrieb",
        r"Makro-F1-Wert und Exact-Match-Rate im regulären Betrieb, im Kreuzbetrieb (Mittelwert $\pm$ Standardabweichung über "
        r"fünf Seeds) und mit einem eigens auf der Bildquelle der Bilder trainierten Modell",
        "tab:kreuz_absolut", code, a, "Absolutwerte je Richtung, Verfahren und Betrieb", rolle="Anhang")

def effekte_128(k) -> Ausgabe:
    q = k.aufloesung["effekte"].copy()
    zeilen = []
    letzte = None
    for r in q.itertuples(index=False):
        if letzte is not None and r.ziel != letzte:
            zeilen.append(ABSTAND)
        ziel = "QAT/PTQ" if r.ziel == "INT8-Verfahren" else r.ziel          # wie in Tabelle 4.4
        kontrast = r.kontrast.replace(" gegenüber ", " − ").replace("4 Bit R", "R").replace("4 Bit A", "A")
        zeilen.append([tex(ziel) if r.ziel != letzte else "", tex(kontrast), num(r.delta_96_pp, 2, True), _kurz(r.einordnung_96),
                       num(r.delta_128_pp, 2, True) + f" [{num(r.ki95_unten_128_pp, 2, True)}; {num(r.ki95_oben_128_pp, 2, True)}]",
                       f"[{num(r.ki90_unten_128_pp, 2, True)}; {num(r.ki90_oben_128_pp, 2, True)}]", _kurz(r.einordnung_128)])
        letzte = r.ziel
    gk = (r" & & \multicolumn{2}{c}{\textbf{$96\times96$}} & \multicolumn{3}{c}{\textbf{$128\times128$}} \\ "
          r"\cmidrule(lr){3-4}\cmidrule(l){5-7}")
    code = tabelle("lYrlrcl", [kopf("Ziel"), kopf("Kontrast"), kopf(r"$\Delta$ in pp", ausrichtung="r"), kopf("Einordnung"),
                               kopf(r"$\Delta$ in pp", r"(95-\%-Intervall)", ausrichtung="r"),
                               kopf(r"90-\%-Intervall", "in pp", ausrichtung="c"), kopf("Einordnung")],
                   zeilen, gruppenkopf=gk, spaltenabstand="2.6pt").replace(r"\footnotesize", r"\scriptsize", 1)
    q["einordnung_96_kurz"] = q.einordnung_96.map(_kurz)
    q["einordnung_128_kurz"] = q.einordnung_128.map(_kurz)
    return Ausgabe(
        "Tabelle", "C_05", "effekte_128", "anhang",
        r"Quantisierungseffekte bei $96\times96$ und $128\times128$ Pixeln",
        r"Gepaarte Effekte der Eingangs- und Modellquantisierung auf den Makro-F1-Wert bei beiden Auflösungen, Aufbau wie "
        r"\cref{tab:kontraste}. Einordnung nach \cref{tab:einordnung}.",
        "tab:effekte_128", code, q, "Kontraste bei 96 und 128 Pixeln",
        rolle="Anhang")

def modelldatei(k) -> Ausgabe:
    z = k.ressourcen["datei"]
    if z is None:
        fail("Zusammensetzung der Modelldateien nicht verfügbar")
    alle_q = z.copy()
    spalten_g = ["datei_bytes", "tensordaten_bytes", "quantisierungsparameter_bytes", "tensornamen_bytes", "uebrige_struktur_bytes"]
    gleich = all((g[spalten_g].nunique() <= 1).all() for _, g in alle_q.groupby("verfahren"))
    z = z[z.bildquelle == "8 Bit"].copy()
    zeilen = [[r.verfahren, ganz(r.datei_bytes), ganz(r.tensordaten_bytes), ganz(r.quantisierungsparameter_bytes),
               ganz(r.tensornamen_bytes), ganz(r.uebrige_struktur_bytes)] for r in z.itertuples(index=False)]
    code = tabelle("Yrrrrr", [kopf("Verfahren"), kopf("Datei", ausrichtung="r"), kopf("Gewichte", "und Bias", ausrichtung="r"),
                              kopf("Quantisierungs-", "parameter", ausrichtung="r"), kopf("Tensor-", "namen", ausrichtung="r"),
                              kopf("übrige", "Struktur", ausrichtung="r")], zeilen)
    return Ausgabe(
        "Tabelle", "C_06", "modelldatei", "anhang",
        "Zusammensetzung der Modelldateien",
        r"Zusammensetzung der gemessenen Modelldateien des Messseeds in Byte, aus dem TensorFlow-Lite-Format ausgelesen. "
        r"Quantisierungsparameter: Skalierungsfaktoren und Nullpunkte je Tensor beziehungsweise Kanal."
        + (" Die 4-Bit-Modelle sind gleich aufgebaut." if gleich else " Die 4-Bit-Modelle weichen davon ab (siehe Daten)."),
        "tab:modelldatei", code, z, "Bytes je Bestandteil",
        rolle="Anhang")

def pc_mcu(k) -> Ausgabe:
    m = k.mcu_messungen.copy()
    gruppen = [(96, "Hauptmessung", r"$96\times96$, Hauptmessung"),
               (96, "Kreuzbetrieb", r"$96\times96$, Kreuzbetrieb"),
               (96, "SRAM-Zusatz", r"$96\times96$, Arena im SRAM"),
               (96, "Fehlerdiffusion", r"$96\times96$, Fehlerdiffusion"),
               (128, "Hauptmessung", r"$128\times128$, Hauptmessung")]
    zeilen, daten = [], []
    for aufl, rolle, text in gruppen:
        t = m[(m.aufloesung == aufl) & (m.rolle == rolle)]
        fp = t[t.messung.str.contains("fp32")]
        i8 = t[~t.messung.str.contains("fp32")]
        maxfp = float(fp.pc_mcu_max_abs_diff.max()) if len(fp) else float("nan")
        maxi8 = float(i8.pc_mcu_max_abs_diff.max()) if len(i8) else float("nan")
        zeilen.append([text, ganz(len(t)), ganz(int(t.n_aufrufe.sum())), ganz(int(t.pc_mcu_decision_mismatches.sum())),
                       "--" if maxfp != maxfp else rf"\num{{{maxfp:.1e}}}",
                       "--" if maxi8 != maxi8 else (r"\num{0}" if maxi8 == 0 else rf"\num{{{maxi8:.1e}}}")])
        daten.append({"aufloesung": aufl, "rolle": rolle, "messungen": len(t), "aufrufe": int(t.n_aufrufe.sum()),
                      "abweichende_entscheidungen": int(t.pc_mcu_decision_mismatches.sum()),
                      "max_abweichung_fp32": maxfp, "max_abweichung_int8": maxi8})
    code = tabelle("Yrrrrr", [kopf("Messreihe"), kopf("Konfi-", "gurationen", ausrichtung="r"), kopf("Aufrufe", ausrichtung="r"),
                              kopf("abweichende", "Entscheidungen", ausrichtung="r"),
                              kopf(r"max. $|\Delta p|$", "FP32", ausrichtung="r"), kopf(r"max. $|\Delta p|$", "INT8", ausrichtung="r")],
                   zeilen)
    return Ausgabe(
        "Tabelle", "C_07", "pc_mcu", "anhang",
        "Abgleich aller Messungen auf dem ESP32-S3 mit der PC-Referenz",
        r"Abgleich aller Messkonfigurationen auf dem ESP32-S3 mit den Referenzausgaben vom Entwicklungsrechner: Zahl der "
        r"Konfigurationen und Aufrufe, abweichende Entscheidungen und größte absolute Abweichung der Ausgaben getrennt für "
        r"FP32- und INT8-Modelle. Tensor-Arena im PSRAM, sofern nicht anders angegeben. Im Kreuzbetrieb laufen die unveränderten Modelldateien mit der jeweils anderen Bildquelle. "
        r"Werte je Messung in den Daten zur Tabelle.",
        "tab:pc_mcu", code, m, "Abgleich und Zeiten je Messung (alle Messungen einzeln)", rolle="Anhang")

def clipping_teile(k) -> Ausgabe:
    t = k.perzentil["teile"].copy()
    zeilen = [[ganz(r.anzahl_teile), ganz(r.n_bilder), num(r.p1_p99_abgeschnitten_prozent, 2), num(r.p05_p995_abgeschnitten_prozent, 2)]
              for r in t.itertuples(index=False)]
    code = tabelle("Yrrr", [kopf("Bauteile im Bild"), kopf("Bilder", ausrichtung="r"),
                            kopf(r"abgeschnitten in \%", "global P1--P99", ausrichtung="r"),
                            kopf(r"abgeschnitten in \%", "global P0,5--P99,5", ausrichtung="r")], zeilen)
    return Ausgabe(
        "Tabelle", "C_09", "clipping_teile", "anhang",
        "Abgeschnittene Pixel nach Zahl der Bauteile",
        r"Anteil der Pixel außerhalb der globalen Perzentilgrenzen in Abhängigkeit von der Zahl der Bauteile im Bild "
        r"(Trainings- und Validierungsbilder). Beim festen Wertebereich 0 bis 255 wird kein Pixel abgeschnitten.",
        "tab:clipping_teile", code, t, "Abgeschnittener Anteil je Bauteilzahl",
        rolle="Anhang")

def zustand_nenngroesse_guete(k) -> Ausgabe:
    z = k.guete_groesse["zustand_groesse"]
    zeilen, daten = [], []
    zustaende = list(dict.fromkeys(z.belegungszustand))
    for i, zu in enumerate(zustaende):
        if i:
            zeilen.append(ABSTAND)
        teil = z[z.belegungszustand == zu]
        for j, gr in enumerate([g for g in ["–", "M2", "M3", "M4", "M5"] if (teil.nenngroesse == g).any()]):
            werte = []
            for schl in EINGAENGE:
                for met in VERFAHREN:
                    r = teil[(teil.nenngroesse == gr) & (teil.eingabe_schluessel == schl) & (teil.verfahren == met)].iloc[0]
                    werte.append(num(r.exact_match_mittel_prozent, 1))
                    daten.append({"belegungszustand": zu, "nenngroesse": GROESSE_TEXT[gr], "bildquelle": BIT[schl],
                                  "verfahren": met, "bilder": int(r.bilder), "szenen": int(r.szenen),
                                  "exact_match_mittel_prozent": r.exact_match_mittel_prozent,
                                  "exact_match_sd_pp": r.exact_match_sd_pp})
            n = int(teil[teil.nenngroesse == gr].bilder.iloc[0])
            zeilen.append([zu if j == 0 else "", "--" if gr == "–" else gr, ganz(n)] + werte)
    gk = (r" & & & \multicolumn{3}{c}{\textbf{8 Bit}} & \multicolumn{3}{c}{\textbf{4 Bit R}} & \multicolumn{3}{c}{\textbf{4 Bit A}} \\ "
          r"\cmidrule(lr){4-6}\cmidrule(lr){7-9}\cmidrule(l){10-12}")
    code = tabelle("lYrrrrrrrrrr", [kopf("Zustand"), kopf("Größe"), kopf("Bilder", ausrichtung="r")]
                   + [kopf(m, ausrichtung="r") for m in VERFAHREN] * 3, zeilen, gruppenkopf=gk, spaltenabstand="3pt")
    return Ausgabe(
        "Tabelle", "C_10", "zustand_nenngroesse_guete", "anhang",
        "Exact-Match-Rate je Belegungszustand und Nenngröße",
        r"Exact-Match-Rate in Prozent je Belegungszustand und Nenngröße auf den Testdaten ($96\times96$ Pixel), Mittel über "
        r"fünf Trainingsseeds. Jede Kombination mit Objekten beruht auf genau einer Testszene mit 15 Bildern.",
        "tab:zustand_nenngroesse", code, pd.DataFrame(daten),
        "Exact Match je Belegungszustand, Nenngröße, Bildquelle und Verfahren mit SD über Seeds", rolle="Anhang")

def nenngroesse_128(k) -> Ausgabe:
    code, df = em_je_groesse_tabelle(k.guete_groesse["groesse"], 128)
    return Ausgabe(
        "Tabelle", "C_11", "nenngroesse_128", "anhang",
        "Exact-Match-Rate je Nenngröße bei 128 × 128 Pixeln",
        r"Exact-Match-Rate in Prozent je Nenngröße auf den Testdaten bei $128\times128$ Pixeln, Mittel über fünf "
        r"Trainingsseeds. Werte für $96\times96$ Pixel in \cref{tab:nenngroesse}.",
        "tab:nenngroesse_128", code, df, "Exact Match je Nenngröße bei 128 × 128", rolle="Anhang")

def schwellen(k) -> Ausgabe:
    from .tabellen import KURZ as KURZ_T, _kurz_quelle
    KUERZER = {"relevant": "relevant", "nachweisbar": "nachw.", "äquivalent": "äquiv.", "unentschieden": "unentsch."}
    q = k.einordnung_schwellen
    spalten = [c for c in q.columns if c.startswith("einordnung_")]
    zeilen, letzt = [], None
    for r in q.itertuples(index=False):
        if letzt is not None and r.ziel != letzt:
            zeilen.append(ABSTAND)
        zeilen.append([tex(r.ziel) if r.ziel != letzt else "", tex(_kurz_quelle(r.kontrast)), num(r.delta_pp, 2, True),
                       ki(r.ki90_unten_pp, r.ki90_oben_pp)]
                      + [KUERZER[KURZ_T[getattr(r, c)]] for c in spalten] + [num(r.kleinste_schwelle_fuer_aequivalenz_pp, 2)])
        letzt = r.ziel
    werte = [c.replace("einordnung_", "").replace("pp", "").replace("_", ",") for c in spalten]
    gk = (r" & & & & \multicolumn{3}{c}{\textbf{Einordnung bei $\delta$ =}} & \\ " + "\n"
          + r"\cmidrule(lr){5-7}")
    code = tabelle("lYrclllr", [kopf("Ziel"), kopf("Vergleich"), kopf(r"$\Delta$ in pp", ausrichtung="r"),
                                kopf(r"90-\%-Intervall", "in pp", ausrichtung="c")]
                   + [kopf(rf"\num{{{w}}}~pp") for w in werte]
                   + [kopf(r"äquivalent", r"ab $\delta$ in pp", ausrichtung="r")],
                   zeilen, gruppenkopf=gk, spaltenabstand="2.6pt").replace(r"\footnotesize", r"\scriptsize", 1)
    return Ausgabe(
        "Tabelle", "C_13", "relevanzschwelle", "anhang",
        "Einordnung der Makro-F1-Kontraste bei anderen Relevanzschwellen",
        r"Einordnung der Kontraste aus \cref{tab:kontraste} bei Relevanzschwellen $\delta$ von "
        + ", ".join(rf"\num{{{w}}}" for w in werte[:-1]) + rf" und \num{{{werte[-1]}}}~Prozentpunkten "
        r"(Regel nach \cref{tab:einordnung}, Intervalle unverändert, nachw.: nachweisbar, äquiv.: "
        r"äquivalent, unentsch.: unentschieden). Letzte Spalte: kleinste "
        r"Schwelle, ab der der Kontrast als praktisch äquivalent gälte (größerer Betrag der beiden 90-\%-Grenzen).",
        "tab:relevanzschwelle", code, q, "Einordnung bei 0,5, 1 und 2 pp", rolle="Anhang")

def fehler_szenen(k) -> Ausgabe:
    t = k.fehler_szenen["szenen"]
    grenze = 5.0
    t = t[(t.fehler_fp32_qat_prozent >= grenze) & (t.belegungszustand != "S000")]
    zeilen = []
    for r in t.itertuples(index=False):
        zeilen.append([r.belegungszustand, r.nenngroesse, r.platzierung]
                      + [num((getattr(r, f"fehler_{e}_FP32_prozent") + getattr(r, f"fehler_{e}_QAT_prozent")) / 2, 0)
                         for e in ("8bit", "4bit_round", "4bit_cut")]
                      + [num(getattr(r, f"fehler_{e}_PTQ_prozent"), 0) for e in ("8bit", "4bit_round", "4bit_cut")]
                      + [tex(r.haeufigste_fehlart) + f" ({num(r.anteil_haeufigste_fehlart_prozent, 0)}\\,\\%)",
                         f"{r.lichtprofil_mit_meisten_fehlern} ({num(r.fehler_bei_diesem_licht_prozent, 0)}\\,\\%)"])
    gk = (r" & & & \multicolumn{3}{c}{\textbf{FP32 und QAT}} & \multicolumn{3}{c}{\textbf{PTQ}} & & \\ " + "\n"
          + r"\cmidrule(lr){4-6}\cmidrule(lr){7-9}")
    code = tabelle("lllrrrrrrYl", [kopf("Zustand"), kopf("Größe"), kopf("Platz."), kopf("8 Bit", ausrichtung="r"),
                                    kopf("R", ausrichtung="r"), kopf("A", ausrichtung="r"), kopf("8 Bit", ausrichtung="r"),
                                    kopf("R", ausrichtung="r"), kopf("A", ausrichtung="r"),
                                    kopf("Häufigster Fehler", "(FP32 und QAT)"), kopf("Licht mit den", "meisten Fehlern")],
                   zeilen, gruppenkopf=gk, spaltenabstand="2.6pt").replace(r"\footnotesize", r"\scriptsize", 1)
    return Ausgabe(
        "Tabelle", "C_14", "fehler_szenen", "anhang",
        "Testszenen mit den meisten Fehlentscheidungen",
        rf"Testszenen, in denen unter FP32 und QAT mindestens \num{{{grenze:g}}}~\% der Bilder falsch erkannt werden, Anteil "
        r"falscher Zustandsvorhersagen (1 $-$ Exact Match) in Prozent, Mittel über fünf Seeds und 15 Bilder je Szene. "
        r"Häufigster Fehler: häufigste falsche Zustandsvorhersage und ihr Anteil an allen Fehlern unter FP32 und QAT. Licht: "
        r"Lichtprofil mit der höchsten Fehlerrate unter FP32 und QAT (je Szene drei Bilder pro Lichtprofil). Alle "
        + str(len(k.fehler_szenen["szenen"])) + r" Testeinheiten in \texttt{fehler\_je\_testszene.csv}.",
        "tab:fehler_szenen", code, t, "Testszenen mit den meisten Fehlern", rolle="Anhang")

def alle(k) -> list:
    return [zustand_groesse(k), verifikationsbilder(k), kamerakonfiguration(k), pilot_kandidaten(k), qat_export(k),
            messseed(k), int8_je_quelle(k), ptq_diagnose(k), klassen_pr(k), wahrscheinlichkeit(k), entscheidungswechsel(k),
            zustand_nenngroesse_guete(k), kreuz_absolut(k), effekte_128(k), nenngroesse_128(k), modelldatei(k), pc_mcu(k),
            clipping_teile(k), schwellen(k), fehler_szenen(k)]