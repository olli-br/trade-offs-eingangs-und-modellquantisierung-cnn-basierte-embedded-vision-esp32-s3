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
#   06_Ergebnisse/05_Auswertung/src/kameratest_ausgaben.py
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
import io
import numpy as np
import pandas as pd
from PIL import Image
from .basis import EINGANG_DE, anzeige, fail
from .k11_kameratest import kamera_anzeige, teil
from .latexhilfe import ABSTAND, Ausgabe, MITTE, ganz, kopf, num, tabelle, tex, zahltext

ORDNER_BILD = "02_Abbildungen/04_Ergebnisse"
FARBE = {"8qat": "THWSdark", "4rqat": "THWSorange", "4cqat": "AkzentBlau"}
REIHE = ["8qat", "4rqat", "4cqat"]
GRUPPEN = [(96, "PSRAM", "Arena im PSRAM"), (96, "SRAM", "Arena im SRAM"), (128, "PSRAM", r"$128\times128$")]

def _png(im: Image.Image) -> bytes:
    puffer = io.BytesIO()
    im.save(puffer, format="PNG", optimize=True)
    return puffer.getvalue()

def _name(aufl, ort, kern):
    return ("128_" if aufl == 128 else "") + kern + ("_sram" if ort == "SRAM" else "")

def _haupt(k):
    z = k.kameratest
    return z[z.rolle == "Hauptlauf"].set_index("variante")

def dauertests(k) -> Ausgabe:
    dt = k.dauertest
    kt = _haupt(k)
    daten, zeilen = [], []
    for test, quelle in (("Inferenz", "gespeicherte Bilder"), ("Kamera", "Kamera")):
        if test == "Kamera":
            zeilen.append(MITTE)
        for gi, (aufl, ort, gtext) in enumerate(GRUPPEN):
            for j, kern in enumerate(REIHE):
                if test == "Inferenz":
                    r = dt[(dt.aufloesung == aufl) & (dt.arena_ort == ort) & (dt.variante.str.split("_").str[0] == kern)].iloc[0]
                    zyklen, fehler, neu, dauer = int(r.zyklen), int(r.fehlerereignisse), int(r.bootvorgaenge - 1), r.mittlere_zyklusdauer_ms
                    zusatz = "--"
                else:
                    r = kt.loc[_name(aufl, ort, kern)]
                    zyklen = int(r.zyklen)
                    fehler = int(r.kamerafehler + r.crc_fehler + r.zyklusluecken + r.registerabweichungen + r.heap_integritaet_fehler)
                    neu, dauer = int(r.neustart_oder_panic), 1000 * r.dauer_s / r.zyklen
                    zusatz = num(r.anteil_wie_erwartet_prozent, 2)
                daten.append({"test": test, "aufloesung": aufl, "arena": ort, "konfiguration": anzeige(kern), "zyklen": zyklen,
                              "fehler": fehler, "neustarts": neu, "zyklusdauer_ms": dauer,
                              "entscheidungen_wie_szene_prozent": None if test == "Inferenz" else r.anteil_wie_erwartet_prozent})
                zeilen.append([test if gi == 0 and j == 0 else "", gtext if j == 0 else "", tex(anzeige(kern)), ganz(zyklen),
                               ganz(fehler), ganz(neu), num(dauer, 1), zusatz])
            if gi < 2:
                zeilen.append(ABSTAND)
    code = tabelle("llYrrrrr",
                   [kopf("Dauertest"), kopf("Bedingung"), kopf("Konfiguration"), kopf("Zyklen", "in 30 min", ausrichtung="r"),
                    kopf("Fehler", ausrichtung="r"), kopf("Neu-", "starts", ausrichtung="r"),
                    kopf("Zyklus-", "dauer in ms", ausrichtung="r"), kopf("Entscheidung", r"wie Szene in \%", ausrichtung="r")],
                   zeilen, spaltenabstand="2.2pt")
    return Ausgabe(
        "Tabelle", "04_15", "dauertests", "zusatz",
        "Ergebnisse der Dauertests",
        r"Ergebnisse der 30-minütigen Dauertests auf dem ESP32-S3 mit den drei QAT-Konfigurationen, jeweils mit der "
        r"Tensor-Arena im PSRAM, im internen SRAM und bei $128\times128$ Pixeln. Inferenz: gespeicherte Verifikationsbilder, "
        r"Fehler sind fehlgeschlagene Aufrufe oder nicht endliche Ausgaben. Kamera: vollständige Kette mit laufender Kamera "
        r"(Hauptlauf), Fehler sind Kamera- und Prüfsummenfehler, Lücken in der Zyklusfolge, geänderte Kameraregister und "
        r"Heapfehler. Zyklusdauer: Dauer des Dauerbetriebs geteilt durch die Zahl der Zyklen. Entscheidung wie Szene: Anteil der "
        r"Zyklen, in denen alle drei Entscheidungen dem Belegungszustand der Szene entsprechen. Der Inferenz-Dauertest gleicht "
        r"die Entscheidungen nicht ab (--), die Übereinstimmung mit der PC-Referenz zeigt \cref{tab:pc_mcu}.",
        "tab:dauertests", code, pd.DataFrame(daten), "Zyklen, Fehler, Neustarts und Zyklusdauer aller Dauertests", rolle="Zusatz")

ZEILEN_ZEITEN = [
    ("capture_us", "Warten auf das Kamerabild"),
    ("preprocess_us", "Zuschnitt und Lanczos-Verkleinerung"),
    ("input_us", "Befüllen des Eingabetensors"),
    ("invoke_us", "Inferenz"),
    ("total_us", "Eingabe, Inferenz, Entscheidung"),
    ("verarbeitung_us", "Verarbeitung eines Bildes"),
    ("cycle_us", "Zyklus bis zur Entscheidung"),
]

def zeiten(k) -> Ausgabe:
    z = k.kameratest_zeiten
    vs = [_name(a, o, kern) for a, o, _ in GRUPPEN for kern in REIHE]
    zeilen, daten = [], []
    for spalte, text in ZEILEN_ZEITEN:
        if spalte == "input_us":
            zeilen.append(MITTE)
        zelle = [text]
        for v in vs:
            r = z[(z.variante == v) & (z.messgroesse == spalte)]
            if r.empty:
                fail(f"Kamera-Dauertest {v}: Teilschritt {spalte} fehlt")
            r = r.iloc[0]
            zelle.append(num(r.median_ms, 2))
            daten.append({"variante": v, "messgroesse": spalte, "bezeichnung": text, "median_ms": r.median_ms,
                          "p95_ms": r.p95_ms, "minimum_ms": r.minimum_ms, "maximum_ms": r.maximum_ms, "n": int(r.n)})
        zeilen.append(zelle)
    gk = (" & " + " & ".join(rf"\multicolumn{{3}}{{c}}{{\textbf{{{g}}}}}" for _, _, g in GRUPPEN) + r" \\" + "\n"
          + r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(l){8-10}")
    koepfe = [kopf("Median in ms", ausrichtung="l")] + [kopf(x, ausrichtung="r") for _ in GRUPPEN for x in ("8 Bit", "R", "A")]
    code = tabelle("Y" + "r" * 9, koepfe, zeilen, gruppenkopf=gk, spaltenabstand="3pt")
    return Ausgabe(
        "Tabelle", "04_16", "kameratest_zeiten", "zusatz",
        "Laufzeiten der Teilschritte im Kamera-Dauertest",
        r"Median der Teilschritte im 30-minütigen Kamera-Dauertest (Hauptlauf) auf dem ESP32-S3 für die drei QAT-Konfigurationen "
        r"8~Bit, 4~Bit R und 4~Bit A. Das Befüllen des Eingabetensors enthält die Grauwertquantisierung. Verarbeitung eines "
        r"Bildes: Zyklus ohne die Wartezeit auf das Kamerabild. 95.~Perzentile, Minima und Maxima in den Daten zur Tabelle. "
        r"Die Datenübertragung an den Entwicklungsrechner liegt außerhalb aller angegebenen Zeiten.",
        "tab:kameratest_zeiten", code, pd.DataFrame(daten), "Median, P95, Minimum und Maximum je Teilschritt und Lauf", rolle="Zusatz")

def zeitanteile(k) -> Ausgabe:
    z = k.kameratest_zeiten
    segmente = [("capture_us", "Warten auf das Kamerabild", "MidGray!35"),
                ("preprocess_us", "Zuschnitt und Lanczos", "THWSdark!55"),
                ("total_us", "Eingabe, Inferenz, Entscheidung", "THWSorange"),
                ("ausgabe", "Ausgabe der Zykluszeile", "AkzentBlau!55")]
    vs = [(a, o, kern) for a, o, _ in GRUPPEN for kern in REIHE]
    wert = {}
    for a, o, kern in vs:
        v = _name(a, o, kern)
        m = {r.messgroesse: r.median_ms for r in z[z.variante == v].itertuples(index=False)}
        for s_ in ("capture_us", "preprocess_us", "total_us", "cycle_us", "periode_us"):
            if s_ not in m:
                fail(f"Kamera-Dauertest {v}: Teilschritt {s_} fehlt")
        wert[v] = {"capture_us": m["capture_us"], "preprocess_us": m["preprocess_us"], "total_us": m["total_us"],
                   "ausgabe": max(m["periode_us"] - m["cycle_us"], 0.0), "zyklus_ms": m["cycle_us"],
                   "periode_ms": m["periode_us"]}
    pos, labels, y = [], [], 0.0
    for gi, (a, o, gtext) in enumerate(GRUPPEN):
        for kern in REIHE:
            pos.append((_name(a, o, kern), y))
            labels.append((y, f"{tex(anzeige(kern).replace(' · QAT', ''))}"))
            y -= 1.0
        y -= 0.6
    gruppen_mitte = []
    for gi, (a, o, gtext) in enumerate(GRUPPEN):
        ys = [p_ for (v, p_) in pos if teil(v)[0] == a and teil(v)[1] == o]
        gruppen_mitte.append((sum(ys) / len(ys), gtext))
    ymin, ymax = y + 0.6 - 0.7, 0.7
    code = [r"\begin{tikzpicture}",
            r"\begin{axis}[xbar stacked, bar width=2.6mm, width=118mm, height=62mm, scale only axis, xmin=0, xmax=850,"
            rf" ymin={zahltext(ymin, 2)}, ymax={zahltext(ymax, 2)}, ytick=\empty,"
            r" xlabel={Median in ms}, xmajorgrids, grid style={draw=MidGray!25}, axis lines*=left, axis y line=none,"
            r" tick label style={font=\scriptsize}, label style={font=\footnotesize}, /pgf/number format/use comma,"
            r" /pgf/number format/1000 sep={\,}, legend columns=2, legend style={draw=none, fill=none, font=\scriptsize,"
            r" at={(0.5,1.02)}, anchor=south, /tikz/every even column/.append style={column sep=5mm}}, legend cell align=left,"
            r" clip=false]"]
    for spalte, text, farbe in segmente:
        pts = " ".join(f"({zahltext(wert[v][spalte], 3)},{zahltext(p_, 1)})" for v, p_ in pos)
        code.append(rf"\addplot[fill={farbe}, draw=white, line width=0.3pt] coordinates {{{pts}}};")
        code.append(rf"\addlegendentry{{{text}}}")
    for p_, t in labels:
        code.append(rf"\node[anchor=east, font=\scriptsize] at (axis cs:0,{zahltext(p_, 1)}) {{{t}\,}};")
    for m, gtext in gruppen_mitte:
        code.append(rf"\node[anchor=east, font=\scriptsize\bfseries, align=right, text width=17mm] at (axis cs:-92,{zahltext(m, 2)}) {{{gtext}}};")
    code += [r"\end{axis}", r"\end{tikzpicture}", ""]
    daten = pd.DataFrame([{"variante": v, "konfiguration": kamera_anzeige(v),
                           "warten_ms": wert[v]["capture_us"], "zuschnitt_lanczos_ms": wert[v]["preprocess_us"],
                           "eingabe_inferenz_entscheidung_ms": wert[v]["total_us"], "ausgabe_ms": wert[v]["ausgabe"],
                           "zyklus_ms": wert[v]["zyklus_ms"], "abstand_zweier_zyklen_ms": wert[v]["periode_ms"]}
                          for v, _ in pos])
    return Ausgabe(
        "Abbildung", "04_06", "Kamera_Zeitanteile", "zusatz",
        "Zeitanteile eines Zyklus im Kamera-Dauertest",
        r"Median der Teilschritte eines Zyklus im Kamera-Dauertest (Hauptlauf) für die drei QAT-Konfigurationen bei "
        r"$96\times96$ Pixeln mit Tensor-Arena im PSRAM oder SRAM und bei $128\times128$ Pixeln. Ausgabe der Zykluszeile: "
        r"Abstand zweier Zyklen minus Zyklusdauer, also vor allem die serielle Übertragung an den Entwicklungsrechner.",
        "fig:kameratest_zeitanteile", "\n".join(code), daten, "Median je Teilschritt und Konfiguration", rolle="Zusatz")

def _fehler_objekte_text(z) -> str:
    """Welche Objektarten von Fehlentscheidungen betroffen sind, aus den Zyklusdaten aller Läufe."""
    namen = {"schraube": "die Schraube", "mutter": "die Mutter", "scheibe": "die Unterlegscheibe"}
    betroffen = [namen[o] for o in namen if int(z[f"fehlentscheidungen_{o}"].sum()) > 0]
    if not betroffen:
        return ""
    if len(betroffen) == 1:
        return f" (alle betrafen {betroffen[0]})"
    return " (betroffen: " + ", ".join(b.split(" ", 1)[1] for b in betroffen) + ")"

def entscheidungen(k) -> Ausgabe:
    z = k.kameratest
    laeufe = list(dict.fromkeys(z.lauf))
    titel = {l_: ("Hauptlauf" if i == 0 else f"Wiederholung {i}") for i, l_ in enumerate(laeufe)}
    zeilen, daten = [], []
    for gi, (aufl, ort, gtext) in enumerate(GRUPPEN):
        if gi:
            zeilen.append(ABSTAND)
        for j, kern in enumerate(REIHE):
            v = _name(aufl, ort, kern)
            zelle = [gtext if j == 0 else "", tex(anzeige(kern))]
            for l_ in laeufe:
                r = z[(z.lauf == l_) & (z.variante == v)]
                if r.empty:
                    zelle += ["--", "--", "--"]
                    continue
                r = r.iloc[0]
                zelle += [ganz(r.fehlentscheidungen_scheibe + r.fehlentscheidungen_mutter + r.fehlentscheidungen_schraube),
                          num(r.min_p_scheibe, 2), num(r.grauwert_mittel, 1)]
                daten.append({"lauf": l_, "bezeichnung": titel[l_], "variante": v, "zyklen": int(r.zyklen),
                              "fehlentscheidungen_schraube": int(r.fehlentscheidungen_schraube),
                              "fehlentscheidungen_mutter": int(r.fehlentscheidungen_mutter),
                              "fehlentscheidungen_scheibe": int(r.fehlentscheidungen_scheibe),
                              "anteil_wie_szene_prozent": r.anteil_wie_erwartet_prozent, "min_p_scheibe": r.min_p_scheibe,
                              "median_p_scheibe": r.median_p_scheibe, "grauwert_mittel": r.grauwert_mittel})
            zeilen.append(zelle)
    gk = (" & & " + " & ".join(rf"\multicolumn{{3}}{{c}}{{\textbf{{{titel[l_]}}}}}" for l_ in laeufe) + r" \\" + "\n"
          + " ".join(rf"\cmidrule(lr){{{3 + 3 * i}-{5 + 3 * i}}}" for i in range(len(laeufe))))
    koepfe = [kopf("Bedingung"), kopf("Konfiguration")] + \
        [x for _ in laeufe for x in (kopf("Fehl-", "entscheid.", ausrichtung="r"), kopf(r"min.", r"$p_\mathrm{U}$", ausrichtung="r"),
                                     kopf("Grau-", "wert", ausrichtung="r"))]
    code = tabelle("lY" + "rrr" * len(laeufe), koepfe, zeilen, gruppenkopf=gk, spaltenabstand="2.4pt").replace(
        r"\footnotesize", r"\scriptsize", 1)
    return Ausgabe(
        "Tabelle", "04_17", "kameratest_entscheidungen", "zusatz",
        "Entscheidungen im Kamera-Dauertest in Haupt- und Wiederholungsläufen",
        r"Entscheidungen der drei QAT-Konfigurationen im Kamera-Dauertest in allen Läufen mit derselben Firmware und Szene. "
        r"Fehlentscheidungen: Zahl der Einzelentscheidungen, die vom Belegungszustand der Szene abweichen"
        + _fehler_objekte_text(z) + rf", bei \num{{{int(z.zyklen.min())}}} bis \num{{{int(z.zyklen.max())}}} Zyklen je Lauf. "
        r"min.~$p_\mathrm{U}$: kleinste Ausgabe für die Unterlegscheibe. "
        r"Grauwert: mittlerer Grauwert des verkleinerten Bildes über alle Zyklen. Strich: in diesem Lauf nicht wiederholt.",
        "tab:kameratest_entscheidungen", code, pd.DataFrame(daten), "Fehlentscheidungen, Ausgaben und Grauwert je Lauf", rolle="Zusatz")

def bildkette(k) -> Ausgabe:
    v = "4cqat"
    lauf = k.daten["kameratest"]["laeufe"][k.daten["kameratest"]["haupt_id"]][v]
    ordner = lauf["bilder"]

    def lade(name):
        p = ordner / name
        if not p.is_file():
            fail(f"Bild des Kamera-Dauertests fehlt: {p}")
        with Image.open(p) as im:
            return im.convert("L").copy()

    roh = lade(f"{v}_start_frame_1600x1200.png")
    mcu = lade(f"{v}_start_mcu_96x96.png")
    q4 = lade(f"{v}_start_mcu_4bit_96x96.png")
    vergleich = lade(f"{v}_start_dataset_vs_live_96x96.png")
    if roh.size != (1600, 1200) or mcu.size != (96, 96) or q4.size != (96, 96):
        fail("Kamera-Dauertest: unerwartete Bildgrößen")
    werte = set(np.asarray(q4).ravel().tolist())
    if any((x - 8) % 16 for x in werte) and any(x % 17 for x in werte):
        fail("Kamera-Dauertest: 4-Bit-Bild enthält Werte außerhalb des 4-Bit-Codebuchs")
    ds = np.asarray(vergleich)[:288, :288][::3, ::3]
    if ds.shape != (96, 96):
        fail("Kamera-Dauertest: Vergleichsbild mit Datensatzbild hat ein unerwartetes Format")
    gross = lambda im: im.resize((384, 384), Image.Resampling.NEAREST)  # noqa: E731
    namen = {"a": f"{ORDNER_BILD}/04_07_a_kamerabild.png", "b": f"{ORDNER_BILD}/04_07_b_96x96.png",
             "c": f"{ORDNER_BILD}/04_07_c_4bit.png", "d": f"{ORDNER_BILD}/04_07_d_datensatz.png"}
    dateien = {namen["a"]: _png(roh.resize((800, 600), Image.Resampling.BOX)), namen["b"]: _png(gross(mcu)),
               namen["c"]: _png(gross(q4)), namen["d"]: _png(gross(Image.fromarray(ds)))}
    bild_id = str(k.kameratest_szene["image"]).rsplit(".", 1)[0]
    breite_a, breite_q, luecke = 50.0, 30.0, 3.5
    xs = [breite_a + luecke + i * (breite_q + luecke) for i in range(3)]
    hoehe_a = breite_a * 0.75
    text = {"b": r"(b) $96\times96$, 8~Bit\\auf dem ESP32-S3", "c": r"(c) Modelleingabe\\4~Bit A ($16q+8$)",
            "d": rf"(d) Datensatzbild\\{tex(bild_id.split('_')[0])}"}
    code = "\n".join([
        r"\begin{tikzpicture}[font=\footnotesize]",
        rf"\node[anchor=south west, inner sep=0] (a) at (0mm,0) {{\includegraphics[width={breite_a}mm]{{{namen['a']}}}}};",
        rf"\draw[THWSorange, line width=0.8pt, dashed] ({breite_a * 200 / 1600}mm,0) rectangle ({breite_a * 1400 / 1600}mm,{hoehe_a}mm);",
        *[rf"\node[anchor=south west, inner sep=0] ({c}) at ({x}mm,0) {{\includegraphics[width={breite_q}mm]{{{namen[c]}}}}};"
          for c, x in zip("bcd", xs)],
        r"\node[anchor=north, align=center] at (a.south) {(a) Kamerabild $1600\times1200$\\mit mittigem Zuschnitt};",
        *[rf"\node[anchor=north, align=center] at ({c}.south) {{{text[c]}}};" for c in "bcd"],
        r"\end{tikzpicture}", ""])
    d = pd.DataFrame([{"variante": v, "bild": b, "quelle": q, "mittlerer_grauwert": float(np.asarray(im).mean())}
                      for b, q, im in (("a", f"{v}_start_frame_1600x1200.png", roh), ("b", f"{v}_start_mcu_96x96.png", mcu),
                                       ("c", f"{v}_start_mcu_4bit_96x96.png", q4))]
                     + [{"variante": v, "bild": "d", "quelle": lauf["json"]["check"]["dataset_comparison"].get("reference_file", ""),
                         "mittlerer_grauwert": float(ds.mean())}])
    return Ausgabe(
        "Abbildung", "04_07", "Kamera_Bildkette", "zusatz",
        "Bildkette im Kamera-Dauertest",
        rf"Bildkette des Kamera-Dauertests mit {tex(anzeige(v))} am Prüfbild vor dem Dauerbetrieb: (a) Kamerabild mit mittigem "
        r"Zuschnitt (gestrichelt), (b) auf dem ESP32-S3 berechnetes $96\times96$-Bild, bitgleich zur Verkleinerung mit Pillow, "
        rf"(c) daraus durch Abschneiden der unteren vier Bit gebildete Modelleingabe, (d) Verifikationsbild {tex(bild_id)} "
        r"derselben Szene aus dem Datensatz.",
        "fig:kameratest_bildkette", code, d, "Herkunft und mittlerer Grauwert der Teilbilder", rolle="Zusatz", dateien=dateien)

def ausgabe_scheibe(k) -> Ausgabe:
    """Kleinste Ausgabe für die Unterlegscheibe je 10 Zyklen für 4 Bit A · QAT in allen Kameraläufen (PSRAM und SRAM)."""
    kt = k.daten["kameratest"]
    z = k.kameratest.set_index(["lauf", "variante"])
    laeufe = list(kt["laeufe"])
    titel = {l_: ("Hauptlauf" if i == 0 else f"Wiederholung {i}") for i, l_ in enumerate(laeufe)}
    STIL = (r"tick label style={font=\scriptsize}, label style={font=\footnotesize}, grid style={draw=MidGray!25}, "
            r"axis lines=left, /pgf/number format/use comma, /pgf/number format/1000 sep={\,}, /pgf/number format/fixed")
    block = 10
    kern = "4cqat"
    linien = {"PSRAM": ("AkzentBlau", "solid"), "SRAM": ("THWSorange", "densely dashed")}
    code = [r"\begin{tikzpicture}",
            rf"\begin{{groupplot}}[group style={{group size=1 by {len(laeufe)}, vertical sep=11mm, xticklabels at=edge bottom}}, "
            r"width=136mm, height=17mm, scale only axis, xmin=0, xmax=30, xtick={0,5,...,30}, ymin=0, ymax=1.05, "
            r"ytick={0,0.5,1}, ymajorgrids, " + STIL + "]"]
    daten = []
    for i, l_ in enumerate(laeufe):
        teile, plots = [], []
        for ort, (farbe, strich) in linien.items():
            v = _name(96, ort, kern)
            if v not in kt["laeufe"][l_]:
                continue
            g = kt["laeufe"][l_][v]["zyklen_aufbereitet"].reset_index(drop=True)
            b = g.groupby(g.index // block).agg(zeit_s=("zeit_s", "first"), p_min=("p_washer", "min"))
            pts = " ".join(f"({zahltext(t / 60, 3)},{zahltext(p, 3)})" for t, p in zip(b.zeit_s, b.p_min))
            plots.append(rf"\addplot[{farbe}, {strich}, line width=0.5pt, const plot] coordinates {{{pts}}};")
            teile.append(f"{ort} {num(z.loc[(l_, v), 'anteil_wie_erwartet_prozent'], 1)}\\,\\%")
            daten.append(b.assign(lauf=l_, variante=v))
        opt = ["title style={at={(0.0,1)}, anchor=south west, font=\\footnotesize, yshift=0.5mm}",
               f"title={{{titel[l_]}: Scheibe erkannt in " + ", ".join(teile) + " der Zyklen}"]
        if i == len(laeufe) // 2:
            opt.append(r"ylabel={kleinste Ausgabe $p_\mathrm{U}$ je 10 Zyklen}")
        if i == len(laeufe) - 1:
            opt.append(r"xlabel={Zeit seit Beginn des Dauerbetriebs in min}")
        code += [rf"\nextgroupplot[{', '.join(opt)}]",
                 r"\draw[MidGray, dashed, line width=0.5pt] (axis cs:0,0.5) -- (axis cs:30,0.5);"] + plots
    code += [r"\end{groupplot}",
             r"\node[anchor=north, font=\scriptsize] at ($(group c1r" + str(len(laeufe)) + r".south)+(0,-10mm)$) {"
             r"\tikz\draw[AkzentBlau, line width=0.8pt] (0,0) -- (5mm,0); Arena im PSRAM \qquad "
             r"\tikz\draw[THWSorange, densely dashed, line width=0.8pt] (0,0) -- (5mm,0); Arena im SRAM};",
             r"\end{tikzpicture}", ""]
    df = pd.concat(daten, ignore_index=True)
    hinweise = []
    for l_ in laeufe:
        orte = [o for o in linien if _name(96, o, kern) in kt["laeufe"][l_]]
        if len(orte) == 1:
            hinweise.append(f", {titel[l_]} nur mit Arena im {orte[0]}")
    andere = k.kameratest[k.kameratest.variante.isin([_name(96, o, c) for o in ("PSRAM", "SRAM") for c in ("8qat", "4rqat")])]
    min8 = andere[andere.variante.str.startswith("8")].anteil_wie_erwartet_prozent.min()
    minr = andere[andere.variante.str.startswith("4r")].anteil_wie_erwartet_prozent.min()
    return Ausgabe(
        "Abbildung", "04_08", "Kamera_Ausgabe_Unterlegscheibe", "zusatz",
        "Ausgabe für die Unterlegscheibe im Kamera-Dauertest mit 4 Bit A",
        rf"Kleinste Ausgabe für die Unterlegscheibe in Blöcken von je {block} Zyklen für 4~Bit~A\,$\cdot$\,QAT in allen "
        r"Läufen des Kamera-Dauertests ($96\times96$ Pixel)" + "".join(hinweise) + r". Unterhalb der gestrichelten "
        r"Schwelle $\tau=0{,}5$ wird die vorhandene Unterlegscheibe nicht erkannt. Die INT8-Ausgabe ist in Stufen von $1/256$ "
        rf"quantisiert, der höchste Wert ist $255/256\approx0{{,}}996$. Zum Vergleich: 8~Bit\,$\cdot$\,QAT erkennt die Szene "
        + ("in allen Zyklen aller Läufe" if min8 >= 100 else rf"in allen Läufen in mindestens {num(min8, 1)}\,\% der Zyklen")
        + rf", 4~Bit~R\,$\cdot$\,QAT in mindestens {num(minr, 1)}\,\% der Zyklen (\cref{{tab:kameratest}}).",
        "fig:kameratest_scheibe", "\n".join(code), df, "Kleinste Ausgabe je 10 Zyklen, 4 Bit A · QAT, alle Läufe", rolle="Zusatz")

def pruefungen(k) -> Ausgabe:
    z = k.kameratest.copy()
    laeufe = list(dict.fromkeys(z.lauf))
    titel = {l_: ("Haupt" if i == 0 else f"Wdh.~{i}") for i, l_ in enumerate(laeufe)}
    zeilen = []
    for i, l_ in enumerate(laeufe):
        if i:
            zeilen.append(MITTE)
        t = z[z.lauf == l_].copy()
        t["_s"] = [(a, o != "PSRAM", REIHE.index(c) if c in REIHE else 9) for a, o, c in map(teil, t.variante)]
        t = t.sort_values("_s").drop(columns="_s")
        vorige = None
        for j, r in enumerate(t.itertuples(index=False)):
            fehler = int(r.kamerafehler + r.crc_fehler + r.zyklusluecken + r.heap_integritaet_fehler)
            aufl, ort, kern = teil(r.variante)
            bed = r"$128\times128$" if aufl == 128 else ort
            zeilen.append([titel[l_] if j == 0 else "", bed if bed != vorige else "", tex(anzeige(kern).split(" · ")[0]),
                           ganz(r.zyklen), f"{ganz(fehler)}/{ganz(r.neustart_oder_panic)}",
                           f"{ganz(r.registerpruefungen)}/{ganz(r.registerabweichungen)}",
                           "ja" if (r.pruefbild_start_bitgleich and r.pruefbild_ende_bitgleich) else "nein",
                           ganz(r.zyklen_mit_langem_abstand), num(r.anteil_wie_erwartet_prozent, 1),
                           num(r.invoke_kamera_median_ms, 1), num(r.invoke_benchmark_median_ms, 1)])
            vorige = bed
    code = tabelle("llYrrrcrrrr",
                   [kopf("Lauf"), kopf("Bedingung"), kopf("Bildquelle"), kopf("Zyklen", ausrichtung="r"),
                    kopf("Fehler/", "Neustarts", ausrichtung="r"), kopf("Register", "gepr./abw.", ausrichtung="r"),
                    kopf("Prüf-", "bilder"), kopf("Bild-", "ausfälle", ausrichtung="r"),
                    kopf("richtig", r"in \%", ausrichtung="r"),
                    kopf("Inferenz", "Kamera", ausrichtung="r"), kopf("Inferenz", "Benchmark", ausrichtung="r")],
                   zeilen, spaltenabstand="1.3pt").replace(r"\footnotesize", r"\scriptsize", 1)
    return Ausgabe(
        "Tabelle", "C_12", "kameratest", "anhang",
        "Technische Prüfungen aller Kamera-Dauertests",
        r"Technische Prüfungen aller 30-minütigen Kamera-Dauertests im Hauptlauf (Haupt) und in den Wiederholungsläufen "
        r"(Wdh.), alle Modelle mit QAT. Bedingung: Tensor-Arena im PSRAM oder SRAM bei "
        r"$96\times96$ Pixeln bzw. Auflösung $128\times128$ mit Arena im PSRAM. Fehler: Kamera- und Prüfsummenfehler, Lücken in der "
        r"Zyklusfolge und Heapfehler, Neustarts einschließlich Abstürzen. Register: Prüfungen der Kameraregister alle \qty{60}{\second}, davon abweichend. Prüfbilder: "
        r"Bild vor und nach dem Dauerbetrieb bitgleich zur Verkleinerung mit Pillow und Modelleingabe wie die Trainingsformel. "
        r"Bildausfälle: Abstand zweier Zyklen mehr als das 1,5-Fache des Medians. Richtig: Anteil der Zyklen, in denen alle "
        r"drei Entscheidungen dem Zustand der Szene entsprechen. Inferenz: Median in ms im Kamera-Dauertest "
        r"und in der Messung mit gespeicherten Bildern (\cref{tab:laufzeit}).",
        "tab:kameratest", code, z, "Alle Kennzahlen der Kamera-Dauertests je Lauf und Konfiguration", rolle="Anhang")

def verlauf(k) -> Ausgabe:
    ver = k.kameratest_verlauf
    STIL = (r"tick label style={font=\scriptsize}, label style={font=\footnotesize}, grid style={draw=MidGray!25}, "
            r"axis lines=left, /pgf/number format/use comma, /pgf/number format/1000 sep={\,}")
    sub = ver[ver.variante.isin(REIHE)]
    gmin, gmax = float(sub.mittlerer_grauwert.min()), float(sub.mittlerer_grauwert.max())
    code = [r"\begin{tikzpicture}",
            rf"\begin{{axis}}[width=136mm, height=55mm, scale only axis, xmin=0, xmax=30, xtick={{0,5,...,30}}, ymajorgrids, "
            rf"ymin={np.floor(gmin) - 1:.0f}, ymax={np.ceil(gmax) + 1:.0f}, ylabel={{mittlerer Grauwert}}, "
            r"xlabel={Zeit seit Beginn des Dauerbetriebs in min}, legend columns=3, legend style={draw=none, fill=none, "
            r"font=\footnotesize, at={(0.5,1.03)}, anchor=south, /tikz/every even column/.append style={column sep=6mm}}, "
            + STIL + "]"]
    for kern in REIHE:
        g = ver[ver.variante == kern]
        pts = " ".join(f"({zahltext(t / 60, 3)},{zahltext(w, 2)})" for t, w in zip(g.zeit_s[::2], g.mittlerer_grauwert[::2]))
        code.append(rf"\addplot[{FARBE[kern]}, line width=0.35pt] coordinates {{{pts}}};")
        code.append(rf"\addlegendentry{{{tex(anzeige(kern))}}}")
    code += [r"\end{axis}", r"\end{tikzpicture}", ""]
    return Ausgabe(
        "Abbildung", "C_01", "Kamera_Zeitverlauf", "anhang",
        "Mittlerer Grauwert im Kamera-Dauertest",
        r"Mittlerer Grauwert des $96\times96$-Bildes im Hauptlauf des Kamera-Dauertests (Tensor-Arena im PSRAM), jeder "
        r"zweite Zyklus.",
        "fig:kameratest_verlauf", "\n".join(code), sub[["variante", "zyklus", "zeit_s", "mittlerer_grauwert"]],
        "Mittlerer Grauwert je Zyklus", rolle="Anhang")

def alle(k) -> list:
    return [dauertests(k), zeiten(k), zeitanteile(k), entscheidungen(k), bildkette(k), ausgabe_scheibe(k), pruefungen(k), verlauf(k)]