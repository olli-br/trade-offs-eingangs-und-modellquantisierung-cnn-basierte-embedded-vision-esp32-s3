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
#   06_Ergebnisse/05_Auswertung/src/abbildungen.py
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
import math
import pandas as pd
from .basis import EINGAENGE, EINGANG_DE, VERFAHREN
from .latexhilfe import Ausgabe, zahltext

STIL = r"""tick label style={font=\scriptsize}, label style={font=\footnotesize},
  grid style={draw=MidGray!25}, axis lines=left,
  /pgf/number format/use comma, /pgf/number format/1000 sep={\,},
  /pgf/number format/min exponent for 1000 sep=4"""

FARBE = {"8bit": "THWSdark", "4bit_round": "THWSorange", "4bit_cut": "AkzentBlau"}
MARKE = {"8bit": "mark=*, mark size=2.3pt", "4bit_round": "mark=square*, mark size=2.1pt",
         "4bit_cut": "mark=triangle*, mark size=2.8pt"}
LEGENDE_TEXT = {"8bit": "8-Bit-Bildquelle", "4bit_round": "4 Bit durch Rundung (R)",
                "4bit_cut": "4 Bit durch Abschneiden (A)"}
KB = 1000.0  # wie in der Arbeit: kB = 1000 Byte

def _f(x, stellen=3):
    return zahltext(x, stellen)

def _legende_oben(name, links="group c1r1", rechts=None, abstand="2mm"):
    if rechts is None:
        return (rf"\node[anchor=south, yshift={abstand}] at ({links}.north) "
                rf"{{\pgfplotslegendfromname{{{name}}}}};")
    return (rf"\node[anchor=south, yshift={abstand}] at ($({links}.north)!0.5!({rechts}.north)$) "
            rf"{{\pgfplotslegendfromname{{{name}}}}};")

LEGENDE_STIL = (r"legend style={draw=none, fill=none, font=\footnotesize, inner sep=0pt,"
                r" /tikz/every even column/.append style={column sep=5mm}}")

def _stufen(lo, hi, schritte=(1, 2, 2.5, 5, 10, 20, 25, 50, 100, 200, 250, 500, 1000), ziel=6):
    for s in schritte:
        a, b = math.floor(lo / s) * s, math.ceil(hi / s) * s
        if (b - a) / s <= ziel:
            return a, b, s
    s = schritte[-1]
    return math.floor(lo / s) * s, math.ceil(hi / s) * s, s

def klassifikationsguete(k) -> Ausgabe:
    g = k.guete96.copy()
    off = {"8bit": -0.22, "4bit_round": 0.0, "4bit_cut": 0.22}
    daten = []
    for r in g.itertuples(index=False):
        daten.append({"verfahren": r.verfahren, "bildquelle": EINGANG_DE[r.eingabe_schluessel],
                      "eingabe_schluessel": r.eingabe_schluessel,
                      "x_position": VERFAHREN.index(r.verfahren) + 1 + off[r.eingabe_schluessel],
                      "makro_f1_mittel_prozent": r.makro_f1_mittel_prozent, "makro_f1_min_prozent": r.makro_f1_min_prozent,
                      "makro_f1_max_prozent": r.makro_f1_max_prozent, "makro_f1_sd_pp": r.makro_f1_sd_pp,
                      "exact_match_mittel_prozent": r.exact_match_mittel_prozent,
                      "exact_match_min_prozent": r.exact_match_min_prozent,
                      "exact_match_max_prozent": r.exact_match_max_prozent, "exact_match_sd_pp": r.exact_match_sd_pp})
    d = pd.DataFrame(daten)

    def reihe(bit, metrik):
        sub = d[d.eingabe_schluessel == bit]
        return "\n".join(
            f"    ({_f(r.x_position, 2)},{_f(getattr(r, metrik + '_mittel_prozent'))}) "
            f"+= (0,{_f(getattr(r, metrik + '_max_prozent') - getattr(r, metrik + '_mittel_prozent'))}) "
            f"-= (0,{_f(getattr(r, metrik + '_mittel_prozent') - getattr(r, metrik + '_min_prozent'))})"
            for r in sub.itertuples(index=False))

    f1a, _, f1s = _stufen(d.makro_f1_min_prozent.min() - 0.6, 100, (2, 4, 5), ziel=6)
    ema, _, ems = _stufen(d.exact_match_min_prozent.min() - 1.0, 100, (5, 10), ziel=7)
    code = [r"\begin{tikzpicture}", r"\begin{groupplot}[",
            r"  group style={group size=2 by 1, horizontal sep=19mm},",
            r"  width=58mm, height=58mm, scale only axis,",
            "  " + STIL + ",",
            r"  xmin=0.45, xmax=3.55, xtick={1,2,3}, xticklabels={FP32,PTQ,QAT},",
            r"  major x tick style={draw=none}, ymajorgrids,",
            r"  error bars/y dir=both, error bars/y explicit,",
            r"  error bars/error bar style={line width=0.6pt},",
            r"  error bars/error mark options={rotate=90, mark size=2.0pt, line width=0.6pt}]"]
    for nr, (metrik, ylabel, lo, schritt) in enumerate((("makro_f1", r"Makro-F1-Wert in \%", f1a, f1s),
                                                         ("exact_match", r"Exact-Match-Rate in \%", ema, ems))):
        opt = [f"ylabel={{{ylabel}}}", f"ymin={zahltext(lo, 1)}", "ymax=100",
               f"ytick={{{zahltext(lo, 1)},{zahltext(lo + schritt, 1)},...,100}}"]
        if nr == 0:
            opt += ["legend to name=leg:guete", "legend columns=3", LEGENDE_STIL]
        code.append(r"\nextgroupplot[" + ", ".join(opt) + "]")
        for bit in EINGAENGE:
            code.append(rf"\addplot[only marks, {MARKE[bit]}, color={FARBE[bit]}] coordinates {{")
            code.append(reihe(bit, metrik))
            code.append("  };")
            if nr == 0:
                code.append(rf"\addlegendentry{{{LEGENDE_TEXT[bit]}}}")
    code += [r"\end{groupplot}", _legende_oben("leg:guete", "group c1r1", "group c2r1"), r"\end{tikzpicture}", ""]
    return Ausgabe(
        "Abbildung", "04_01", "Klassifikationsguete", "modelle",
        "Klassifikationsgüte der neun Hauptkonfigurationen",
        r"Makro-F1-Wert (links) und Exact-Match-Rate (rechts) der neun Hauptkonfigurationen auf den Testdaten "
        r"($96\times96$ Pixel). Markierung: Mittelwert über fünf Trainingsseeds, Fehlerbalken: kleinster und "
        r"größter Wert der fünf Seeds. Die y-Achsen beginnen nicht bei null.",
        "fig:guete", "\n".join(code), d,
        "Mittelwert, Minimum und Maximum über fünf Seeds je Konfiguration (Test, 96 × 96); x_position = Lage in der Grafik")

def quantisierungseffekte(k) -> Ausgabe:
    q = k.kontraste96
    auswahl = []   
    x = 1
    for met in VERFAHREN:
        for kon, farbe in ((f"{met}: 4 Bit R − 8 Bit", "4bit_round"), (f"{met}: 4 Bit A − 8 Bit", "4bit_cut"),
                           (f"{met}: 4 Bit A − 4 Bit R", "ar")):
            auswahl.append(("Z2", kon, {"4bit_round": "R", "4bit_cut": "A", "ar": "A$-$R"}[farbe], x, farbe, met))
            x += 1
        x += 0.5
    x += 0.7
    for met in ("PTQ", "QAT"):
        for e in EINGAENGE:
            auswahl.append(("Z3", f"{EINGANG_DE[e]}: {met} − FP32", {"8bit": "8", "4bit_round": "R", "4bit_cut": "A"}[e], x, e, met))
            x += 1
        x += 0.5
    x += 0.7
    for met in ("PTQ", "QAT"):
        for kon, farbe, tick in ((f"{met} − FP32, 4 Bit R", "4bit_round", "R"), (f"{met} − FP32, 4 Bit A", "4bit_cut", "A"),
                                 (f"{met} − FP32, A − R", "ar", "A$-$R")):
            auswahl.append(("Z4", kon, tick, x, farbe, met))
            x += 1
        x += 0.5
    stil = {"8bit": "fill=THWSdark!70, draw=THWSdark", "4bit_round": "fill=THWSorange!80, draw=THWSorange",
            "4bit_cut": "fill=AkzentBlau!80, draw=AkzentBlau", "ar": "fill=MidGray!35, draw=MidGray"}
    zeilen = []
    for ziel, kon, tick, xx, farbe, met in auswahl:
        r = q[q.kontrast == kon].iloc[0]
        zeilen.append({"ziel": ziel, "kontrast": kon, "verfahren": met, "x_position": xx, "tick": tick, "farbe": farbe,
                       "delta_pp": r.delta_pp, "ki95_unten_pp": r.ki95_unten_pp, "ki95_oben_pp": r.ki95_oben_pp,
                       "ki90_unten_pp": r.ki90_unten_pp, "ki90_oben_pp": r.ki90_oben_pp, "einordnung": r.einordnung})
    d = pd.DataFrame(zeilen)
    s = k.schwelle
    ymin = 2 * math.floor((min(d.ki95_unten_pp.min(), -s) - 0.6) / 2)
    ymax = 2 * math.ceil((max(d.ki95_oben_pp.max(), s) + 0.4) / 2)
    xmin, xmax = 0.2, float(d.x_position.max()) + 0.8
    code = [r"\begin{tikzpicture}", r"\begin{axis}[",
            r"  width=134mm, height=66mm, scale only axis,",
            "  " + STIL + ",",
            f"  xmin={xmin}, xmax={_f(xmax, 1)}, ymin={ymin}, ymax={ymax}, ytick={{{ymin},{ymin + 2},...,{ymax}}},",
            r"  ymajorgrids, major x tick style={draw=none},",
            "  xtick={" + ",".join(_f(v, 1) for v in d.x_position) + "},",
            "  xticklabels={" + ",".join("{" + t + "}" for t in d.tick) + "},",
            r"  xticklabel style={font=\tiny, align=center},",
            r"  ylabel={Änderung des Makro-F1-Werts\\in Prozentpunkten}, ylabel style={align=center},",
            r"  clip=false]",
            rf"\fill[MidGray!14] (axis cs:{xmin},{-s:g}) rectangle (axis cs:{_f(xmax, 1)},{s:g});",
            rf"\draw[MidGray, dashed, line width=0.5pt] (axis cs:{xmin},{s:g}) -- (axis cs:{_f(xmax, 1)},{s:g});",
            rf"\draw[MidGray, dashed, line width=0.5pt] (axis cs:{xmin},{-s:g}) -- (axis cs:{_f(xmax, 1)},{-s:g});",
            rf"\draw[THWSdark!80, line width=0.5pt] (axis cs:{xmin},0) -- (axis cs:{_f(xmax, 1)},0);"]
    for r in d.itertuples(index=False):
        code.append(rf"\addplot[ybar, bar width=4.6mm, {stil[r.farbe]}, "
                    r"error bars/.cd, y dir=both, y explicit, error bar style={THWSdark, line width=0.5pt}, "
                    r"error mark options={rotate=90, THWSdark, mark size=1.6pt, line width=0.5pt}] coordinates {"
                    f"({_f(r.x_position, 1)},{_f(r.delta_pp)}) += (0,{_f(r.ki95_oben_pp - r.delta_pp)}) "
                    f"-= (0,{_f(r.delta_pp - r.ki95_unten_pp)})}};")
    for (ziel, met), t in d.groupby(["ziel", "verfahren"], sort=False):
        mitte = (t.x_position.min() + t.x_position.max()) / 2
        code.append(rf"\node[anchor=north, font=\scriptsize, yshift=-4.2mm] at (axis cs:{_f(mitte, 2)},{ymin}) {{{met}}};")
    titel = {"Z2": r"Z2: Bildquelle (4~Bit $-$ 8~Bit, A $-$ R)", "Z3": r"Z3: INT8 $-$ FP32",
             "Z4": r"Z4: Wechselwirkung"}
    grenzen = []
    for ziel, t in d.groupby("ziel", sort=False):
        mitte = (t.x_position.min() + t.x_position.max()) / 2
        code.append(rf"\node[anchor=north, font=\footnotesize, yshift=-8.4mm] at (axis cs:{_f(mitte, 2)},{ymin}) {{{titel[ziel]}}};")
        grenzen.append((t.x_position.min(), t.x_position.max()))
    for (a, b), (c, _) in zip(grenzen[:-1], grenzen[1:]):
        xm = (b + c) / 2
        code.append(rf"\draw[MidGray!60, densely dotted] (axis cs:{_f(xm, 2)},{ymin}) -- (axis cs:{_f(xm, 2)},{ymax});")
    code.append(rf"\node[anchor=south west, font=\scriptsize, text=MidGray, inner sep=1pt] at (axis cs:{xmin},{s:g}) "
                r"{Relevanzschwelle $\pm$\num{" + f"{s:g}" + r"}~Prozentpunkt};")
    code += [r"\end{axis}", r"\end{tikzpicture}", ""]
    return Ausgabe(
        "Abbildung", "04_02", "Quantisierungseffekte", "quantisierung",
        "Gepaarte Effekte der Eingangs- und Modellquantisierung auf den Makro-F1-Wert",
        r"Gepaarte Änderung des Makro-F1-Werts (Zielkonfiguration minus Referenz, Mittel über fünf Seeds) für den Einfluss "
        r"der Bildquelle (Z2), der Modellquantisierung (Z3) und deren Wechselwirkung (Z4). R: 4~Bit durch Rundung, "
        r"A: 4~Bit durch Abschneiden, A$-$R: Unterschied der beiden 4-Bit-Kennlinien. Fehlerbalken: 95-\%-Intervall aus dem "
        r"gekreuzten Bootstrap über Testszenen und Seeds. Grau hinterlegt ist die Relevanzschwelle von "
        rf"$\pm$\num{{{s:g}}}~Prozentpunkt. "
        r"Die Einordnung beruht zusätzlich auf dem 90-\%-Intervall (\cref{tab:kontraste}).",
        "fig:quantisierungseffekte", "\n".join(code), d.drop(columns=["tick", "farbe"]),
        "Dargestellte Differenzen mit 95-%-Intervallen (Balken) sowie 90-%-Intervall und Einordnung")

def kreuzbetrieb(k) -> Ausgabe:
    g = k.guete_je_seed
    g = g[(g.aufloesung == 96) & (g.split == "test")]
    leer = "mark options={fill=white}"
    faelle = [  
        ("8bit", "8bit", "8bit", "regulär", -0.33, MARKE["8bit"], FARBE["8bit"]),
        ("8bit_model_on_4bit_round", "8bit", "4bit_round", "Kreuzbetrieb", -0.22, MARKE["8bit"] + ", " + leer, FARBE["4bit_round"]),
        ("8bit_model_on_4bit_cut", "8bit", "4bit_cut", "Kreuzbetrieb", -0.11, MARKE["8bit"] + ", " + leer, FARBE["4bit_cut"]),
        ("4bit_round", "4bit_round", "4bit_round", "regulär", 0.04, MARKE["4bit_round"], FARBE["4bit_round"]),
        ("4bit_round_model_on_8bit", "4bit_round", "8bit", "Kreuzbetrieb", 0.13, MARKE["4bit_round"] + ", " + leer, FARBE["8bit"]),
        ("4bit_cut", "4bit_cut", "4bit_cut", "regulär", 0.24, MARKE["4bit_cut"], FARBE["4bit_cut"]),
        ("4bit_cut_model_on_8bit", "4bit_cut", "8bit", "Kreuzbetrieb", 0.33, MARKE["4bit_cut"] + ", " + leer, FARBE["8bit"]),
    ]
    zeilen = []
    for schl, modell, bilder, betrieb, off, _m, _c in faelle:
        for met in VERFAHREN:
            xw = g[(g.eingabe_schluessel == schl) & (g.verfahren == met)].makro_f1_prozent
            if len(xw) != 5:
                raise RuntimeError(f"Kreuzbetrieb: {schl}/{met} hat {len(xw)} Seeds")
            zeilen.append({"verfahren": met, "modell_trainiert_mit": EINGANG_DE[modell], "bilder": EINGANG_DE[bilder],
                           "betrieb": betrieb, "schluessel": schl, "x_position": VERFAHREN.index(met) + 1 + off,
                           "makro_f1_mittel_prozent": xw.mean(), "makro_f1_min_prozent": xw.min(),
                           "makro_f1_max_prozent": xw.max(), "makro_f1_sd_pp": xw.std(ddof=1)})
    d = pd.DataFrame(zeilen)
    ymin, _, schritt = _stufen(d.makro_f1_min_prozent.min() - 1.0, 100, (2, 4, 5), ziel=6)
    code = [r"\begin{tikzpicture}", r"\begin{axis}[",
            r"  width=128mm, height=64mm, scale only axis,",
            "  " + STIL + ",",
            r"  xmin=0.5, xmax=3.5, xtick={1,2,3}, xticklabels={FP32,PTQ,QAT},",
            r"  major x tick style={draw=none}, ymajorgrids,",
            f"  ymin={ymin}, ymax=100, ytick={{{ymin},{ymin + schritt},...,100}},",
            r"  ylabel={Makro-F1-Wert in \%},",
            r"  legend to name=leg:kreuz, legend columns=3, legend cell align=left, " + LEGENDE_STIL + ",",
            r"  error bars/y dir=both, error bars/y explicit,",
            r"  error bars/error bar style={line width=0.6pt},",
            r"  error bars/error mark options={rotate=90, mark size=1.8pt, line width=0.6pt}]",
            rf"\draw[MidGray!50, densely dotted] (axis cs:1.5,{ymin}) -- (axis cs:1.5,100);",
            rf"\draw[MidGray!50, densely dotted] (axis cs:2.5,{ymin}) -- (axis cs:2.5,100);"]
    kurz = {"8bit": "8-Bit", "4bit_round": "R-", "4bit_cut": "A-"}
    legendenfolge = [0, 3, 5, 1, 4, 6, 2]  # zeilenweise: reguläre Läufe, dann Kreuzbetrieb, Spalten nach Modell
    for schl, modell, bilder, betrieb, off, marker, farbe in [faelle[i] for i in legendenfolge]:
        sub = d[d.schluessel == schl]
        code.append(rf"\addplot[only marks, {marker}, color={farbe}] coordinates {{")
        code += [f"    ({_f(r.x_position, 2)},{_f(r.makro_f1_mittel_prozent)}) "
                 f"+= (0,{_f(r.makro_f1_max_prozent - r.makro_f1_mittel_prozent)}) "
                 f"-= (0,{_f(r.makro_f1_mittel_prozent - r.makro_f1_min_prozent)})" for r in sub.itertuples(index=False)]
        code.append("  };")
        text = {"8bit": "8-Bit-Modell", "4bit_round": "R-Modell", "4bit_cut": "A-Modell"}[modell]
        btext = {"8bit": "8-Bit-Bilder", "4bit_round": "R-Bilder", "4bit_cut": "A-Bilder"}[bilder]
        code.append(rf"\addlegendentry{{{text}, {btext}}}")
    code += [r"\end{axis}", _legende_oben("leg:kreuz", "current axis"), r"\end{tikzpicture}", ""]
    return Ausgabe(
        "Abbildung", "04_03", "Kreuzbetrieb", "kreuzbetrieb",
        "Klassifikationsgüte bei geänderter Bildquelle",
        r"Makro-F1-Wert auf den Testdaten, wenn die unveränderten Modellartefakte Bilder einer anderen Bildquelle erhalten "
        r"(offene Markierungen, ohne Nachtraining, Neukalibrierung oder Schwellenwertanpassung), im Vergleich zum regulären "
        r"Betrieb (gefüllte Markierungen). Form der Markierung: Bildquelle im Training (Kreis 8~Bit, Quadrat 4~Bit R, "
        r"Dreieck 4~Bit A), Farbe: Bildquelle im Betrieb. Markierung: Mittelwert über fünf Seeds, Fehlerbalken: kleinster und "
        r"größter Seed. Die y-Achse beginnt nicht bei null.",
        "fig:kreuzbetrieb", "\n".join(code), d.drop(columns=["schluessel"]),
        "Mittelwert, Minimum und Maximum über fünf Seeds für regulären Betrieb und Kreuzbetrieb in beide Richtungen")

def _balken_horizontal(panels, legende_name, panel_breite, sep):
    """Horizontale gruppierte Balken je Verfahren (8 Bit, 4 Bit R, 4 Bit A) mit Werten am Balkenende."""
    y = {"FP32": 3, "PTQ": 2, "QAT": 1}
    off = {"8bit": 0.25, "4bit_round": 0.0, "4bit_cut": -0.25}
    code = [r"\begin{tikzpicture}", r"\begin{groupplot}[",
            f"  group style={{group size={len(panels)} by 1, horizontal sep={sep}, yticklabels at=edge left}},",
            f"  width={panel_breite}, height=52mm, scale only axis,",
            "  " + STIL + ",",
            r"  ymin=0.55, ymax=3.45, ytick={1,2,3}, yticklabels={QAT,PTQ,FP32},",
            r"  major y tick style={draw=none}, xmajorgrids, xmin=0, clip=false,",
            r"  tick label style={/pgf/number format/fixed}]"]
    for nr, p in enumerate(panels):
        werte = p["werte"]
        xmax = p.get("xmax") or max(werte.values()) * 1.42
        opt = [f"xlabel={{{p['xlabel']}}}", f"xmax={zahltext(xmax, 3)}"]
        if p.get("xtick"):
            opt.append(f"xtick={{{p['xtick']}}}")
        if nr == 0:
            opt += [f"legend to name={legende_name}", "legend columns=3", LEGENDE_STIL]
        code.append(r"\nextgroupplot[" + ", ".join(opt) + "]")
        for bit in EINGAENGE:
            coords = " ".join(f"({_f(werte[(met, bit)], 4)},{y[met] + off[bit]:.2f})" for met in VERFAHREN)
            code.append(rf"\addplot[xbar, bar width=3.2mm, fill={FARBE[bit]}, draw={FARBE[bit]}] coordinates {{{coords}}};")
            if nr == 0:
                code.append(rf"\addlegendentry{{{LEGENDE_TEXT[bit]}}}")
        for met in VERFAHREN:
            for bit in EINGAENGE:
                v = werte[(met, bit)]
                code.append(rf"\node[anchor=west, font=\tiny, inner sep=1.2pt] at (axis cs:{_f(v, 4)},{y[met] + off[bit]:.2f}) "
                            rf"{{\num{{{zahltext(v, p['stellen'])}}}}};")
    code += [r"\end{groupplot}",
             _legende_oben(legende_name, "group c1r1", f"group c{len(panels)}r1"), r"\end{tikzpicture}", ""]
    return "\n".join(code)

def _schl(r):
    inv = {v: kk for kk, v in EINGANG_DE.items()}
    return r.verfahren, inv[r.bildquelle]

def laufzeit(k) -> Ausgabe:
    lz = k.ressourcen["laufzeit"]
    eingabe = {_schl(r): r.eingabe_median_ms for r in lz.itertuples(index=False)}
    gesamt = {_schl(r): r.gesamt_median_ms for r in lz.itertuples(index=False)}
    code = _balken_horizontal([
        {"werte": eingabe, "xlabel": "Eingabebereitstellung in ms", "stellen": 3, "xmax": 1.45, "xtick": "0,0.5,1"},
        {"werte": gesamt, "xlabel": "Gesamtverarbeitungszeit in ms", "stellen": 1, "xmax": 2750, "xtick": "0,1000,2000"},
    ], "leg:laufzeit", "62mm", "9mm")
    d = lz[["verfahren", "bildquelle", "eingabe_median_ms", "inferenz_median_ms", "gesamt_median_ms", "gesamt_p95_ms"]].copy()
    streu = max(float((lz.gesamt_p95_ms - lz.gesamt_median_ms).max()), float((lz.eingabe_p95_ms - lz.eingabe_median_ms).max()))
    return Ausgabe(
        "Abbildung", "04_04", "Laufzeit", "laufzeit",
        "Eingabebereitstellung und Gesamtverarbeitungszeit auf dem ESP32-S3",
        r"Median der Eingabebereitstellung aus dem Bildquellpuffer einschließlich Entpacken (links) und der "
        r"Gesamtverarbeitungszeit bis zur Klassifikationsentscheidung (rechts) über je "
        rf"\num{{{int(k.daten['mcu'][96]['run']['verification_images']) * int(k.daten['mcu'][96]['run']['measurement_rounds'])}}} Aufrufe auf dem ESP32-S3 "
        r"(Tensor-Arena im PSRAM, Modellartefakte des Messseeds). Das 95.~Perzentil liegt höchstens "
        rf"\num{{{zahltext(streu, 3)}}}~ms über dem Median (\cref{{tab:laufzeit}}).",
        "fig:laufzeit", code, d,
        f"Mediane über {int(k.daten['mcu'][96]['run']['verification_images']) * int(k.daten['mcu'][96]['run']['measurement_rounds'])} "
        "Aufrufe je Konfiguration (Eingabe, Inferenz, Gesamt) und 95. Perzentil der Gesamtzeit")

def speicher(k) -> Ausgabe:
    sp = k.ressourcen["speicher"]
    modell = {_schl(r): r.modelldatei_bytes / KB for r in sp.itertuples(index=False)}
    arena = {_schl(r): r.arena_genutzt_bytes / KB for r in sp.itertuples(index=False)}
    puffer = {_schl(r): r.bildquellpuffer_bytes / KB for r in sp.itertuples(index=False)}
    code = _balken_horizontal([
        {"werte": modell, "xlabel": "Modelldatei in kB", "stellen": 0, "xmax": 2400, "xtick": "0,1000,2000"},
        {"werte": arena, "xlabel": "Tensor-Arena in kB", "stellen": 0, "xmax": 930, "xtick": "0,400,800"},
        {"werte": puffer, "xlabel": "Bildquellpuffer in kB", "stellen": 1, "xmax": 13.5, "xtick": "0,5,10"},
    ], "leg:speicher", "40mm", "6mm")
    d = pd.DataFrame({"verfahren": sp.verfahren, "bildquelle": sp.bildquelle,
                      "modelldatei_kb": sp.modelldatei_bytes / KB, "arena_genutzt_kb": sp.arena_genutzt_bytes / KB,
                      "bildquellpuffer_kb": sp.bildquellpuffer_bytes / KB, "modelldatei_bytes": sp.modelldatei_bytes,
                      "arena_genutzt_bytes": sp.arena_genutzt_bytes, "bildquellpuffer_bytes": sp.bildquellpuffer_bytes})
    return Ausgabe(
        "Abbildung", "04_05", "Speicherbedarf", "speicher",
        "Speicherbedarf der neun Hauptkonfigurationen auf dem ESP32-S3",
        r"Größe der Modelldatei (links), von TFLM gemeldete Nutzung der Tensor-Arena (Mitte) und Größe des "
        r"Bildquellpuffers (rechts) in kB (\num{1000}~Byte) für die Modellartefakte des Messseeds. Die Achsen haben "
        r"unterschiedliche Maßstäbe, die Werte in Byte enthält \cref{tab:speicher}.",
        "fig:speicher", code, d,
        "Modelldatei, genutzte Arena und Bildquellpuffer in kB (1000 Byte) und Byte")

def alle(k) -> list:
    return [klassifikationsguete(k), quantisierungseffekte(k), kreuzbetrieb(k), laufzeit(k), speicher(k)]