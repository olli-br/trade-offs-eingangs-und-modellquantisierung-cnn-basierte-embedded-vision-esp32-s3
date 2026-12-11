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
#   06_Ergebnisse/05_Auswertung/src/latexhilfe.py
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
import textwrap
from dataclasses import dataclass, field
import pandas as pd
from .basis import runde_text

PROJEKT = "01_Schriftliche_Arbeit/01_LaTeX"

def kopfkommentar(relativ: str, inhalt: str, daten: str, version: str, unterschrift: str = "", label: str = "") -> str:
    return "\n".join([
        "% " + "=" * 77,
        "% Bachelorarbeit | Embedded Vision auf dem ESP32-S3",
        "% " + "=" * 77,
        "%",
        "% Projektpfad:",
        f"%   {PROJEKT}/{relativ}",
        "%",
        "% Autor:    Oliver Braun",
        "% GitHub:   https://github.com/olli-br",
        "% Webseite: http://olli-br.de",
        "% Jahr:     2026",
        "%",
        "% Copyright (c) 2026 Oliver Braun",
        "% SPDX-License-Identifier: MIT",
        "% Lizenztext: LICENSE im Hauptordner des Repositorys",
        "% " + "=" * 77,
        "",
        f"% {inhalt}",
        f"% Automatisch erzeugt von der Auswertung ({version}).",
        f"% Werte: {daten}",
    ] + ([f"% Label: {label}"] if label else [])
      + (["% Bildunterschrift (Vorschlag):"] + ["%   " + z for z in textwrap.wrap(" ".join(unterschrift.split()), 110, break_on_hyphens=False, break_long_words=False)]
         if unterschrift else [])
      + ["", ""])

def _ist_leer(x) -> bool:
    return x is None or (isinstance(x, float) and math.isnan(x))

def zahltext(x, stellen=2, vorzeichen=False) -> str:
    """Zahl als Text mit Punkt (für \\num, pgfplots und CSV), kaufmännisch gerundet wie im Fließtext."""
    return runde_text(x, stellen, vorzeichen)

def num(x, stellen=2, vorzeichen=False) -> str:
    """\\num{...}; mit Vorzeichen bleibt ein explizites Plus erhalten (siunitx: retain-explicit-plus)."""
    if _ist_leer(x):
        return "--"
    t = zahltext(x, stellen, vorzeichen)
    if t.startswith("+"):
        return rf"\num[retain-explicit-plus]{{{t}}}"
    return rf"\num{{{t}}}"

def num_pm(m, sd, stellen=2, vorzeichen=False) -> str:
    t = zahltext(m, stellen, vorzeichen)
    opt = "[uncertainty-mode=separate" + (", retain-explicit-plus]" if t.startswith("+") else "]")
    return rf"\num{opt}{{{t} \pm {zahltext(sd, stellen)}}}"

def ki(lo, hi, stellen=2) -> str:
    return f"[{num(lo, stellen, True)}; {num(hi, stellen, True)}]"

def ganz(x) -> str:
    return rf"\num{{{runde_text(x, 0)}}}"

ERSATZ = [
    ("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("#", r"\#"), ("_", r"\_"),
    ("{", r"\{"), ("}", r"\}"), ("~", r"\textasciitilde{}"), ("^", r"\textasciicircum{}"),
    ("\u2212", "$-$"), ("\u00d7", r"$\times$"), ("\u2192", r"$\rightarrow$"), ("\u00b1", r"$\pm$"),
    ("\u0394", r"$\Delta$"), ("\u00b7", r"$\cdot$"), ("\u2264", r"$\leq$"), ("\u2265", r"$\geq$"),
    ("\u2013", "--"), ("\u202f", r"\,"), ("\u2009", r"\,"),
]

def tex(text) -> str:
    """Freitext für LaTeX schützen und Sonderzeichen ersetzen."""
    s = str(text)
    for alt, neu in ERSATZ:
        s = s.replace(alt, neu)
    return s

def kopf(*zeilen, ausrichtung="c") -> str:
    """Fett gesetzter, ggf. mehrzeiliger Spaltenkopf ohne Zusatzpaket."""
    if len(zeilen) == 1:
        return rf"\textbf{{{zeilen[0]}}}"
    inhalt = r"\\".join(rf"\textbf{{{z}}}" for z in zeilen)
    return rf"\begin{{tabular}}[b]{{@{{}}{ausrichtung}@{{}}}}{inhalt}\end{{tabular}}"

MITTE = "MIDRULE"
ABSTAND = "ADDLINESPACE"

def tabelle(spalten: str, koepfe: list, zeilen: list, gruppenkopf: str | None = None, spaltenabstand=None) -> str:
    """tabularx über die Textbreite; zeilen enthält Listen, MITTE/ABSTAND oder fertige LaTeX-Zeilen (str)."""
    out = [r"\begingroup", r"\footnotesize", r"\renewcommand{\arraystretch}{1.15}"]
    if spaltenabstand:
        out.append(rf"\setlength{{\tabcolsep}}{{{spaltenabstand}}}")
    out += [
           rf"\begin{{tabularx}}{{\linewidth}}{{@{{}}{spalten}@{{}}}}", r"\toprule"]
    if gruppenkopf:
        out.append(gruppenkopf)
    out.append(" & ".join(koepfe) + r" \\")
    out.append(r"\midrule")
    for z in zeilen:
        if z == MITTE:
            out.append(r"\midrule")
        elif z == ABSTAND:
            out.append(r"\addlinespace")
        elif isinstance(z, str):
            out.append(z)
        else:
            out.append(" & ".join(str(c) for c in z) + r" \\")
    out += [r"\bottomrule", r"\end{tabularx}", r"\endgroup", ""]
    return "\n".join(out)

@dataclass
class Ausgabe:
    """Eine Abbildung oder Tabelle für die Arbeit samt Daten und Bildunterschrift."""
    art: str                 
    nummer: str              
    name: str                
    abschnitt: str           
    titel_kurz: str          
    unterschrift: str        
    label: str
    tex_code: str
    daten: pd.DataFrame
    datenbeschreibung: str
    rolle: str = "Hauptteil"  
    dateien: dict = field(default_factory=dict)

    @property
    def kapitelordner(self) -> str:
        return {"03": "03_Methodik", "04": "04_Ergebnisse", "A_": "06_Anhang", "B_": "06_Anhang",
                "C_": "06_Anhang"}[self.nummer[:2]]

    @property
    def dateiname(self) -> str:
        if self.art == "Abbildung":
            return f"{self.nummer}_{self.name}.tex"
        return f"{self.nummer}_tab_{self.name}.tex"

    @property
    def relativ(self) -> str:
        wurzel = "02_Abbildungen" if self.art == "Abbildung" else "03_Tabellen"
        return f"{wurzel}/{self.kapitelordner}/{self.dateiname}"

    @property
    def schluessel(self) -> str:
        """Kurzschlüssel für die Gliederung, z. B. A04_01 (Abbildung) oder T04_05 (Tabelle)."""
        return ("A" if self.art == "Abbildung" else "T") + self.nummer

    @property
    def csv_name(self) -> str:
        return f"{self.art}_{self.nummer}_{self.name}.csv"

    def umgebung(self) -> str:
        """figure- bzw. table-Umgebung wie in den vorhandenen Kapiteln der Arbeit."""
        if self.art == "Abbildung":
            return "\n".join([r"\begin{figure}[H]", r"  \centering", rf"  \input{{{self.relativ}}}",
                              rf"  \caption[{self.titel_kurz}]{{{self.unterschrift}}}", rf"  \label{{{self.label}}}",
                              r"\end{figure}"])
        return "\n".join([r"\begin{table}[H]", r"  \centering", rf"  \caption[{self.titel_kurz}]{{{self.unterschrift}}}",
                          rf"  \label{{{self.label}}}", rf"  \input{{{self.relativ}}}", r"\end{table}"])