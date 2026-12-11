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
#   06_Ergebnisse/05_Auswertung/src/ausgabe.py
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
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
import pandas as pd
from .basis import O_BILDER, O_DATEN, O_LATEX, O_PRUEF, fail, schreibe_csv
from .latexhilfe import kopfkommentar

GLIEDERUNG = [
    ("Methodik", [
        ("Modellentwicklung und Modellquantisierung", "sec:methodik_modellentwicklung",
         "Z2 bis Z5", ["T03_01"]),
        ("Embedded-Deployment und Inferenzmessungen", "sec:methodik_embedded",
         "Z6", ["T03_02"]),
    ]),
    ("Ergebnisse", [
        ("Datensatzerfassung und technische Datenprüfung", "sec:ergebnisse_datensatz",
         "Z1", ["T04_01"]),
        ("Kennlinien und Wertebereich der 4-Bit-Quantisierung", "sec:ergebnisse_vorversuch",
         "Z1 (Vorversuch)", ["T04_02"]),
        ("Modellentwicklung und Klassifikationsgüte", "sec:ergebnisse_modelle",
         "Z2, Z3", ["A04_01", "T04_03", "T04_04"]),
        ("Einfluss von Eingangs- und Modellquantisierung", "sec:ergebnisse_quantisierung",
         "Z2 bis Z4 (FF1)", ["A04_02", "T04_05"]),
        ("Betrieb mit geänderter Bildquelle", "sec:ergebnisse_kreuzbetrieb",
         "Z5 (FF2)", ["A04_03", "T04_06"]),
        ("Embedded-Inferenz und Laufzeitmessungen", "sec:ergebnisse_laufzeit",
         "Z6", ["A04_04", "T04_07", "T04_08"]),
        ("Speicherbedarf und Systemvergleich", "sec:ergebnisse_speicher",
         "Z6, Z7", ["T04_09", "T04_10"]),
        ("Ergänzende Untersuchungen", "sec:ergebnisse_robustheit",
         "Zusatzversuche", []),
        ("+Höhere Bildauflösung", "sec:zusatz_aufloesung", "", ["T04_11", "->T04_12"]),
        ("+Fehlerdiffusion vor der 4-Bit-Quantisierung", "sec:zusatz_fehlerdiffusion", "", ["T04_13"]),
        ("+Tensor-Arena im internen SRAM", "sec:zusatz_sram", "", ["->T04_14"]),
        ("+Dauertests", "sec:zusatz_dauertest", "Z6", ["T04_15", "->T04_16", "A04_06", "A04_07", "T04_17", "A04_08", "->TC_12"]),
    ]),
    ("Aufnahmeapparatur, Datenerfassung und digitale Forschungsartefakte", [
        ("Ablauf der Datenerfassung", "anh:ablauf_datenerfassung", "Z1", ["TA_03"]),
        ("Aufteilung und Verifikationsbilder", "anh:aufteilung", "Z1", ["TA_01", "TA_02"]),
    ]),
    ("Pilotstudie, Exportprüfung und Auswahlregeln", [
        ("Pilotstudie", None, "Z2 bis Z5", ["TB_01"]),
        ("Prüfung der QAT-Exporte", None, "Z3", ["TB_02"]),
        ("Auswahl von Messseed und INT8-Verfahren", None, "Z6", ["TB_03", "TB_04"]),
        ("Prüfung der PTQ-Kalibrierung", None, "Z3", ["TB_05"]),
    ]),
    ("Ergänzende Ergebnisse", [
        ("Klassifikationsgüte im Detail", None, "Z2, Z3", ["TC_01", "TC_02", "TC_03", "TC_10", "TC_14"]),
        ("Einordnung bei anderen Relevanzschwellen", None, "Z2 bis Z4", ["TC_13"]),
        ("Kreuzbetrieb und höhere Auflösung", None, "Z5, Zusatzversuche", ["TC_04", "TC_05", "TC_11"]),
        ("Messungen auf dem ESP32-S3", None, "Z5, Z6, Zusatzversuche", ["A04_05", "TC_06", "TC_07", "T04_12", "T04_14", "T04_16", "TC_12", "AC_01"]),
        ("Wertebereich der 4-Bit-Quantisierung", None, "Vorversuch", ["TC_09"]),
    ]),
]
KAPITELNUMMER = {"Methodik": "3", "Ergebnisse": "4"}
VERSATZ = {
    "Methodik": {"abschnitt": 2, "tabelle": 1, "abbildung": 0},
    "Aufnahmeapparatur, Datenerfassung und digitale Forschungsartefakte": {"abschnitt": 1, "tabelle": 2, "abbildung": 0},
}
VORSCHAU = "Vorschau_Abbildungen_und_Tabellen"
PRAEAMBEL = r"""\documentclass[11pt,a4paper,oneside,parskip=half,headings=normal]{scrreprt}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\IfFileExists{ngerman.ldf}{\usepackage[ngerman]{babel}}{}
\usepackage{lmodern}
\usepackage{microtype}
\usepackage[a4paper,left=27mm,right=27mm,top=25mm,bottom=25mm]{geometry}
\usepackage{setspace}
\setstretch{1.18}
\usepackage{amsmath,amssymb,mathtools}
\usepackage{siunitx}
\sisetup{locale=DE,per-mode=symbol}
\usepackage{graphicx}
\usepackage{tikz}
\usepackage{pgfplots}
\pgfplotsset{compat=1.18}
\usepgfplotslibrary{groupplots}
\usetikzlibrary{positioning,arrows.meta,calc,decorations.pathreplacing}
\usepackage{booktabs,longtable,tabularx,array,float,placeins}
\newcolumntype{Y}{>{\raggedright\arraybackslash}X}
\newcolumntype{L}[1]{>{\raggedright\arraybackslash}p{#1}}
\newcolumntype{C}[1]{>{\centering\arraybackslash}p{#1}}
\newcolumntype{R}[1]{>{\raggedleft\arraybackslash}p{#1}}
\usepackage[table]{xcolor}
\definecolor{THWSorange}{HTML}{F28C00}
\definecolor{THWSdark}{HTML}{343434}
\definecolor{LightGray}{HTML}{F2F3F4}
\definecolor{MidGray}{HTML}{6B7280}
\definecolor{AkzentBlau}{HTML}{3D6FA8}
\setkomafont{chapter}{\normalfont\bfseries\LARGE\color{THWSdark}}
\setkomafont{section}{\normalfont\bfseries\Large\color{THWSdark}}
\setkomafont{subsection}{\normalfont\bfseries\large\color{THWSdark}}
\setkomafont{caption}{\small}
\setkomafont{captionlabel}{\small\bfseries}
\setcounter{secnumdepth}{2}
\AtBeginDocument{\renewcommand{\figurename}{Abbildung}\renewcommand{\tablename}{Tabelle}%
  \renewcommand*{\contentsname}{Inhaltsverzeichnis}\renewcommand*{\listfigurename}{Abbildungsverzeichnis}%
  \renewcommand*{\listtablename}{Tabellenverzeichnis}}
\usepackage{hyperref}
\hypersetup{colorlinks=true,linkcolor=THWSdark,citecolor=THWSdark,urlcolor=THWSorange}
\usepackage[ngerman,capitalise,noabbrev,nameinlink]{cleveref}
\crefname{figure}{Abbildung}{Abbildungen}\Crefname{figure}{Abbildung}{Abbildungen}
\crefname{table}{Tabelle}{Tabellen}\Crefname{table}{Tabelle}{Tabellen}
\crefname{section}{Abschnitt}{Abschnitte}\Crefname{section}{Abschnitt}{Abschnitte}
"""

def _excel(k, pfad: Path):
    try:
        import openpyxl  # noqa: F401
    except ImportError:
        return False
    with pd.ExcelWriter(pfad, engine="openpyxl") as w:
        inhalt = pd.DataFrame([{"Blatt": f"{a.art[0]}{a.nummer}", "Art": a.art, "Datei in der Arbeit": a.relativ,
                                "Inhalt": a.titel_kurz, "Werte": a.datenbeschreibung} for a in k.ausgaben])
        inhalt.to_excel(w, sheet_name="Inhalt", index=False)
        for a in k.ausgaben:
            a.daten.to_excel(w, sheet_name=f"{a.art[0]}{a.nummer}_{a.name}"[:31], index=False)
        for blatt in w.book.worksheets:
            for spalte in blatt.columns:
                breite = max(len(str(c.value)) if c.value is not None else 0 for c in spalte[:60])
                blatt.column_dimensions[spalte[0].column_letter].width = min(max(10, breite + 2), 60)
            for zeile in blatt.iter_rows(min_row=2):
                for c in zeile:
                    if isinstance(c.value, float):
                        c.number_format = "0.000"
    return True

def nummern(k) -> dict:
    """Nummern aller Abschnitte, Abbildungen und Tabellen, beim Lauf aus der Reihenfolge in GLIEDERUNG hochgezählt.

    Kapitel: Nummer aus KAPITELNUMMER, Anhänge A, B, C, ... Abschnitte und Unterabschnitte werden je Kapitel ab dem Versatz
    aus VERSATZ gezählt,
    Abbildungen und Tabellen je Kapitel getrennt (wie in LaTeX). Ergebnis: Label -> Nummer, z. B. "tab:kontraste" -> "4.4".
    Die Vorschau zählt mit LaTeX-Zählern in derselben Reihenfolge, sodass beide Nummern übereinstimmen."""
    nach = {a.schluessel: a for a in k.ausgaben}
    nr = {}
    anhang = iter("ABCDEFGH")
    for kapitel, abschnitte in GLIEDERUNG:
        kap = KAPITELNUMMER.get(kapitel) or next(anhang)
        nr[f"kapitel:{kapitel}"] = kap
        v = VERSATZ.get(kapitel, {})
        n_abschnitt, n_unter = v.get("abschnitt", 0), 0
        n_tab, n_abb = v.get("tabelle", 0), v.get("abbildung", 0)
        for titel, sec_label, _, liste in abschnitte:
            if titel.startswith("+"):
                n_unter += 1
                nummer = f"{kap}.{n_abschnitt}.{n_unter}"
            else:
                n_abschnitt += 1
                n_unter = 0
                nummer = f"{kap}.{n_abschnitt}"
            nr[f"titel:{kapitel}:{titel}"] = nummer
            if sec_label:
                nr[sec_label] = nummer
            for s in liste:
                if s.startswith("->"):
                    continue
                a = nach[s]
                if a.art == "Abbildung":
                    n_abb += 1
                    nr[a.label] = f"{kap}.{n_abb}"
                else:
                    n_tab += 1
                    nr[a.label] = f"{kap}.{n_tab}"
    return nr

def bildname(a) -> str:
    """Dateiname (ohne Endung) des Einzelbilds einer Abbildung oder Tabelle in O_BILDER."""
    return f"{a.art}_{a.nummer}_{a.name}"

def _gliederung_pruefen(k):
    schluessel = {a.schluessel for a in k.ausgaben}
    in_gliederung = [s for _, abschnitte in GLIEDERUNG for _, _, _, liste in abschnitte for s in liste
                     if not s.startswith("->")]
    fehlend = schluessel - set(in_gliederung)
    unbekannt = set(in_gliederung) - schluessel
    if fehlend or unbekannt:
        fail(f"Gliederung der Vorschau unvollständig: fehlt {sorted(fehlend)}, unbekannt {sorted(unbekannt)}")

VORSCHAU_PRAEAMBEL = r"""\documentclass[11pt,a4paper,oneside,parskip=half]{scrartcl}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\IfFileExists{ngerman.ldf}{\usepackage[ngerman]{babel}}{}
\usepackage{lmodern}
\usepackage{microtype}
\usepackage[a4paper,left=25mm,right=25mm,top=25mm,bottom=25mm,headsep=8mm]{geometry}
\usepackage{amsmath,amssymb,mathtools}
\usepackage{siunitx}
\sisetup{locale=DE,per-mode=symbol}
\usepackage{graphicx}
\usepackage{tikz}
\usepackage{pgfplots}
\pgfplotsset{compat=1.18}
\usepgfplotslibrary{groupplots}
\usetikzlibrary{positioning,arrows.meta,calc,decorations.pathreplacing}
\usepackage{booktabs,longtable,tabularx,array,float,placeins}
\newcolumntype{Y}{>{\raggedright\arraybackslash}X}
\newcolumntype{L}[1]{>{\raggedright\arraybackslash}p{#1}}
\newcolumntype{C}[1]{>{\centering\arraybackslash}p{#1}}
\newcolumntype{R}[1]{>{\raggedleft\arraybackslash}p{#1}}
\usepackage[table]{xcolor}
\definecolor{THWSorange}{HTML}{F28C00}
\definecolor{THWSdark}{HTML}{343434}
\definecolor{LightGray}{HTML}{F2F3F4}
\definecolor{MidGray}{HTML}{6B7280}
\definecolor{AkzentBlau}{HTML}{3D6FA8}
\usepackage[labelfont=bf,labelsep=space,font=small,justification=raggedright,singlelinecheck=false,skip=4pt]{caption}
\usepackage[headsepline]{scrlayer-scrpage}
\usepackage{needspace}
\clearpairofpagestyles
\ihead{\small\itshape\color{MidGray}Ergebnisse \enspace·\enspace Tabellen und Abbildungen}
\ohead{\small\itshape\color{MidGray}THWS}
\cfoot*{\small\pagemark}
\pagestyle{scrheadings}
\setkomafont{section}{\normalfont\Large}
\setkomafont{subsection}{\normalfont\bfseries\large}
\setkomafont{subsubsection}{\normalfont\bfseries}
\setcounter{secnumdepth}{0}
\newcommand{\ziele}[1]{{\small\color{MidGray}#1\par}\medskip}
\AtBeginDocument{\renewcommand{\figurename}{Abbildung}\renewcommand{\tablename}{Tabelle}}
\usepackage[hidelinks]{hyperref}
\hypersetup{pdftitle={Ergebnisse: Tabellen und Abbildungen}}
\usepackage[ngerman,capitalise,noabbrev,nameinlink]{cleveref}
\crefname{figure}{Abbildung}{Abbildungen}\Crefname{figure}{Abbildung}{Abbildungen}
\crefname{table}{Tabelle}{Tabellen}\Crefname{table}{Tabelle}{Tabellen}
\crefname{section}{Abschnitt}{Abschnitte}\Crefname{section}{Abschnitt}{Abschnitte}
"""

def _kurzumgebung(a):
    """Abbildung bzw. Tabelle mit Kurztitel als Unterschrift (die ausführliche Bildunterschrift steht in der Arbeit).
    Die Nummer vergibt LaTeX selbst über die Zähler figure und table."""
    umg = "figure" if a.art == "Abbildung" else "table"
    zeilen = [rf"\begin{{{umg}}}[H]", r"  \centering"]
    if a.art == "Abbildung":
        zeilen += [rf"  \input{{{a.relativ}}}", rf"  \caption{{{a.titel_kurz}}}", rf"  \label{{{a.label}}}"]
    else:
        zeilen += [rf"  \caption{{{a.titel_kurz}}}", rf"  \label{{{a.label}}}", rf"  \input{{{a.relativ}}}"]
    return zeilen + [rf"\end{{{umg}}}"]

def vorschau_tex(k, nr) -> str:
    """Vorschau aller Abbildungen und Tabellen in der Gliederung: je Abschnitt Ziele, Abbildungen, Tabellen.
    Abschnittsnummern kommen aus nummern(), Abbildungs- und Tabellennummern zählt LaTeX je Kapitel hoch."""
    nach = {a.schluessel: a for a in k.ausgaben}
    z = [VORSCHAU_PRAEAMBEL, r"\begin{document}"]
    for kapitel, abschnitte in GLIEDERUNG:
        kap = nr[f"kapitel:{kapitel}"]
        kopf = f"Kapitel {kap}" if kapitel in KAPITELNUMMER else f"Anhang {kap}"
        z += [r"\clearpage", rf"\section{{{kopf}: {kapitel}}}",
              rf"\setcounter{{table}}{{{VERSATZ.get(kapitel, {}).get('tabelle', 0)}}}"
              rf"\setcounter{{figure}}{{{VERSATZ.get(kapitel, {}).get('abbildung', 0)}}}",
              rf"\renewcommand{{\thetable}}{{{kap}.\arabic{{table}}}}\renewcommand{{\thefigure}}{{{kap}.\arabic{{figure}}}}"]
        for i, (titel, _, ziele, liste) in enumerate(abschnitte, start=1):
            unter = titel.startswith("+")
            if kapitel == "Ergebnisse" and not unter and i > 1:
                z.append(r"\clearpage")
            z.append(r"\Needspace*{14\baselineskip}")
            z.append(rf"\{'subsubsection' if unter else 'subsection'}{{{nr[f'titel:{kapitel}:{titel}']}\enspace {titel.lstrip('+')}}}")
            if ziele:
                zeile = ziele.replace("·", "\\enspace·\\enspace")
                z.append("\\ziele{" + zeile + "}")
            for s in liste:
                if s.startswith("->"):
                    ziel = nach[s[2:]]
                    z.append(rf"\ziele{{Siehe \cref{{{ziel.label}}} im Anhang.}}")
                    continue
                z += _kurzumgebung(nach[s]) + [""]
    z.append(r"\end{document}")
    return "\n".join(z) + "\n"

def schreiben(k, version, kompilieren=True):
    latex = k.ordner(O_LATEX)
    daten = k.ordner(O_DATEN)
    _gliederung_pruefen(k)
    k.nummern = nummern(k)
    for a in k.ausgaben:
        ziel = latex / a.relativ
        ziel.parent.mkdir(parents=True, exist_ok=True)
        ziel.write_text(kopfkommentar(a.relativ, f"{a.art} {a.nummer}: {a.titel_kurz}", f"{O_DATEN}/{a.csv_name}", version, a.unterschrift, a.label)
                        + a.tex_code, encoding="utf-8")
        schreibe_csv(a.daten, daten / a.csv_name)
        for rel, inhalt in a.dateien.items():
            (latex / rel).parent.mkdir(parents=True, exist_ok=True)
            (latex / rel).write_bytes(inhalt)
            k.reg.add(f"{O_LATEX}/{Path(rel).parent.as_posix()}", Path(rel).name, "LaTeX", f"{a.art} {a.nummer}: eingebundenes Bild")
        k.reg.add(O_DATEN, a.csv_name, "Daten", f"{a.art} {a.nummer}: {a.datenbeschreibung}")
        k.reg.add(f"{O_LATEX}/{Path(a.relativ).parent.as_posix()}", Path(a.relativ).name, "LaTeX", f"{a.art} {a.nummer}: {a.titel_kurz}")
    (latex / f"{VORSCHAU}.tex").write_text(vorschau_tex(k, k.nummern), encoding="utf-8")
    k.reg.add(O_LATEX, f"{VORSCHAU}.tex", "LaTeX", "Vorschau aller Abbildungen und Tabellen in der Gliederung der Arbeit")
    k.excel = _excel(k, daten / "Alle_Daten_Abbildungen_und_Tabellen.xlsx")
    if k.excel:
        k.reg.add(O_DATEN, "Alle_Daten_Abbildungen_und_Tabellen.xlsx", "Daten",
                  "Alle Daten in einer Excel-Datei: Blatt „Inhalt“ und ein Blatt je Abbildung und Tabelle")
    k.vorschau = {"pdf": False, "bilder": False, "warnungen": []}
    if kompilieren:
        _vorschau(k, latex)

def _pdflatex(arbeitsordner: Path, datei: str, durchlaeufe=1):
    for _ in range(durchlaeufe):
        r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", datei], cwd=arbeitsordner,
                           capture_output=True, text=True, timeout=600)
        if r.returncode != 0:
            fehler = "\n".join(z for z in r.stdout.splitlines() if z.startswith("!") or z.startswith("l."))
            fail(f"LaTeX-Fehler in {datei}:\n{fehler[:1500]}")
    return (arbeitsordner / datei.replace(".tex", ".log")).read_text(encoding="latin-1")

def _vorschau(k, latex: Path):
    if shutil.which("pdflatex") is None:
        k.vorschau["warnungen"].append("pdflatex nicht gefunden – Vorschau-PDF und Einzelbilder wurden nicht erzeugt.")
        return
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        shutil.copytree(latex, tmp, dirs_exist_ok=True)
        log = _pdflatex(tmp, f"{VORSCHAU}.tex", 3)
        for b in re.findall(r"Overfull \\hbox \(([\d.]+)pt too wide\)", log):
            if float(b) > 1.0:
                k.vorschau["warnungen"].append(f"Vorschau: Overfull \\hbox ({b} pt) – Breite prüfen")
        if re.search(r"There were undefined references", log):
            k.vorschau["warnungen"].append("Vorschau: undefinierte Verweise")
        shutil.copy(tmp / f"{VORSCHAU}.pdf", latex / f"{VORSCHAU}.pdf")
        k.reg.add(O_LATEX, f"{VORSCHAU}.pdf", "LaTeX", "Kompilierte Vorschau aller Abbildungen und Tabellen")
        k.vorschau["pdf"] = True
        bilder = k.ordner(O_BILDER)
        fehlende_png = []
        einzel = PRAEAMBEL.replace(r"\documentclass[11pt,a4paper,oneside,parskip=half,headings=normal]{scrreprt}",
                                   r"\documentclass[border=2mm]{standalone}")
        einzel = "\n".join(z for z in einzel.splitlines() if not z.startswith(r"\setkomafont") and "secnumdepth" not in z
                           and "geometry" not in z and "figurename" not in z and "tablename" not in z)
        einzel += "\n\\usepackage{xcolor}\n\\pagecolor{white}\n"
        for a in k.ausgaben:
            name = bildname(a)
            inhalt = (rf"\input{{{a.relativ}}}" if a.art == "Abbildung"
                      else r"\begin{minipage}{156mm}\centering" + "\n" + rf"\input{{{a.relativ}}}" + "\n" + r"\end{minipage}")
            (tmp / f"{name}.tex").write_text(einzel + "\n\\begin{document}\n" + inhalt + "\n\\end{document}\n", encoding="utf-8")
            _pdflatex(tmp, f"{name}.tex")
            shutil.copy(tmp / f"{name}.pdf", bilder / f"{name}.pdf")
            if a.art == "Abbildung":
                breite = _pdf_breite_mm(tmp / f"{name}.pdf")
                if breite is not None and breite > 156 + 4:
                    k.vorschau["warnungen"].append(f"Abbildung {a.nummer} ist {breite:.0f} mm breit (Textbreite 156 mm)")
                _svg(tmp / f"{name}.pdf", bilder / f"{name}.svg")
            if not _png(tmp / f"{name}.pdf", bilder / f"{name}.png"):
                fehlende_png.append(name)
            endungen = [e for e in (".pdf", ".svg", ".png") if (bilder / f"{name}{e}").exists()]
            k.reg.add(O_BILDER, f"{name} ({', '.join(endungen)})", "Bild", f"{a.art} {a.nummer}: {a.titel_kurz} (ohne Bildunterschrift)")
        k.vorschau["bilder"] = not fehlende_png
        if fehlende_png:
            k.vorschau["warnungen"].append(
                "Keine PNG-Bilder erzeugt (weder pdftoppm noch PyMuPDF gefunden). Abhilfe: pip install pymupdf "
                "oder Poppler installieren (macOS: brew install poppler).")
    if k.vorschau["warnungen"]:
        (k.ordner(O_PRUEF) / "latex_vorschau_warnungen.txt").write_text("\n".join(k.vorschau["warnungen"]) + "\n", encoding="utf-8")

def _pymupdf():
    try:
        import pymupdf
        return pymupdf
    except ImportError:
        try:
            import fitz
            return fitz
        except ImportError:
            return None

def _png(pdf: Path, ziel: Path, dpi=170) -> bool:
    """PDF-Seite als PNG: pdftoppm (Poppler), sonst PyMuPDF."""
    if shutil.which("pdftoppm"):
        subprocess.run(["pdftoppm", "-r", str(dpi), "-png", "-singlefile", str(pdf), str(ziel.with_suffix(""))],
                       capture_output=True, timeout=120)
        if ziel.exists():
            return True
    mu = _pymupdf()
    if mu is None:
        return False
    with mu.open(str(pdf)) as dok:
        dok[0].get_pixmap(dpi=dpi, alpha=False).save(str(ziel))
    return ziel.exists()

def _svg(pdf: Path, ziel: Path) -> bool:
    """PDF-Seite als SVG: pdftocairo (Poppler), sonst PyMuPDF."""
    if shutil.which("pdftocairo"):
        subprocess.run(["pdftocairo", "-svg", str(pdf), str(ziel)], capture_output=True, timeout=120)
        if ziel.exists():
            return True
    mu = _pymupdf()
    if mu is None:
        return False
    with mu.open(str(pdf)) as dok:
        ziel.write_text(dok[0].get_svg_image(text_as_path=True), encoding="utf-8")
    return True

def _pdf_breite_mm(pdf: Path):
    if shutil.which("pdfinfo"):
        r = subprocess.run(["pdfinfo", str(pdf)], capture_output=True, text=True)
        m = re.search(r"Page size:\s+([\d.]+) x", r.stdout)
        return float(m.group(1)) / 72 * 25.4 if m else None
    mu = _pymupdf()
    if mu is None:
        return None
    with mu.open(str(pdf)) as dok:
        return dok[0].rect.width / 72 * 25.4