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
#   06_Ergebnisse/05_Auswertung/src/readme.py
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
from collections import OrderedDict
import numpy as np
import pandas as pd
from .ausgabe import GLIEDERUNG, KAPITELNUMMER, VORSCHAU, bildname
from .basis import O_BILDER, O_DATEN, O_LATEX, O_PRUEF, O_ROH, O_WEITERE, ganzzahl, zahl
from .k09_kennzahlen import DATEI_CSV, DATEI_XLSX, ZIELE
from .k10_abdeckung import DATEI as DATEI_ABDECKUNG

ORDNERTITEL = OrderedDict([
    ("01_Methodik_und_Versuchsplan", "Methodik und Versuchsplan"),
    ("02_Klassifikationsguete", "Klassifikationsgüte"),
    ("03_Quantisierungseffekte", "Quantisierungseffekte"),
    ("04_Kreuzbetrieb", "Kreuzbetrieb"),
    ("05_Ressourcen_ESP32S3", "Ressourcen auf dem ESP32-S3"),
    ("06_Systembewertung", "Systembewertung"),
    ("07_Zusatzversuche", "Zusatzversuche"),
])

def _anker(text: str) -> str:
    """GitHub-Anker einer Überschrift."""
    t = text.strip().lower()
    t = re.sub(r"[^\w\- äöüß]", "", t)
    return t.replace(" ", "-")

def _klartext(t: str, nummern: dict) -> str:
    """LaTeX einer Bildunterschrift in lesbaren Text umwandeln (nur Darstellung, Inhalt unverändert)."""
    art = {"tab": "Tabelle", "fig": "Abbildung", "sec": "Abschnitt", "eq": "Gleichung"}

    def cref(m):
        teile = []
        for lab in m.group(2).split(","):
            lab = lab.strip()
            teile.append(f"{art.get(lab.split(':')[0], '')} {nummern.get(lab, lab)}".strip())
        return " und ".join(teile)

    t = re.sub(r"\\([cC])ref\{([^}]*)\}", cref, t)
    komma = lambda x: x.replace(".", ",")  # noqa: E731
    t = re.sub(r"\\qty\{([^}]*)\}\{\\([a-z]+)\}", lambda m: f"{komma(m.group(1))} {_einheit(m.group(2))}", t)
    t = re.sub(r"\\qty\{([^}]*)\}\{([^}]*)\}", lambda m: f"{komma(m.group(1))} {_einheit(m.group(2))}", t)
    t = re.sub(r"\\num(\[[^]]*\])?\{([^}]*)\}", lambda m: komma(m.group(2)), t)
    t = re.sub(r"\$([^$]*)\$", lambda m: m.group(1).replace(r"\times", "×").replace(r"\pm", "±").replace("\\", ""), t)
    t = re.sub(r"\\textsuperscript\{([^}]*)\}", r"\1", t)
    t = re.sub(r"\\(textbf|textit|emph|texttt|mathrm)\{([^}]*)\}", r"\2", t)
    t = t.replace(r"\%", "%").replace("~", " ").replace(r"\,", " ").replace("--", "–").replace(r"\&", "&")
    t = re.sub(r"\\[a-zA-Z]+\s*", "", t)
    return re.sub(r"\s+", " ", t.replace("{", "").replace("}", "")).strip()

def _einheit(e: str) -> str:
    e = e.replace("\\", "")
    return {"millisecond": "ms", "percent": "%", "second": "s", "minute": "min", "kibibyte": "KiB",
            "mebibyte": "MiB", "megahertz": "MHz", "byte": "Byte"}.get(e, e)

def _zelle(v) -> str:
    if isinstance(v, (bool, np.bool_)):
        return "ja" if v else "nein"
    if isinstance(v, (int, np.integer)):
        return ganzzahl(v)
    if isinstance(v, (float, np.floating)):
        if not np.isfinite(v):
            return "–"
        if float(v).is_integer() and abs(v) >= 1:
            return ganzzahl(v)
        return zahl(v, 3 if abs(v) < 10 else 2)
    if v is None or (isinstance(v, str) and v in ("", "nan")):
        return "–"
    return str(v).replace("|", "\\|").replace("\n", " ")

def _ziele_in(text: str) -> set:
    """Ziele, die eine Zeile der Gliederung nennt (z. B. „Z2 bis Z5“, „Z5, Z6, Zusatzversuche“)."""
    ziele = set()
    for a, b in re.findall(r"Z(\d) bis Z(\d)", text):
        ziele |= {f"Z{n}" for n in range(int(a), int(b) + 1)}
    ziele |= {f"Z{n}" for n in re.findall(r"Z(\d)", text)}
    if "Zusatz" in text:
        ziele.add("Zusatz")
    return ziele

def _ziele(k):
    """Übersicht: welches Ziel in welchen Abschnitten des Ergebniskapitels behandelt wird (ohne Bewertung)."""
    nr = k.nummern
    abschnitte = {z: [] for z in ZIELE}
    for kapitel, liste in GLIEDERUNG:
        if kapitel != "Ergebnisse":
            continue
        oberziele = set()
        for titel, _, ziele, _ in liste:
            gefunden = _ziele_in(ziele) if ziele else set()
            if not titel.startswith("+"):
                oberziele = gefunden
            elif not gefunden:
                gefunden = oberziele
            nummer = nr[f"titel:{kapitel}:{titel}"]
            kopf = f"{nummer} {titel.lstrip('+')}"
            for z in gefunden:
                if z in abschnitte and kopf not in abschnitte[z]:
                    abschnitte[z].append(kopf)
    z = ["| Ziel | Inhalt | Forschungsfrage | Ergebnisse in Abschnitt |", "|---|---|---|---|"]
    for ziel, (ff, titel) in ZIELE.items():
        links = ", ".join(f"[{kopf.split(' ', 1)[0]}](#{_anker(kopf)})" for kopf in abschnitte.get(ziel, []))
        z.append(f"| {ziel} | {titel} | {ff} | {links or '–'} |")
    z += ["", f"Kennzahlen je Ziel und Forschungsfrage mit Verweis auf die zugehörige Abbildung oder Tabelle: "
          f"[`{DATEI_XLSX}`]({DATEI_XLSX}) bzw. [`{DATEI_CSV}`]({DATEI_CSV}). Ob für jedes Ziel alle nötigen Größen "
          f"vorliegen, prüft die Auswertung bei jedem Lauf ([Prüfprotokoll](#prüfprotokoll), "
          f"[`{DATEI_ABDECKUNG}`]({O_PRUEF}/{DATEI_ABDECKUNG})).", ""]
    return z

def _ausgaben(k):
    """Abbildungen und Tabellen in der Gliederung, jeweils als Bild mit Kurztitel und Dateien. Nummern wie in der Vorschau."""
    nr = k.nummern
    nach = {a.schluessel: a for a in k.ausgaben}
    abschnitte = OrderedDict()
    for kapitel, liste in GLIEDERUNG:
        kap = nr[f"kapitel:{kapitel}"]
        kopf = f"Kapitel {kap} – {kapitel}" if kapitel in KAPITELNUMMER else f"Anhang {kap} – {kapitel}"
        z = []
        for titel, _, ziele, schluessel in liste:
            z += [f"{'####' if titel.startswith('+') else '###'} {nr[f'titel:{kapitel}:{titel}']} {titel.lstrip('+')}", ""]
            if ziele:
                z += [f"<sub>{ziele}</sub>", ""]
            for s in schluessel:
                if s.startswith("->"):
                    ziel = nach[s[2:]]
                    z += [f"<sub>Siehe {ziel.art} {nr[ziel.label]} im Anhang.</sub>", ""]
                    continue
                a = nach[s]
                titel_a = _klartext(a.titel_kurz, nr)
                z.append(f"**{a.art} {nr[a.label]}** {titel_a} <sub>(`{bildname(a)}`)</sub>")
                z.append("")
                if getattr(k, "vorschau", {}).get("bilder"):
                    z += [f"![{titel_a}]({O_BILDER}/{bildname(a)}.png)", ""]
                z += [f"<sub>[LaTeX]({O_LATEX}/{a.relativ}) · [Daten]({O_DATEN}/{a.csv_name}) · "
                      f"[PDF]({O_BILDER}/{bildname(a)}.pdf)</sub>", ""]
        abschnitte[kopf] = z
    return abschnitte

def _weitere(k):
    gruppen = OrderedDict()
    for e in [e for e in k.reg.eintraege if e.kapitel.startswith(O_WEITERE)]:
        teile = e.kapitel.split("/")
        titel = ORDNERTITEL.get(teile[1], teile[1]) if len(teile) > 1 else ""
        if len(teile) > 2:
            titel += " · " + re.sub(r"^\d+_", "", teile[2]).replace("_", " ")
        gruppen.setdefault(titel, []).append(e)
    z = ["| Bereich | Datei | Inhalt |", "|---|---|---|"]
    for titel, liste in gruppen.items():
        for j, e in enumerate(liste):
            z.append(f"| {titel if j == 0 else ''} | [`{e.datei}`]({e.kapitel}/{e.datei}) | {_zelle(e.inhalt)} |")
    return z + [""]

def _rohdaten(k):
    z = ["| Datei | Inhalt | Zeilen |", "|---|---|---:|"]
    for e in sorted((e for e in k.reg.eintraege if e.kapitel == O_ROH), key=lambda e: e.datei):
        pfad = k.out / e.kapitel / e.datei
        n = sum(1 for _ in open(pfad, encoding="utf-8")) - 1 if pfad.is_file() else 0
        z.append(f"| [`{e.datei}`]({O_ROH}/{e.datei}) | {_zelle(e.inhalt)} | {ganzzahl(n)} |")
    return z + [""]

def _pruefung(k):
    p = k.pruefungen
    abd = p.bereich == "Abdeckung"
    zaehl = p[~abd].ergebnis.value_counts()
    z = [f"**Technische Prüfungen:** {int((~abd).sum())}, davon {int(zaehl.get('bestanden', 0))} bestanden · "
         f"{int(zaehl.get('Hinweis', 0))} {'Hinweis' if int(zaehl.get('Hinweis', 0)) == 1 else 'Hinweise'} · "
         f"{int(zaehl.get('FEHLER', 0))} Fehler  ",
         f"**Abdeckung der Ziele:** {int((p[abd].ergebnis == 'bestanden').sum())} von {int(abd.sum())} Anforderungen erfüllt  ",
         f"Vollständige Liste: [`{O_PRUEF}/pruefungen.csv`]({O_PRUEF}/pruefungen.csv)", ""]
    besonders = p[p.ergebnis != "bestanden"]
    if len(besonders):
        z += ["| Bereich | Prüfung | Ergebnis | Detail |", "|---|---|---|---|"]
        z += [f"| {r.bereich} | {_zelle(r.pruefung)} | {r.ergebnis} | {_zelle(r.detail)} |" for r in besonders.itertuples()]
        z.append("")
    bereiche = ", ".join(f"{b} ({n})" for b, n in p.bereich.value_counts(sort=False).items())
    return z + [f"Geprüfte Bereiche: {bereiche}.", ""]

def _festlegungen(k):
    return [
        "- Änderungen sind immer Ziel minus Referenz in Prozentpunkten (pp), Mittel über fünf Seeds.",
        "- Intervalle: gekreuzter, reskalierter Bootstrap über Testszenen und Seeds (90 % und 95 %); Exact Match deskriptiv.",
        f"- Einordnung gegen die vorab festgelegte Relevanzschwelle ±{zahl(k.schwelle, 1)} pp: relevant, nachweisbar, "
        "praktisch äquivalent oder nicht entscheidbar (Regel wie in der Methodik der Arbeit).",
        "- Bildquellen: 8 Bit, 4 Bit R (Rundung, q = (15x + 127) // 255, Rückabbildung 17q) und 4 Bit A (Abschneiden der unteren "
        "vier Bit, q = x >> 4, Rückabbildung 16q + 8).",
        "- ESP32-S3: Modellartefakte des Messseeds, Median über 1200 Aufrufe, Tensor-Arena im PSRAM, sofern nicht anders angegeben.",
        "- Kamera-Dauertest: Hauptlauf und Wiederholungsläufe mit unveränderter Firmware und Szene; ob ein Lauf bestanden hat, "
        "entscheidet das Testprotokoll.",
        "",
    ]

def run(k, kennung, pfade=None):
    teile = OrderedDict()
    teile["Ziele und Forschungsfragen"] = _ziele(k)
    teile.update(_ausgaben(k))
    teile["Weitere Auswertungen"] = _weitere(k)
    teile["Rohdaten"] = _rohdaten(k)
    teile["Prüfprotokoll"] = _pruefung(k)
    teile["Festlegungen"] = _festlegungen(k)
    z = ["# Ergebnisse der Auswertung", "", f"<!-- {kennung} -->", "",
         "Werte, Tabellen und Abbildungen aus Datensatz, Modellentwicklung, Mikrocontroller-Messungen und Kamera-Dauertest, gegliedert wie "
         "die Arbeit. Der Ordner zeigt die Ergebnisse, die Deutung steht in der Arbeit.", "",
         "Abschnitte, Abbildungen und Tabellen tragen dieselben Nummern wie in der Arbeit. Eindeutig zuordnen lassen sie sich "
         "außerdem über ihre Kennung (Dateiname) und ihr LaTeX-Label, das in der Arbeit gleich ist.", "",
         f"**Alle Abbildungen und Tabellen als PDF:** [`{VORSCHAU}.pdf`]({O_LATEX}/{VORSCHAU}.pdf)", "",
         " · ".join(f"[{t}](#{_anker(t)})" for t in teile), ""]
    for titel, inhalt in teile.items():
        z += [f"## {titel}", ""] + inhalt
    (k.out / "README.md").write_text("\n".join(z) + "\n", encoding="utf-8")