<div align="center">

# 06 · Ergebnisse · 05 Auswertung

**Unabhängige Nachrechnung aller Ergebnisse und Erzeugung der Abbildungen und Tabellen der Arbeit**

Teil der Bachelorarbeit *„Systematische Analyse der Trade-offs zwischen Eingangs- und Modellquantisierung<br>in einer CNN-basierten Embedded-Vision-Pipeline auf einem ESP32-S3-Mikrocontroller“*

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![LaTeX](https://img.shields.io/badge/LaTeX-pgfplots_·_siunitx-008080?logo=latex&logoColor=white)
![Bootstrap](https://img.shields.io/badge/Bootstrap-10.000_Ziehungen-555)

[Aufgabe](#aufgabe) · [Ausführen](#ausführen) · [Eingänge](#eingänge) · [Aufbau des Codes](#aufbau-des-codes) · [Festlegungen](#festlegungen) · [Ergebnisse](../06_Finale_Ergebnisse/README.md)

</div>

---

## Aufgabe

Dieser Ordner enthält das Programm, das aus den Rohergebnissen der Teilprojekte alle Zahlen, Abbildungen und Tabellen der Arbeit erzeugt. Es liest die vier Ergebnisordner unter [`06_Ergebnisse`](../README.md), rechnet jede berichtete Kennzahl **selbst aus den Einzelvorhersagen und Einzelmessungen** nach, vergleicht sie mit den Werten der Teilprojekte und schreibt alles in den Ergebnisordner [`06_Finale_Ergebnisse`](../06_Finale_Ergebnisse/README.md).

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/readme/ablauf_dark.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/images/readme/ablauf_light.png">
  <img src="docs/images/readme/ablauf_light.png" width="100%" alt="Ablauf der Auswertung: vier Eingabeordner, Laden, Prüfen, Berechnen, Ausgeben und Aufbau des Ergebnisordners 06_Finale_Ergebnisse">
</picture>
</p>

- **Nur lesen:** Es wird nichts trainiert, geflasht oder gemessen, und die Eingabeordner werden nicht verändert.
- **Keine Zahl von Hand:** Abbildungen und Tabellen der Arbeit werden unverändert aus dem Ergebnisordner übernommen. Jede Zahl lässt sich so bis zu den Rohdaten zurückverfolgen.
- **Nur darstellen:** Im Code stehen keine Ergebnisaussagen. Einordnungen wie „relevant“ oder „dominiert“ folgen allein aus vorab festgelegten Regeln (Relevanzschwelle, Pareto-Dominanz).
- **Reproduzierbar:** Der Bootstrap nutzt einen festen Startwert. Ein erneuter Lauf mit denselben Eingaben erzeugt dieselben Dateien.

## Ausführen

Einmalig im Ordner `06_Ergebnisse/05_Auswertung`:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Danach mit vier Eingabeordnern und einem Ausgabeordner:

```bash
./run_all.sh ../01_Datensatz ../02_Modellentwicklung \
             ../03_Mikrocontroller_Inferenz ../04_Mikrocontroller_Stabilitaetstest \
             ../Ergebnisse_neu
```

Ein Lauf dauert etwa eine Minute.

| | |
|---|---|
| **Ohne Parameter** | `run_all.sh` liest die Pfade aus [`config/pfade.json`](config/pfade.json), relativ zum Ordner `05_Auswertung`. |
| **Vorschau-PDF und Einzelbilder** | brauchen `pdflatex` (TeX Live oder MacTeX). PNG und SVG entstehen mit Poppler oder dem Python-Paket `pymupdf`. |
| **Ohne LaTeX** | oder mit `--ohne-vorschau` entstehen alle `.tex`-, CSV- und Excel-Dateien trotzdem. |
| **Ausgabeordner** | wird jedes Mal vollständig neu erzeugt. Ein vorhandener Ordner wird nur ersetzt, wenn er leer ist oder von dieser Auswertung stammt. |

> **Achtung**  
> Die Pfade in der mitgelieferten `config/pfade.json` haben die Form `../06_Ergebnisse/01_Datensatz` und zeigen relativ zu `05_Auswertung` auf einen nicht vorhandenen Ordner. Die fünf Pfade daher wie oben ausdrücklich übergeben.

## Eingänge

| Ordner | Verwendet |
|---|---|
| [`01_Datensatz`](../01_Datensatz/) | Aufnahmeplan zur Plausibilitätsprüfung, eingefrorene Kamerakonfiguration (Tabelle A.3) und, falls vorhanden, die 8-Bit-Bilder für die Bildstatistik des Vorversuchs |
| [`02_Modellentwicklung`](../02_Modellentwicklung/) | je genau ein abgeschlossener Durchlauf von Hauptvergleich, 128 × 128, Fehlerdiffusion, PTQ-Diagnose und Perzentiltest: Vorhersagen je Bild und Seed, Pilotstudie, Protokolle |
| [`03_Mikrocontroller_Inferenz`](../03_Mikrocontroller_Inferenz/) | Einzelmessungen und Zusammenfassungen aller Bedingungen bei 96 × 96, 128 × 128 und mit Fehlerdiffusion, Referenzausgaben, Modelle, Manifest, Inferenz-Dauertests |
| [`04_Mikrocontroller_Stabilitaetstest`](../04_Mikrocontroller_Stabilitaetstest/) | Kamera-Dauertests (Hauptlauf und Wiederholungen) mit Zyklen, Registern, Ereignissen und Prüfbildern sowie die Rechenzeit der Grauwertquantisierung |

Fehlt etwas oder liegen mehrere Durchläufe vor, bricht die Auswertung mit einer klaren Meldung ab. Die Namen der Kameraläufe stehen in [`config/auswertung.json`](config/auswertung.json).

## Aufbau des Codes

Die Module `k01` bis `k11` folgen den Zielen Z1 bis Z7 der Arbeit.

| Modul | Inhalt | Ziel |
|---|---|---|
| `start.py`, `laden.py` | Einstieg, Pfade, Finden und Lesen aller Eingaben | |
| `k00_pruefung.py` | Prüfprotokoll: vergleicht die eigenen Werte mit denen der Teilprojekte | |
| `k01_rohdaten.py` | strukturierte Rohdaten: Bildliste, Einzelvorhersagen, Einzelaufrufe, Dauertests | |
| `k02_methodik.py` | Aufteilung, Trainingsplan, Pilotstudie, Kalibrierung, INT8-Präferenz, Messseed, Messbedingungen | Z1 |
| `k03_guete.py` | Güte der neun Konfigurationen, F1 je Bauteilart, Fehler je Szene, Lichtprofil und Kamerawinkel | Z2, Z3 |
| `k04_quantisierung.py` | Kontraste der Bildquellen und Verfahren, Wechselwirkung, Entscheidungswechsel, BCE und Brier-Score | Z2–Z4 |
| `k05_kreuzbetrieb.py` | Betrieb mit geänderter Bildquelle in beide Richtungen | Z5 |
| `k06_ressourcen.py` | Speicher, Laufzeit, Zusammensetzung der Modelldateien, Rechenzeit der Grauwertquantisierung | Z6 |
| `k07_systembewertung.py` | Pareto-Prüfung und Toleranzbetrachtung | Z7 |
| `k08_zusatzversuche.py` | 128 × 128, Fehlerdiffusion, SRAM, Inferenz-Dauertests, Perzentiltest, PTQ-Diagnose | |
| `k11_kameratest.py`, `kameratest_ausgaben.py` | Kamera-Dauertests: Zeiten je Teilschritt, Entscheidungen, Bildausfälle, Prüfungen | |
| `k09_kennzahlen.py`, `k10_abdeckung.py` | Kennzahlen je Ziel und Forschungsfrage, dazu die Prüfung, dass jede Anforderung vollständig belegt ist | Z1–Z7 |
| `statistik.py` | gekreuzter, reskalierter Bootstrap über Seeds und Testszenen, Einordnung | |
| `bildstatistik.py` | Bildstatistik des Vorversuchs direkt aus den 8-Bit-Bildern | |
| `abbildungen.py`, `tabellen.py`, `anhang.py`, `latexhilfe.py` | Abbildungen als pgfplots, Tabellen für Kapitel 3, 4 und die Anhänge | |
| `ausgabe.py`, `readme.py`, `basis.py` | Schreiben von LaTeX, CSV und Excel, Vorschau-PDF, README des Ergebnisordners, Zahlenformat | |

Alle Module liegen in [`src/`](src/). [`tests/test_bildstatistik.py`](tests/test_bildstatistik.py) prüft die Bildstatistik an synthetischen Bildern gegen den Perzentiltest der Modellentwicklung.

## Festlegungen

| Thema | Festlegung |
|---|---|
| Bildquellen | `8bit`, `4bit_round` (R, `q = (15x + 127) // 255`, Rückabbildung `17q`), `4bit_cut` (A, `q = x >> 4`, Rückabbildung `16q + 8`) |
| Vorzeichen | Änderung = Ziel minus Referenz, z. B. 4 Bit − 8 Bit, A − R, INT8 − FP32, Kreuzbetrieb − regulär |
| Eigene Berechnung | Alle berichteten Werte entstehen aus den Rohdaten. Die Werte der Teilprojekte erscheinen nur als Vergleich im Prüfprotokoll. Übernommen werden nur Größen ohne gespeicherte Rohdaten, etwa die schichtweisen Aktivierungsfehler der PTQ-Diagnose. |
| Statistik | Makro-F1-Kontraste mit gekreuztem Bootstrap (10.000 Ziehungen, fester Startwert), Relevanzschwelle 1 pp, ergänzend 0,5 und 2 pp, Exact Match nur beschreibend |
| Dauertests | Ob ein Lauf bestanden ist, entscheidet das Testprotokoll. Die Auswertung zählt nach und berechnet beschreibende Kennzahlen (Median, 95. Perzentil, Minimum, Maximum). |
| Abbildungen | pgfplots-Dateien ohne Titel, höchstens 156 mm breit, eingebunden mit `\input{…}` |
| Tabellen | `tabularx`, `booktabs` und `\num{…}` (siunitx, deutsches Zahlenformat) |

---

## Mehr zum Projekt

Einen Überblick über die gesamte Arbeit gibt das [Haupt-README](../../README.md). Eine grafisch aufbereitete Fassung und weitere Projekte gibt es auf [**olli-br.de**](http://olli-br.de).

<p align="center"><sub>© 2026 Oliver Braun · <a href="https://github.com/olli-br">github.com/olli-br</a> · <a href="http://olli-br.de">olli-br.de</a></sub></p>
