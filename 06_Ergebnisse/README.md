<div align="center">

# 06 · Ergebnisse

**Abgeschlossene Durchläufe aller Teilprojekte, unabhängige Auswertung und finale Abbildungen und Tabellen**

Teil der Bachelorarbeit *„Systematische Analyse der Trade-offs zwischen Eingangs- und Modellquantisierung<br>in einer CNN-basierten Embedded-Vision-Pipeline auf einem ESP32-S3-Mikrocontroller“*

[Schnellzugriff](#schnellzugriff) · [Weg der Daten](#weg-der-daten) · [Ordnerübersicht](#ordnerübersicht) · [Ordner im Detail](#ordner-im-detail) · [Ergebnisse](#ergebnisse)

</div>

---

Alle Ergebnisse der Arbeit liegen in diesem Ordner. Die Teilprojekte `02` bis `05` enthalten nur Methodik und Code. Ihre Ausgaben wurden unverändert hierher übernommen. [`05_Auswertung`](05_Auswertung/README.md) liest diese Rohergebnisse, rechnet die Kennzahlen unabhängig nach und erzeugt [`06_Finale_Ergebnisse`](06_Finale_Ergebnisse/README.md). Von dort stammen alle Abbildungen und Tabellen der Arbeit.

## Schnellzugriff

| Gesucht | Ort |
|---|---|
| Alle Abbildungen und Tabellen der Arbeit mit Nummern | [`06_Finale_Ergebnisse/README.md`](06_Finale_Ergebnisse/README.md) |
| Alle Abbildungen und Tabellen in einem PDF | [`Vorschau_Abbildungen_und_Tabellen.pdf`](06_Finale_Ergebnisse/1_LaTeX_fuer_die_Arbeit/Vorschau_Abbildungen_und_Tabellen.pdf) |
| Kennzahlen je Ziel (Z1–Z7) und Forschungsfrage | [`Kennzahlen_je_Ziel_und_Forschungsfrage.xlsx`](06_Finale_Ergebnisse/Kennzahlen_je_Ziel_und_Forschungsfrage.xlsx) bzw. [`.csv`](06_Finale_Ergebnisse/Kennzahlen_je_Ziel_und_Forschungsfrage.csv) |
| Werte hinter jeder Abbildung und Tabelle | [`2_Daten_zu_Abbildungen_und_Tabellen/`](06_Finale_Ergebnisse/2_Daten_zu_Abbildungen_und_Tabellen/), gesammelt in `Alle_Daten_Abbildungen_und_Tabellen.xlsx` |
| Vorhersagen je Bild und Seed, Einzelmessungen auf dem ESP32-S3 | [`06_Finale_Ergebnisse/5_Rohdaten/`](06_Finale_Ergebnisse/5_Rohdaten/) |
| Prüfprotokoll der Auswertung | [`06_Finale_Ergebnisse/6_Pruefprotokoll/`](06_Finale_Ergebnisse/6_Pruefprotokoll/) |
| Bilder des Datensatzes | [`01_Datensatz/`](01_Datensatz/) |

## Weg der Daten

```mermaid
flowchart TD
    D["02 · Datenerfassung"] --> R1["01_Datensatz"]
    M["03 · Modellentwicklung"] --> R2["02_Modellentwicklung"]
    I["04 · Mikrocontroller-Inferenz"] --> R3["03_Mikrocontroller_Inferenz"]
    S["05 · Stabilitätstest"] --> R4["04_Mikrocontroller_Stabilitaetstest"]
    R1 & R2 & R3 & R4 --> A["05_Auswertung<br/>Nachrechnung und Ausgabe"]
    A --> F["06_Finale_Ergebnisse<br/>Abbildungen, Tabellen, Kennzahlen"]
    F --> L["Schriftliche Arbeit"]
```

## Ordnerübersicht

| Ordner | Inhalt | Erzeugt von |
|---|---|---|
| [`01_Datensatz`](01_Datensatz/) | 2.400 Aufnahmen in allen Ableitungen, Aufnahmeplan, Metadaten, Protokoll, Kamerakonfiguration | [`02_Datenerfassung`](../02_Datenerfassung/README.md) |
| [`02_Modellentwicklung`](02_Modellentwicklung/) | je ein abgeschlossener Durchlauf der fünf Teile: Perzentiltest, Hauptvergleich, 128 × 128, Fehlerdiffusion, PTQ-Diagnose | [`03_Modellentwicklung`](../03_Modellentwicklung/README.md) |
| [`03_Mikrocontroller_Inferenz`](03_Mikrocontroller_Inferenz/) | Laufzeit- und Speichermessungen aller 42 Bedingungen, Inferenz-Dauertests | [`04_Mikrocontroller_Inferenz`](../04_Mikrocontroller_Inferenz/README.md) |
| [`04_Mikrocontroller_Stabilitaetstest`](04_Mikrocontroller_Stabilitaetstest/) | Rechenzeit der Grauwertquantisierung, Kamera-Dauertests mit Wiederholungen | [`05_Mikrocontroller_Stabilitaetstest`](../05_Mikrocontroller_Stabilitaetstest/README.md) |
| [`05_Auswertung`](05_Auswertung/README.md) | Programm der Auswertung (Python, LaTeX-Ausgabe) | – |
| [`06_Finale_Ergebnisse`](06_Finale_Ergebnisse/README.md) | Ergebnisordner der Auswertung, gegliedert wie die Arbeit | [`05_Auswertung`](05_Auswertung/README.md) |

## Ordner im Detail

<details open>
<summary><b>01_Datensatz</b> · Bilder und Aufnahmedaten</summary>

```text
01_Datensatz/
├── dataset_camera_gray/       1600 × 1200, Y-Kanal der Kamera (PNG)
├── dataset_gray_master/       1200 × 1200, mittiger Zuschnitt
├── dataset_8bit_master/       96 × 96, 8 Bit (Lanczos)
├── dataset_4bit/              96 × 96, 4 Bit durch Rundung, PNG und gepackt (packed/)
├── dataset_4bit_dithered/     96 × 96, 4 Bit mit Floyd–Steinberg-Fehlerdiffusion
│   └── je Ordner: training/ validation/ test/ verification/ rejected/
├── configuration/dataset_config.json        eingefrorene Kamerakonfiguration
├── capture_plan.csv                         Aufnahmeplan aller 2.400 Bilder
├── image_metadata.csv                       Metadaten je Bild
├── capture_log.csv                          Protokoll der Aufnahme
├── verification_24.csv                      24 Verifikationsbilder
└── Aufnahmeplan_2400_LED_explizit_Verifikation24.xlsx
```

Die Ordner `training/`, `validation/` und `test/` sind die vorläufigen Ablageordner der Datenerfassung. Die maßgebliche Aufteilung steht in [`03_Modellentwicklung/config/dataset_split.csv`](../03_Modellentwicklung/config/dataset_split.csv). Die 4-Bit-Variante durch Abschneiden wird in der Modellentwicklung aus `dataset_8bit_master` abgeleitet und im jeweiligen Durchlauf gespeichert.

</details>

<details>
<summary><b>02_Modellentwicklung</b> · Modelle, Vorhersagen und Statistik</summary>

```text
02_Modellentwicklung/
├── 01_perzentiltest/perzentiltest_<Zeit>/       Bildstatistik der Kennlinien
├── 02_hauptvergleich_96x96/durchlauf_<Zeit>/
│   ├── pilot/                                   Pilotstudie, eingefrorener Trainingsplan
│   ├── datensatz_4bit_cut/                      4-Bit-Bilder durch Abschneiden
│   └── seed_series/
│       ├── seed_20262027/ … seed_20262031/      Modelle (TFLite), Vorhersagen, Protokolle je Seed
│       └── seed_summary/                        Hauptmatrix, Kontraste, Seed-Auswahl, Referenzausgaben, MCU-Modelle
├── 03_zusatzvergleich_128x128/durchlauf_<Zeit>/
├── 04_zusatzvergleich_dithering/durchlauf_<Zeit>/
└── 05_ptq_diagnose/durchlauf_<Zeit>/
```

Der Aufbau eines Durchlaufs ist in [`03_Modellentwicklung`, Abschnitt 11](../03_Modellentwicklung/README.md#11-ausgabe-eines-durchlaufs) beschrieben.

</details>

<details>
<summary><b>03_Mikrocontroller_Inferenz</b> · Messungen auf dem ESP32-S3</summary>

```text
03_Mikrocontroller_Inferenz/
├── assets/                                      96 × 96: Modelle, Referenzausgaben, Manifest
├── results/
│   ├── benchmark_runs/BA_MCU/
│   │   ├── variants/                            Einzelmessungen (CSV) und Metadaten (JSON) je Bedingung
│   │   ├── summary.csv                          9 Hauptkonfigurationen
│   │   ├── cross_input_summary.csv              12 Kreuzbetriebsbedingungen
│   │   ├── sram_summary.csv                     6 SRAM-Bedingungen
│   │   └── combined_summary.csv                 alle 42 Bedingungen
│   └── stability_runs/BA_STABILITY/             6 Inferenz-Dauertests (QAT, Arena in PSRAM und SRAM)
├── 128x128/                                     9 Modelle bei 128 × 128, 3 Inferenz-Dauertests (QAT)
└── dithering/                                   6 Modelle mit Fehlerdiffusion
```

</details>

<details>
<summary><b>04_Mikrocontroller_Stabilitaetstest</b> · Live-Kamera und Quantisierungszeit</summary>

```text
04_Mikrocontroller_Stabilitaetstest/
├── assets/                                      übernommene Modelle und Manifest
└── results/
    ├── quant_benchmark_runs/BA_CAMERA_STABILITY/   Rechenzeit von 8 Bit, 4 Bit R und 4 Bit A
    └── camera_stability_runs/
        ├── BA_CAMERA_STABILITY/                 Hauptlauf: 9 Konfigurationen × 30 min
        ├── BA_CAMERA_CONTROL_02/                Wiederholungslauf
        └── BA_CAMERA_CONTROL_03/                Wiederholungslauf
            └── je Variante: <v>.json, <v>_cycles.csv, <v>_registers.csv, <v>_events.csv, <v>_serial.log.gz, images/
```

</details>

<details>
<summary><b>06_Finale_Ergebnisse</b> · was in die Arbeit übernommen wird</summary>

```text
06_Finale_Ergebnisse/
├── README.md                                    alle Abbildungen und Tabellen mit Nummern der Arbeit
├── Kennzahlen_je_Ziel_und_Forschungsfrage.{csv,xlsx}
├── 1_LaTeX_fuer_die_Arbeit/                     pgfplots-Abbildungen, Tabellen, Vorschau-PDF
├── 2_Daten_zu_Abbildungen_und_Tabellen/         Werte jeder Abbildung und Tabelle (CSV, Excel)
├── 3_Abbildungen_und_Tabellen_als_Bild/         jede Abbildung und Tabelle als PNG und PDF
├── 4_Weitere_Auswertungen/                      Zwischenergebnisse nach Themen
│   └── 01_Methodik_und_Versuchsplan … 07_Zusatzversuche
├── 5_Rohdaten/                                  Bildliste, Vorhersagen, Einzelaufrufe, Kamerazyklen
└── 6_Pruefprotokoll/                            Prüfungen, Bootstrap-Abgleich, Abdeckung der Ziele
```

Die README in diesem Ordner wird bei jedem Lauf der Auswertung neu erzeugt.

</details>

<sub>`host_venv/`, `build/` und `generated/` in den Ordnern `03` und `04` sind Arbeitsdateien der Messläufe und für die Auswertung nicht nötig.</sub>

## Ergebnisse

Die wichtigsten Ergebnisse der Arbeit, gegliedert nach den beiden Forschungsfragen wie im [Haupt-README](../README.md#wichtigste-erkenntnisse). Unter jedem Abschnitt lassen sich die Werte als Tabelle aufklappen. Alle Werte stammen aus [`06_Finale_Ergebnisse`](06_Finale_Ergebnisse/README.md), die Nummern der Abbildungen entsprechen der Arbeit.

> **Hinweis**  
> Dieser Abschnitt ist eine gekürzte Zusammenfassung. Herleitung, alle Einzelwerte und die Diskussion stehen in der [schriftlichen Arbeit](../01_Schriftliche_Arbeit/04_Abgabe/) in Kapitel 4 (Ergebnisse) und Kapitel 5 (Diskussion).

### FF1 · Eingangs- und Modellquantisierung

*Wie wirken sich 4-Bit-Eingang und INT8-Modell einzeln und gemeinsam auf Güte, Speicher und Laufzeit aus?*

> **Antwort**  
> Die beiden Quantisierungsebenen wirken sehr unterschiedlich. **INT8 bestimmt fast den gesamten Ressourcenbedarf**, mit QAT ohne Verlust an Güte. **Die 4-Bit-Quelle kostet bei FP32 und QAT nur etwa einen halben Prozentpunkt** und spart 4.608 Byte Bildquellpuffer. Unter QAT addieren sich beide Effekte, nur unter PTQ verstärkt das Abschneiden den Verlust.

<p align="center">
  <img src="06_Finale_Ergebnisse/3_Abbildungen_und_Tabellen_als_Bild/Abbildung_04_01_Klassifikationsguete.png" width="88%" alt="Makro-F1-Wert und Exact-Match-Rate der neun Hauptkonfigurationen">
</p>
<p align="center"><sub>Abb. 4.1 der Arbeit: Makro-F1-Wert und Exact-Match-Rate der neun Hauptkonfigurationen, Mittelwert über fünf Trainingsseeds.</sub></p>

| | Erkenntnis |
|:-:|---|
| **1** | **QAT mit 8 Bit** erreicht im Mittel 98,6 % Makro-F1 und liegt leicht über FP32 (98,0 %). PTQ verliert gegenüber FP32 2,6 Prozentpunkte bei 8 Bit und bis zu 8,1 Prozentpunkte bei 4 Bit. |
| **2** | **Die 4-Bit-Quelle allein** senkt den Makro-F1-Wert bei FP32 und QAT nur um etwa einen halben Prozentpunkt. Das ist statistisch nicht entscheidbar. Unter QAT sind Rundung und Abschneiden praktisch gleichwertig. |
| **3** | **Zusammenwirken:** Nur unter PTQ verstärken sich beide Maßnahmen. Mit Abschneiden kommen 5,4 Prozentpunkte zusätzlicher Verlust hinzu, vor allem durch falsch gemeldete Unterlegscheiben. Eine geänderte Kalibrierung behebt das nicht. Unter QAT gibt es keine Wechselwirkung. |
| **4** | **Ressourcen:** INT8 verkleinert Modelldatei und Tensor-Arena auf rund 39 % und beschleunigt die Inferenz um den Faktor 13,6 auf etwa 137 ms. Die 4-Bit-Quelle halbiert den Bildquellpuffer von 9.216 auf 4.608 Byte. Das Entpacken verlängert die Eingabebereitstellung dabei um höchstens 0,6 ms. |

<p align="center">
  <img src="06_Finale_Ergebnisse/3_Abbildungen_und_Tabellen_als_Bild/Abbildung_04_02_Quantisierungseffekte.png" width="88%" alt="Gepaarte Effekte der Eingangs- und Modellquantisierung auf den Makro-F1-Wert mit Relevanzschwelle">
</p>
<p align="center"><sub>Abb. 4.2 der Arbeit: Änderung des Makro-F1-Werts durch die Bildquelle (Z2), durch INT8 (Z3) und ihre Wechselwirkung (Z4), mit 95-%-Intervallen und Relevanzschwelle ±1 Prozentpunkt.</sub></p>

<table>
<tr>
<td width="50%" valign="top">

<img src="06_Finale_Ergebnisse/3_Abbildungen_und_Tabellen_als_Bild/Abbildung_04_04_Laufzeit.png" width="100%" alt="Eingabebereitstellung und Gesamtverarbeitungszeit der neun Hauptkonfigurationen auf dem ESP32-S3">

<sub>Abb. 4.4 der Arbeit: Eingabebereitstellung und Gesamtzeit je Aufruf, Median aus 1.200 Aufrufen.</sub>

</td>
<td width="50%" valign="top">

<img src="06_Finale_Ergebnisse/3_Abbildungen_und_Tabellen_als_Bild/Abbildung_04_05_Speicherbedarf.png" width="100%" alt="Modelldatei, Tensor-Arena und Bildquellpuffer der neun Hauptkonfigurationen">

<sub>Abb. C.1 der Arbeit: Modelldatei, Tensor-Arena und Bildquellpuffer.</sub>

</td>
</tr>
</table>

<details>
<summary><b>Werte: Klassifikationsgüte der neun Konfigurationen</b></summary>
<br>

| Modell | Bildquelle | Makro-F1 (Mittel ± SD über Seeds) | Exact Match | F1 Schraube | F1 Mutter | F1 Scheibe |
|---|---|:-:|:-:|:-:|:-:|:-:|
| FP32 | 8 Bit | 98,0 % ± 0,03 pp | 95,0 % | 100,0 % | 96,9 % | 97,2 % |
| FP32 | 4 Bit R | 97,4 % ± 0,33 pp | 93,4 % | 100,0 % | 96,7 % | 95,5 % |
| FP32 | 4 Bit A | 97,5 % ± 0,37 pp | 93,5 % | 100,0 % | 96,3 % | 96,3 % |
| PTQ | 8 Bit | 95,4 % ± 0,75 pp | 89,4 % | 99,0 % | 95,2 % | 92,1 % |
| PTQ | 4 Bit R | 93,2 % ± 0,79 pp | 82,3 % | 96,0 % | 92,5 % | 91,1 % |
| PTQ | 4 Bit A | 89,5 % ± 0,49 pp | 66,0 % | 95,2 % | 89,9 % | 83,3 % |
| QAT | 8 Bit | **98,6 % ± 0,13 pp** | 96,5 % | 100,0 % | 97,9 % | 98,1 % |
| QAT | 4 Bit R | 98,1 % ± 0,23 pp | 95,0 % | 100,0 % | 97,2 % | 97,0 % |
| QAT | 4 Bit A | 98,3 % ± 0,34 pp | 95,4 % | 99,9 % | 97,6 % | 97,3 % |

</details>

<details>
<summary><b>Werte: gepaarte Effekte (Z2 bis Z4)</b></summary>
<br>

| Ziel | Kontrast | Änderung | Einordnung |
|---|---|:-:|---|
| Z2 | FP32: 4 Bit R − 8 Bit | −0,63 pp | nicht entscheidbar |
| Z2 | FP32: 4 Bit A − 8 Bit | −0,50 pp | nicht entscheidbar |
| Z2 | FP32: 4 Bit A − 4 Bit R | +0,13 pp | nicht entscheidbar |
| Z2 | PTQ: 4 Bit R − 8 Bit | −2,22 pp | nachweisbar, Relevanz offen |
| Z2 | PTQ: 4 Bit A − 8 Bit | −5,94 pp | relevanter Unterschied |
| Z2 | PTQ: 4 Bit A − 4 Bit R | −3,72 pp | relevanter Unterschied |
| Z2 | QAT: 4 Bit R − 8 Bit | −0,55 pp | nicht entscheidbar |
| Z2 | QAT: 4 Bit A − 8 Bit | −0,36 pp | nicht entscheidbar |
| Z2 | QAT: 4 Bit A − 4 Bit R | +0,19 pp | praktisch äquivalent |
| Z3 | 8 Bit: PTQ − FP32 | −2,60 pp | nachweisbar, Relevanz offen |
| Z3 | 4 Bit R: PTQ − FP32 | −4,19 pp | relevanter Unterschied |
| Z3 | 4 Bit A: PTQ − FP32 | −8,05 pp | relevanter Unterschied |
| Z3 | 8 Bit: QAT − FP32 | +0,62 pp | nachweisbar, Relevanz offen |
| Z3 | 4 Bit R: QAT − FP32 | +0,70 pp | nachweisbar, Relevanz offen |
| Z3 | 4 Bit A: QAT − FP32 | +0,76 pp | nachweisbar, Relevanz offen |
| Z4 | PTQ − FP32, 4 Bit R | −1,59 pp | nicht entscheidbar |
| Z4 | PTQ − FP32, 4 Bit A | −5,44 pp | relevanter Unterschied |
| Z4 | PTQ − FP32, A − R | −3,86 pp | relevanter Unterschied |
| Z4 | QAT − FP32, 4 Bit R | +0,08 pp | praktisch äquivalent |
| Z4 | QAT − FP32, 4 Bit A | +0,14 pp | praktisch äquivalent |
| Z4 | QAT − FP32, A − R | +0,06 pp | praktisch äquivalent |
| QAT/PTQ | 8 Bit: QAT − PTQ | +3,23 pp | nachweisbar, Relevanz offen |
| QAT/PTQ | 4 Bit R: QAT − PTQ | +4,89 pp | relevanter Unterschied |
| QAT/PTQ | 4 Bit A: QAT − PTQ | +8,81 pp | relevanter Unterschied |

<sub>Einordnung nach dem gekreuzten Bootstrap mit vorab festgelegter Relevanzschwelle von 1 Prozentpunkt.</sub>

</details>

<details>
<summary><b>Werte: Laufzeit und Speicher</b></summary>
<br>

| Modell | Bildquelle | Eingabe | Gesamtzeit | Modelldatei | Tensor-Arena | Bildquellpuffer |
|---|---|:-:|:-:|:-:|:-:|:-:|
| FP32 | 8 Bit | 0,648 ms | 1854,1 ms | 1.602.120 B | 619.304 B | 9.216 B |
| FP32 | 4 Bit R | 0,973 ms | 1854,4 ms | 1.602.120 B | 619.304 B | 4.608 B |
| FP32 | 4 Bit A | 0,936 ms | 1854,4 ms | 1.602.120 B | 619.304 B | 4.608 B |
| PTQ | 8 Bit | 0,114 ms | 136,7 ms | 618.984 B | 245.308 B | 9.216 B |
| PTQ | 4 Bit R | 0,689 ms | 137,0 ms | 618.984 B | 245.308 B | 4.608 B |
| PTQ | 4 Bit A | 0,578 ms | 136,9 ms | 618.984 B | 245.308 B | 4.608 B |
| QAT | 8 Bit | 0,114 ms | 136,6 ms | 628.848 B | 245.276 B | 9.216 B |
| QAT | 4 Bit R | 0,689 ms | 136,9 ms | 628.848 B | 245.276 B | 4.608 B |
| QAT | 4 Bit A | 0,577 ms | 136,8 ms | 628.848 B | 245.276 B | 4.608 B |

<sub>Zeiten als Median aus 1.200 Aufrufen. Tensor-Arena als von TFLM genutzter Bereich.</sub>

</details>

### FF2 · Betrieb mit geänderter Bildquelle

*Was passiert, wenn ein fertig trainiertes Modell ohne erneutes Training oder neue Kalibrierung Bilder einer anderen Bildquelle erhält?*

> **Antwort**  
> Unter FP32 und QAT reagieren die Modelle **deutlich empfindlicher auf den Wechsel der Bildquelle als auf die Bittiefe selbst**. Ein eigenes Training auf der 4-Bit-Quelle holt den Verlust fast vollständig zurück. **Unter PTQ kehrt sich das um:** Dort ist es besser, das 8-Bit-Modell unverändert weiterzuverwenden.

<p align="center">
  <img src="06_Finale_Ergebnisse/3_Abbildungen_und_Tabellen_als_Bild/Abbildung_04_03_Kreuzbetrieb.png" width="88%" alt="Makro-F1-Wert der Modelle mit eigener und fremder Bildquelle">
</p>
<p align="center"><sub>Abb. 4.3 der Arbeit: Makro-F1 im regulären Betrieb (gefüllt) und beim Wechsel der Bildquelle ohne Modellanpassung (offen). Die Form kennzeichnet die Trainingsquelle, die Farbe die Betriebsquelle. Mittelwert mit Minimum und Maximum über fünf Seeds.</sub></p>

<table>
<tr>
<td width="33%" valign="top">

**Wechsel kostet Güte**

Erhalten die unveränderten 8-Bit-Modelle 4-Bit-Bilder, verlieren FP32 und QAT relevant **4,2 bis 5,2 Prozentpunkte**, egal ob gerundet oder abgeschnitten. Unter PTQ sind es 1,6 bis 1,8. Technisch läuft der Wechsel auf dem ESP32-S3 fehlerfrei.

</td>
<td width="33%" valign="top">

**FP32 und QAT: neu trainieren**

Ein eigens auf der 4-Bit-Quelle trainiertes Modell holt **3,6 bis 4,7 Prozentpunkte** zurück und liegt danach nur noch etwa einen halben Prozentpunkt unter 8 Bit.

</td>
<td width="33%" valign="top">

**PTQ: weiterverwenden**

Das eigene 4-Bit-Modell ist nicht besser als das weiterverwendete 8-Bit-Modell, bei 4 Bit A sogar **relevant um 4,2 Prozentpunkte schlechter**.

</td>
</tr>
</table>

Ergänzend verlieren auch 4-Bit-Modelle mit 8-Bit-Bildern 2,4 bis 7,9 Prozentpunkte, obwohl diese mehr Information enthalten. Die Bildquelle im Betrieb muss also zu der im Training passen.

<details>
<summary><b>Werte: Kreuzbetrieb</b></summary>
<br>

| Wechsel | Modell | Änderung | Einordnung | Eigenes Training gegenüber Wechsel |
|---|---|:-:|---|:-:|
| 8-Bit-Modelle, 4 Bit R-Bilder | FP32 | −5,08 pp | relevanter Unterschied | +4,45 pp (relevanter Unterschied) |
| 8-Bit-Modelle, 4 Bit R-Bilder | PTQ | −1,57 pp | nachweisbar, Relevanz offen | −0,65 pp (nicht entscheidbar) |
| 8-Bit-Modelle, 4 Bit R-Bilder | QAT | −4,18 pp | relevanter Unterschied | +3,63 pp (relevanter Unterschied) |
| 8-Bit-Modelle, 4 Bit A-Bilder | FP32 | −5,24 pp | relevanter Unterschied | +4,74 pp (relevanter Unterschied) |
| 8-Bit-Modelle, 4 Bit A-Bilder | PTQ | −1,77 pp | nachweisbar, Relevanz offen | −4,18 pp (relevanter Unterschied) |
| 8-Bit-Modelle, 4 Bit A-Bilder | QAT | −4,86 pp | relevanter Unterschied | +4,50 pp (relevanter Unterschied) |
| 4 Bit R-Modelle, 8-Bit-Bilder | FP32 | −3,31 pp | relevanter Unterschied | +3,94 pp (relevanter Unterschied) |
| 4 Bit R-Modelle, 8-Bit-Bilder | PTQ | −7,94 pp | relevanter Unterschied | +10,16 pp (relevanter Unterschied) |
| 4 Bit R-Modelle, 8-Bit-Bilder | QAT | −2,35 pp | nachweisbar, Relevanz offen | +2,91 pp (relevanter Unterschied) |
| 4 Bit A-Modelle, 8-Bit-Bilder | FP32 | −5,52 pp | relevanter Unterschied | +6,02 pp (relevanter Unterschied) |
| 4 Bit A-Modelle, 8-Bit-Bilder | PTQ | −7,37 pp | relevanter Unterschied | +13,31 pp (relevanter Unterschied) |
| 4 Bit A-Modelle, 8-Bit-Bilder | QAT | −4,45 pp | relevanter Unterschied | +4,81 pp (relevanter Unterschied) |

<sub>FF2 betrifft die 8-Bit-Modelle mit 4-Bit-Bildern (obere sechs Zeilen). Die umgekehrte Richtung ist ergänzend angegeben.</sub>

</details>

### Betrieb auf dem Zielsystem

<p align="center">
  <img src="06_Finale_Ergebnisse/3_Abbildungen_und_Tabellen_als_Bild/Abbildung_04_06_Kamera_Zeitanteile.png" width="88%" alt="Zeitanteile eines Zyklus im Kamera-Dauertest">
</p>
<p align="center"><sub>Abb. 4.5 der Arbeit: Zeitanteile eines Zyklus im Kamera-Dauertest.</sub></p>

| | Erkenntnis |
|:-:|---|
| **5** | **Dauertests:** Alle QAT-Konfigurationen liefen je 30 Minuten mit gespeicherten Bildern und mit laufender Kamera ohne technischen Fehler oder Neustart. In allen 42 Messbedingungen stimmen die Entscheidungen des ESP32-S3 mit der PC-Referenz überein. |
| **6** | **Takt der Kamera-Kette:** Ein Zyklus dauert rund 800 ms. Bei 96 × 96 entfallen davon rund **380 ms auf das Warten auf das nächste Kamerabild**, 281 ms auf Zuschnitt und Lanczos-Verkleinerung und 137 ms auf Eingabe, Inferenz und Entscheidung. Den Takt bestimmt also die Bildaufnahme mit nur einem Kamerapuffer, nicht das Netz. Eine schnellere Inferenz, etwa mit der Tensor-Arena im SRAM (−12 ms), verlängert nur die Wartezeit. |
| **7** | **Live-Ergebnis:** Die Grauwertquantisierung selbst dauert bei 96 × 96 höchstens 0,5 ms (Rundung), Abschneiden nur 0,1 ms. Mit 4 Bit A meldet das Modell die Unterlegscheibe im Hauptlauf in 94 bis 96 % der Zyklen, mit 8 Bit und 4 Bit R in nahezu allen (Abb. 4.7 der Arbeit). |

<p align="center">
  <img src="06_Finale_Ergebnisse/3_Abbildungen_und_Tabellen_als_Bild/Abbildung_04_07_Kamera_Bildkette.png" width="88%" alt="Bildkette im Kamera-Dauertest">
</p>
<p align="center"><sub>Abb. 4.6 der Arbeit: Bildkette im Kamera-Dauertest.</sub></p>

<p align="center">
  <img src="06_Finale_Ergebnisse/3_Abbildungen_und_Tabellen_als_Bild/Abbildung_04_08_Kamera_Ausgabe_Unterlegscheibe.png" width="88%" alt="Kleinste Ausgabe für die Unterlegscheibe je zehn Zyklen im Kamera-Dauertest mit 4 Bit A">
</p>
<p align="center"><sub>Abb. 4.7 der Arbeit: Ausgabe für die Unterlegscheibe im Kamera-Dauertest mit 4 Bit A.</sub></p>

<details>
<summary><b>Werte: Dauertests</b></summary>
<br>

| Test | Auflösung | Arena | Konfiguration | Zyklen | Fehler | Neustarts | Zyklusdauer | Entscheidungen wie Szene |
|---|:-:|:-:|---|:-:|:-:|:-:|:-:|:-:|
| Inferenz | 96 | PSRAM | 8 Bit · QAT | 13.139 | 0 | 0 | 137,0 ms | – |
| Inferenz | 96 | PSRAM | 4 Bit R · QAT | 13.136 | 0 | 0 | 137,0 ms | – |
| Inferenz | 96 | PSRAM | 4 Bit A · QAT | 13.139 | 0 | 0 | 137,0 ms | – |
| Inferenz | 96 | SRAM | 8 Bit · QAT | 14.396 | 0 | 0 | 125,0 ms | – |
| Inferenz | 96 | SRAM | 4 Bit R · QAT | 14.286 | 0 | 0 | 126,0 ms | – |
| Inferenz | 96 | SRAM | 4 Bit A · QAT | 14.286 | 0 | 0 | 126,0 ms | – |
| Inferenz | 128 | PSRAM | 8 Bit · QAT | 7.723 | 0 | 0 | 233,1 ms | – |
| Inferenz | 128 | PSRAM | 4 Bit R · QAT | 7.693 | 0 | 0 | 234,0 ms | – |
| Inferenz | 128 | PSRAM | 4 Bit A · QAT | 7.693 | 0 | 0 | 234,0 ms | – |
| Kamera | 96 | PSRAM | 8 Bit · QAT | 2.234 | 0 | 0 | 805,9 ms | 100,0 % |
| Kamera | 96 | PSRAM | 4 Bit R · QAT | 2.234 | 0 | 0 | 805,9 ms | 100,0 % |
| Kamera | 96 | PSRAM | 4 Bit A · QAT | 2.234 | 0 | 0 | 805,9 ms | 95,9 % |
| Kamera | 96 | SRAM | 8 Bit · QAT | 2.234 | 0 | 0 | 805,9 ms | 100,0 % |
| Kamera | 96 | SRAM | 4 Bit R · QAT | 2.234 | 0 | 0 | 805,9 ms | 99,4 % |
| Kamera | 96 | SRAM | 4 Bit A · QAT | 2.216 | 0 | 0 | 812,5 ms | 94,2 % |
| Kamera | 128 | PSRAM | 8 Bit · QAT | 2.234 | 0 | 0 | 805,9 ms | 100,0 % |
| Kamera | 128 | PSRAM | 4 Bit R · QAT | 2.216 | 0 | 0 | 812,4 ms | 100,0 % |
| Kamera | 128 | PSRAM | 4 Bit A · QAT | 2.216 | 0 | 0 | 812,4 ms | 100,0 % |

<sub>Hauptläufe, je 30 Minuten. Wiederholungsläufe und Prüfungen in <a href="06_Finale_Ergebnisse/README.md"><code>06_Finale_Ergebnisse</code></a>.</sub>

</details>

### Zusatzversuche

> **Ergänzend**  
> Diese Versuche gehören nicht zu den neun Hauptkonfigurationen. Sie prüfen, ob eine höhere Auflösung, Fehlerdiffusion oder die Tensor-Arena im internen SRAM die Ergebnisse ändern. Änderungen in Prozentpunkten (pp), Mittel über fünf Seeds.

| Zusatzversuch | Ergebnis |
|---|---|
| **128 × 128** | Unter PTQ steigt der Makro-F1-Wert mit 4 Bit relevant (R +3,3 pp, A +5,7 pp). Bei FP32 und QAT ist kein Unterschied entscheidbar. Dafür dauert ein Aufruf etwa 1,7-mal so lange (INT8 rund 233 ms), die Tensor-Arena wächst bei INT8 um den Faktor 1,4. |
| **Fehlerdiffusion** | Unter PTQ deutlich besser (R +3,0 pp, A +5,6 pp, beide relevant). Bei FP32 und QAT kein relevanter Unterschied. |
| **Tensor-Arena im SRAM** | Alle sechs INT8-Konfigurationen passen in das interne SRAM. Die Gesamtzeit sinkt um rund 12 ms (etwa 9 %), alle Entscheidungen bleiben gleich. In der Kamera-Kette verlängert sich dadurch nur die Wartezeit. |

<details>
<summary><b>Werte: Zusatzversuche</b></summary>
<br>

**Auflösung 128 × 128 gegenüber 96 × 96**

| Bildquelle | Modell | Änderung | Einordnung |
|---|---|:-:|---|
| 8 Bit | FP32 | +0,64 pp | nicht entscheidbar |
| 4 Bit R | FP32 | +0,76 pp | nicht entscheidbar |
| 4 Bit A | FP32 | +0,45 pp | nicht entscheidbar |
| 8 Bit | PTQ | +0,76 pp | nicht entscheidbar |
| 4 Bit R | PTQ | +3,27 pp | relevanter Unterschied |
| 4 Bit A | PTQ | +5,69 pp | relevanter Unterschied |
| 8 Bit | QAT | +0,35 pp | nicht entscheidbar |
| 4 Bit R | QAT | +0,71 pp | nicht entscheidbar |
| 4 Bit A | QAT | +0,31 pp | nicht entscheidbar |

**Fehlerdiffusion**

| Vergleich | Modell | Änderung | Einordnung |
|---|---|:-:|---|
| 4 Bit R: mit − ohne Fehlerdiffusion | FP32 | +0,25 pp | nicht entscheidbar |
| 4 Bit R: mit − ohne Fehlerdiffusion | PTQ | +3,04 pp | relevanter Unterschied |
| 4 Bit R: mit − ohne Fehlerdiffusion | QAT | −0,08 pp | praktisch äquivalent |
| 4 Bit A: mit − ohne Fehlerdiffusion | FP32 | −0,12 pp | praktisch äquivalent |
| 4 Bit A: mit − ohne Fehlerdiffusion | PTQ | +5,62 pp | relevanter Unterschied |
| 4 Bit A: mit − ohne Fehlerdiffusion | QAT | −0,15 pp | praktisch äquivalent |
| mit Fehlerdiffusion: A − R | FP32 | −0,24 pp | nicht entscheidbar |
| mit Fehlerdiffusion: A − R | PTQ | −1,15 pp | nicht entscheidbar |
| mit Fehlerdiffusion: A − R | QAT | +0,13 pp | praktisch äquivalent |

**Tensor-Arena im SRAM statt PSRAM**

| Konfiguration | Gesamtzeit PSRAM | Gesamtzeit SRAM | Verkürzung | abweichende Entscheidungen |
|---|:-:|:-:|:-:|:-:|
| 8 Bit · PTQ | 136,7 ms | 124,5 ms | 8,9 % | 0 |
| 4 Bit R · PTQ | 137,0 ms | 124,9 ms | 8,8 % | 0 |
| 4 Bit A · PTQ | 136,9 ms | 124,8 ms | 8,9 % | 0 |
| 8 Bit · QAT | 136,6 ms | 124,6 ms | 8,8 % | 0 |
| 4 Bit R · QAT | 136,9 ms | 125,0 ms | 8,7 % | 0 |
| 4 Bit A · QAT | 136,8 ms | 124,8 ms | 8,7 % | 0 |

</details>

> **Fazit**  
> Für das untersuchte System ist **8 Bit mit QAT** die günstigste Konfiguration. Eine 4-Bit-Quelle lohnt sich vor allem dann, wenn der Bildspeicher ein relevanter Engpass ist, und nur mit einem Modell, das auf genau dieser Quelle trainiert wurde.

Alle weiteren Abbildungen und Tabellen, auch die des Anhangs, stehen in [`06_Finale_Ergebnisse`](06_Finale_Ergebnisse/README.md).

---

## Mehr zum Projekt

Einen Überblick über die gesamte Arbeit gibt das [Haupt-README](../README.md). Eine grafisch aufbereitete Fassung und weitere Projekte gibt es auf [**olli-br.de**](http://olli-br.de).

<p align="center"><sub>© 2026 Oliver Braun · <a href="https://github.com/olli-br">github.com/olli-br</a> · <a href="http://olli-br.de">olli-br.de</a></sub></p>
