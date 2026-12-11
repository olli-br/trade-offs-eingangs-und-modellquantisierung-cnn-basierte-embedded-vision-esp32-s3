<div align="center">

# Trade-offs zwischen Eingangs- und Modellquantisierung in CNN-basierter Embedded Vision auf dem ESP32-S3

**Bachelorarbeit:** *„Systematische Analyse der Trade-offs zwischen Eingangs- und Modellquantisierung<br>in einer CNN-basierten Embedded-Vision-Pipeline auf einem ESP32-S3-Mikrocontroller“*

Dieses Repository ist der praktische Teil meiner Bachelorarbeit im Studiengang Elektro- und Informationstechnik (B. Eng.) an der Technischen Hochschule Würzburg-Schweinfurt. Es enthält alles, was für die Arbeit gebaut, programmiert und gemessen wurde: Aufnahmeapparatur, Datensatz, Training, Firmware für den ESP32-S3 und Auswertung.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="02_Datenerfassung/docs/images/readme/hero_dark.gif">
  <source media="(prefers-color-scheme: light)" srcset="02_Datenerfassung/docs/images/readme/hero_light.gif">
  <img src="02_Datenerfassung/docs/images/readme/hero_light.gif" width="62%" alt="CAD-Modell der Aufnahmeapparatur mit drehendem Drehteller">
</picture>

![ESP32-S3](https://img.shields.io/badge/Zielsystem-ESP32--S3-E7352C?logo=espressif&logoColor=white)
![Modell](https://img.shields.io/badge/Modell-MobileNetV2_α%3D0.35-555)
![Eingang](https://img.shields.io/badge/Eingang-8_Bit_·_4_Bit_R_·_4_Bit_A-555)
![Modellquantisierung](https://img.shields.io/badge/Modell-FP32_·_PTQ_·_QAT-555)
![Datensatz](https://img.shields.io/badge/Datensatz-2.400_Bilder-555)
![Seeds](https://img.shields.io/badge/Trainingsseeds-5-555)
![Lizenz](https://img.shields.io/badge/Lizenz-MIT_·_CC_BY_4.0-555)

[Worum es geht](#worum-es-geht) · [Methodik](#methodik) · [Teilprojekte](#teilprojekte) · [Erkenntnisse](#wichtigste-erkenntnisse) · [Abgrenzung](#abgrenzung-und-grenzen) · [Ausblick](#ausblick) · [Reproduzieren](#reproduzieren) · [Schriftliche Arbeit](#schriftliche-arbeit) · [Lizenz](#lizenz) · [Mehr zum Projekt](#mehr-zum-projekt)

</div>

---

## Worum es geht

Faltende neuronale Netze auf Mikrocontrollern müssen mit sehr wenig Speicher und Rechenleistung auskommen. Am Beispiel einer kamerabasierten Erkennung von **Schrauben, Muttern und Unterlegscheiben** untersucht diese Arbeit, wie sich zwei Maßnahmen zur Verringerung der numerischen Genauigkeit einzeln und gemeinsam auswirken:

<table>
<tr>
<td width="50%" valign="top">

**Eingangsquantisierung**

Einkanalige Graubilder werden von 8 auf 4 Bit reduziert und zu zwei Bildpunkten je Byte gepackt.

- **4 Bit R** (Rundung): `q = (15x + 127) // 255`, Rückabbildung `17q`
- **4 Bit A** (Abschneiden): `q = x >> 4`, Rückabbildung `16q + 8`

</td>
<td width="50%" valign="top">

**Modellquantisierung**

Ein MobileNetV2 wird in voller Genauigkeit und in INT8 betrieben.

- **FP32:** Gleitkomma-Referenz
- **PTQ:** INT8 nach dem Training mit Kalibrierung
- **QAT:** INT8 mit quantisierungsbewusstem Training

</td>
</tr>
</table>

Aus 3 Bildquellen × 3 Modellvarianten entstehen **neun Hauptkonfigurationen**. Jede wird auf dem PC über fünf Trainingsseeds bewertet und auf dem ESP32-S3 vermessen. Als **Zusatzversuche** werden außerdem eine höhere Auflösung (128 × 128) und 4-Bit-Bilder mit Fehlerdiffusion (Floyd–Steinberg) untersucht.

### Forschungsfragen

> **FF1:** Wie beeinflussen die Reduktion der Grauwertauflösung einkanaliger Eingangsbilder von 8 auf 4 Bit durch Rundung oder durch Abschneiden der unteren vier Bit einschließlich bitgepackter Speicherung sowie die Modellquantisierung von FP32 auf INT8 mittels PTQ oder QAT einzeln und in ihrem Zusammenwirken die Klassifikationsgüte, den Speicherbedarf und das Laufzeitverhalten einer CNN-basierten Embedded-Vision-Pipeline auf einem ESP32-S3-Mikrocontroller?

> **FF2:** Wie stark verändert sich die Klassifikationsgüte der aus dem 8-Bit-Fine-Tuning hervorgegangenen FP32- und INT8-Konfigurationen, wenn ihre unveränderten Modellartefakte ohne erneutes Fine-Tuning oder Schwellenwertanpassung mit 4-Bit-Eingaben aus Rundung oder Abschneiden betrieben werden und für die INT8-Modelle keine erneute Kalibrierung erfolgt?

Die Antworten stehen unter [Wichtigste Erkenntnisse](#wichtigste-erkenntnisse), getrennt nach [FF1](#ff1--eingangs--und-modellquantisierung) und [FF2](#ff2--betrieb-mit-geänderter-bildquelle).

---

## Methodik

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="02_Datenerfassung/docs/images/readme/pipeline_dark.png">
  <source media="(prefers-color-scheme: light)" srcset="02_Datenerfassung/docs/images/readme/pipeline_light.png">
  <img src="02_Datenerfassung/docs/images/readme/pipeline_light.png" width="100%" alt="Pipeline der Arbeit: Datenerfassung, Eingangsquantisierung, Modellentwicklung, Mikrocontroller-Inferenz, Stabilitätstest, Ergebnisse">
</picture>

### 1 · Datensatz und Bildquellen

Eine eigens gebaute Apparatur mit Drehteller, Servo, vier LEDs und ESP32-S3-EYE (Bildsensor OV2640) nimmt nach einem festen Plan **2.400 Graubilder** auf. Acht Zustände (leer, jedes Bauteil einzeln, alle Paare, alle drei) kombiniert mit den Größen M2 bis M5 bilden eine **Multi-Label-Aufgabe** mit drei Ausgängen.

Jedes Bild durchläuft dieselbe Kette: Der Y-Kanal des Sensors (1600 × 1200) wird mittig auf 1200 × 1200 zugeschnitten, mit Lanczos auf 96 × 96 verkleinert und daraus die drei Bildquellen der Hauptuntersuchung gebildet. Die Zusatzversuche verwenden dieselben Aufnahmen.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="03_Modellentwicklung/docs/images/readme/bildquellen_dark.png">
  <source media="(prefers-color-scheme: light)" srcset="03_Modellentwicklung/docs/images/readme/bildquellen_light.png">
  <img src="03_Modellentwicklung/docs/images/readme/bildquellen_light.png" width="100%" alt="Vom Y-Kanal des OV2640 über Zuschnitt und Lanczos-Verkleinerung zu den Bildquellen 8 Bit, 4 Bit R und 4 Bit A sowie den Zusatzversuchen mit Fehlerdiffusion und 128 × 128">
</picture>

| | Bildquelle | Auflösung | Grauwerte | Zweck |
|---|---|:-:|---|---|
| **Hauptuntersuchung** | 8 Bit | 96 × 96 | 256 Stufen | Referenz |
| | 4 Bit R | 96 × 96 | 16 Stufen, Rundung | Eingangsquantisierung |
| | 4 Bit A | 96 × 96 | 16 Stufen, Abschneiden der unteren vier Bit | Eingangsquantisierung |
| ***Zusatzversuche*** | 4 Bit R und A mit Fehlerdiffusion | 96 × 96 | 16 Stufen, Floyd–Steinberg | Kann Fehlerdiffusion den Verlust durch 4 Bit verringern? |
| | 8 Bit, 4 Bit R, 4 Bit A | 128 × 128 | wie oben | Ändert eine höhere Auflösung die Ergebnisse? |

Die Zusatzversuche ergänzen die Hauptuntersuchung und gehen nicht in die neun Hauptkonfigurationen ein. Die folgende Übersicht zeigt alle untersuchten Bildquellen für je ein Bild jedes Zustands (vergrößert, ohne Glättung):

<details open>
<summary><b>Alle Bildquellen für die acht Zustände</b></summary>
<br>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="03_Modellentwicklung/docs/images/readme/bildvarianten_dark.png">
  <source media="(prefers-color-scheme: light)" srcset="03_Modellentwicklung/docs/images/readme/bildvarianten_light.png">
  <img src="03_Modellentwicklung/docs/images/readme/bildvarianten_light.png" width="100%" alt="Raster aller Bildquellen: Zeilen 8 Bit, 4 Bit R und 4 Bit A der Hauptuntersuchung sowie als Zusatzversuche 4 Bit R und A mit Fehlerdiffusion und 8 Bit, 4 Bit R, 4 Bit A bei 128 × 128, in den Spalten die acht Belegungszustände">
</picture>

</details>

Aufbau der Apparatur und Aufnahme: [`02_Datenerfassung`](02_Datenerfassung/README.md). Bildung der 4-Bit-Quellen und der Zusatzversuche: [`03_Modellentwicklung`](03_Modellentwicklung/README.md#2-eingangsquantisierung).

### 2 · Eingangsquantisierung

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="03_Modellentwicklung/docs/images/readme/eingangsquantisierung_dark.png">
  <source media="(prefers-color-scheme: light)" srcset="03_Modellentwicklung/docs/images/readme/eingangsquantisierung_light.png">
  <img src="03_Modellentwicklung/docs/images/readme/eingangsquantisierung_light.png" width="100%" alt="Kennlinien der Eingangsquantisierung durch Rundung und Abschneiden">
</picture>

Beide 4-Bit-Verfahren bilden 256 Grauwerte auf 16 Stufen ab. Der größte Rundungsfehler beträgt bei beiden 8 Grauwerte. Sie unterscheiden sich in der Lage der Stufen. Durch das Packen von zwei Codes je Byte schrumpft ein 96 × 96-Bild von **9.216 auf 4.608 Byte**. Details: [`03_Modellentwicklung`, Abschnitt 2](03_Modellentwicklung/README.md#2-eingangsquantisierung).

### 3 · Modell und Training

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="03_Modellentwicklung/docs/images/readme/mobilenetv2_dark.png">
  <source media="(prefers-color-scheme: light)" srcset="03_Modellentwicklung/docs/images/readme/mobilenetv2_light.png">
  <img src="03_Modellentwicklung/docs/images/readme/mobilenetv2_light.png" width="100%" alt="Aufbau des MobileNetV2 mit Graustufen-Eingang">
</picture>

- **Modell:** MobileNetV2 (α = 0,35) mit einkanaligem 96 × 96-Eingang, vortrainiert auf ImageNet. Der Kopf besteht aus Global Average Pooling, Dropout und drei Sigmoid-Ausgängen (413.763 Parameter).
- **Datenaufteilung:** szenengetrennt und geschichtet im Verhältnis 60/20/20, damit kein Objektarrangement in Training und Test zugleich vorkommt.
- **Training:** eingefrorener Trainingsplan aus einer Pilotstudie, je Bildquelle ein eigenes Fine-Tuning. Daraus entstehen FP32, PTQ (Kalibrierung mit 320 Bildern) und QAT.
- **Statistik:** fünf Trainingsseeds, gepaarte Kontraste und ein gekreuzter Bootstrap über Szenen und Seeds mit einer vorab festgelegten Relevanzschwelle.

Details: [`03_Modellentwicklung`](03_Modellentwicklung/README.md#3-modell-mobilenetv2-mit-graustufen-eingang).

### 4 · Messung auf dem Mikrocontroller

Auf dem ESP32-S3 wird in zwei getrennten Schritten gemessen: zuerst Laufzeit und Speicher mit gespeicherten Bildern, danach die vollständige Kette mit laufender Kamera. Alle Modelle stammen unverändert aus der Modellentwicklung (Messseed `20262029`) und laufen mit TensorFlow Lite Micro und ESP-NN.

#### 4.1 · Laufzeit und Speicher mit gespeicherten Bildern ([`04_Mikrocontroller_Inferenz`](04_Mikrocontroller_Inferenz/README.md))

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="04_Mikrocontroller_Inferenz/docs/images/readme/messablauf_dark.png">
  <source media="(prefers-color-scheme: light)" srcset="04_Mikrocontroller_Inferenz/docs/images/readme/messablauf_light.png">
  <img src="04_Mikrocontroller_Inferenz/docs/images/readme/messablauf_light.png" width="100%" alt="Ein gemessener Aufruf auf dem ESP32-S3: Bild bereitstellen, Eingang füllen (input_us), Invoke (invoke_us), Ausgabe und PC-Abgleich. Messschema mit 5 Aufwärm- und 50 Messrunden. Aufteilung von Modell, Bildern und Tensor-Arena auf Flash, PSRAM und SRAM">
</picture>

Jede Bedingung erhält eine eigene Firmware mit einem TFLite-Modell und 24 Verifikationsbildern im Flash. Nach 5 Aufwärmrunden folgen 50 Messrunden, also **1.200 Aufrufe je Bedingung**. Gemessen werden Eingabebereitstellung (`input_us`, bei 4 Bit mit Entpacken), Inferenz (`invoke_us`) und Gesamtzeit (`total_us`), dazu Modellgröße, Bildquellpuffer und der Bedarf der Tensor-Arena. Jede Ausgabe wird gegen die PC-Referenz geprüft.

| Gruppe | Bedingungen | Was sich ändert |
|---|:-:|---|
| **Hauptmessung** 96 × 96 | 9 | 3 Bildquellen × FP32, PTQ, QAT, Arena im PSRAM |
| **Kreuzbetrieb** 96 × 96 (FF2) | 12 | unveränderte Modelle mit Bildern einer anderen Bildquelle |
| *Zusatz:* SRAM 96 × 96 | 6 | INT8-Modelle mit Arena im internen SRAM |
| *Zusatz:* 128 × 128 | 9 | eigene Modelle für die höhere Auflösung |
| *Zusatz:* Fehlerdiffusion 96 × 96 | 6 | eigene Modelle für R und A mit Floyd–Steinberg |
| **Summe** | **42** | 24 Modelldateien |

Ergänzend laufen die QAT-Konfigurationen aller drei Bildquellen je **30 Minuten** als Inferenz-Dauertest mit gespeicherten Bildern (96 × 96 mit Arena im PSRAM und im SRAM, 128 × 128). Details: [`04`, Abschnitt 4](04_Mikrocontroller_Inferenz/README.md#4-inferenz-dauertests).

#### 4.2 · Vollständige Kette mit laufender Kamera ([`05_Mikrocontroller_Stabilitaetstest`](05_Mikrocontroller_Stabilitaetstest/README.md))

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="05_Mikrocontroller_Stabilitaetstest/docs/images/readme/live_zyklus_dark.png">
  <source media="(prefers-color-scheme: light)" srcset="05_Mikrocontroller_Stabilitaetstest/docs/images/readme/live_zyklus_light.png">
  <img src="05_Mikrocontroller_Stabilitaetstest/docs/images/readme/live_zyklus_light.png" width="100%" alt="Ein Zyklus der vollständigen Kamera-Pipeline auf dem ESP32-S3">
</picture>

Hier berechnet der Controller Aufnahme, Zuschnitt, Lanczos-Verkleinerung, Quantisierung und Inferenz selbst, wie im Betrieb. Wie bei den Inferenz-Dauertests laufen die QAT-Konfigurationen der drei Bildquellen unter denselben drei Bedingungen, also neun Konfigurationen je **30 Minuten** ohne Unterbrechung, dazu zwei Wiederholungsläufe. Erfasst werden die Zeiten jedes Teilschritts, Bildausfälle, Registerstände und Neustarts. Zusätzlich wird die Rechenzeit der Grauwertquantisierung allein bestimmt.

---

## Teilprojekte

| | Ordner | Inhalt |
|:-:|---|---|
| 📄 | [`01_Schriftliche_Arbeit`](01_Schriftliche_Arbeit/04_Abgabe/) | Die abgegebene Bachelorarbeit als PDF |
| 📷 | [`02_Datenerfassung`](02_Datenerfassung/README.md) | Aufnahmeapparatur mit Bauanleitung, Firmware für ESP32-S3-EYE und Arduino, Python-GUI für die automatische Datenerfassung |
| 🧠 | [`03_Modellentwicklung`](03_Modellentwicklung/README.md) | Eingangsquantisierung, MobileNetV2, Training, PTQ und QAT, Statistik, Zusatzversuche (128 × 128, Fehlerdiffusion, PTQ-Diagnose) |
| ⏱️ | [`04_Mikrocontroller_Inferenz`](04_Mikrocontroller_Inferenz/README.md) | Laufzeit, Speicherbedarf und PC-Abgleich auf dem ESP32-S3 in 42 Bedingungen, Inferenz-Dauertests |
| 🔁 | [`05_Mikrocontroller_Stabilitaetstest`](05_Mikrocontroller_Stabilitaetstest/README.md) | Vollständige Live-Kamera-Pipeline auf dem ESP32-S3, Rechenzeit der Grauwertquantisierung, 30-Minuten-Dauertests |
| 📊 | [`06_Ergebnisse`](06_Ergebnisse/README.md) | Alle Rohergebnisse, unabhängige [Auswertung](06_Ergebnisse/05_Auswertung/README.md) und [finale Abbildungen und Tabellen](06_Ergebnisse/06_Finale_Ergebnisse/README.md) |
| ⚖️ | [`LICENSES`](LICENSES/README.md) | Lizenztexte: CC BY 4.0 für Dokumentation und Daten, Pillow-Lizenz für übernommenen Drittanbieter-Code |

Die Teilprojekte `02` bis `05` beschreiben Methodik und Code. Ihre Ergebnisse liegen gesammelt in [`06_Ergebnisse`](06_Ergebnisse/README.md).

```mermaid
flowchart LR
    A["02 · Datenerfassung"] -->|"2.400 Bilder"| B["03 · Modellentwicklung"]
    B -->|"TFLite-Modelle,<br/>Referenzausgaben"| C["04 · Inferenz"]
    C -->|"unveränderte Modelle"| D["05 · Stabilitätstest"]
    A & B & C & D -->|"Rohergebnisse"| E["06 · Ergebnisse"]
    E -->|"Abbildungen, Tabellen"| F["01 · Arbeit"]
```

---

## Wichtigste Erkenntnisse

> **Hinweis**  
> Dieser Abschnitt ist eine gekürzte Zusammenfassung. Herleitung, alle Einzelwerte und die Diskussion stehen in der [schriftlichen Arbeit](01_Schriftliche_Arbeit/04_Abgabe/) in Kapitel 4 (Ergebnisse) und Kapitel 5 (Diskussion).

<div align="center">

| 98,6 % | × 13,6 | ≈ 39 % | 4.608 Byte |
|:-:|:-:|:-:|:-:|
| Makro-F1 mit 8 Bit und QAT,<br>Mittel über fünf Seeds | schnellere Inferenz durch INT8,<br>etwa 137 ms je Bild | Modelldatei und Tensor-Arena<br>von INT8 gegenüber FP32 | Ersparnis im Bildquellpuffer<br>durch die 4-Bit-Quelle |

</div>

### FF1 · Eingangs- und Modellquantisierung

*Wie wirken sich 4-Bit-Eingang und INT8-Modell einzeln und gemeinsam auf Güte, Speicher und Laufzeit aus?*

> **Antwort**  
> Die beiden Quantisierungsebenen wirken sehr unterschiedlich. **INT8 bestimmt fast den gesamten Ressourcenbedarf**, mit QAT ohne Verlust an Güte. **Die 4-Bit-Quelle kostet bei FP32 und QAT nur etwa einen halben Prozentpunkt** und spart 4.608 Byte Bildquellpuffer. Unter QAT addieren sich beide Effekte, nur unter PTQ verstärkt das Abschneiden den Verlust.

<p align="center">
  <img src="06_Ergebnisse/06_Finale_Ergebnisse/3_Abbildungen_und_Tabellen_als_Bild/Abbildung_04_01_Klassifikationsguete.png" width="88%" alt="Makro-F1-Wert und Exact-Match-Rate der neun Hauptkonfigurationen">
</p>
<p align="center"><sub>Abb. 4.1 der Arbeit: Makro-F1-Wert und Exact-Match-Rate der neun Hauptkonfigurationen, Mittelwert über fünf Trainingsseeds.</sub></p>

| | Erkenntnis |
|:-:|---|
| **1** | **QAT mit 8 Bit** erreicht im Mittel 98,6 % Makro-F1 und liegt leicht über FP32 (98,0 %). PTQ verliert gegenüber FP32 2,6 Prozentpunkte bei 8 Bit und bis zu 8,1 Prozentpunkte bei 4 Bit. |
| **2** | **Die 4-Bit-Quelle allein** senkt den Makro-F1-Wert bei FP32 und QAT nur um etwa einen halben Prozentpunkt. Das ist statistisch nicht entscheidbar. Unter QAT sind Rundung und Abschneiden praktisch gleichwertig. |
| **3** | **Zusammenwirken:** Nur unter PTQ verstärken sich beide Maßnahmen. Mit Abschneiden kommen 5,4 Prozentpunkte zusätzlicher Verlust hinzu, vor allem durch falsch gemeldete Unterlegscheiben. Eine geänderte Kalibrierung behebt das nicht. Unter QAT gibt es keine Wechselwirkung. |
| **4** | **Ressourcen:** INT8 verkleinert Modelldatei und Tensor-Arena auf rund 39 % und beschleunigt die Inferenz um den Faktor 13,6 auf etwa 137 ms. Die 4-Bit-Quelle halbiert den Bildquellpuffer von 9.216 auf 4.608 Byte. Das Entpacken verlängert die Eingabebereitstellung dabei um höchstens 0,6 ms. |

<p align="center">
  <img src="06_Ergebnisse/06_Finale_Ergebnisse/3_Abbildungen_und_Tabellen_als_Bild/Abbildung_04_02_Quantisierungseffekte.png" width="88%" alt="Gepaarte Effekte der Eingangs- und Modellquantisierung auf den Makro-F1-Wert mit Relevanzschwelle">
</p>
<p align="center"><sub>Abb. 4.2 der Arbeit: Änderung des Makro-F1-Werts durch die Bildquelle (Z2), durch INT8 (Z3) und ihre Wechselwirkung (Z4), mit 95-%-Intervallen und Relevanzschwelle ±1 Prozentpunkt.</sub></p>

<table>
<tr>
<td width="50%" valign="top">

<img src="06_Ergebnisse/06_Finale_Ergebnisse/3_Abbildungen_und_Tabellen_als_Bild/Abbildung_04_04_Laufzeit.png" width="100%" alt="Eingabebereitstellung und Gesamtverarbeitungszeit der neun Hauptkonfigurationen auf dem ESP32-S3">

<sub>Abb. 4.4 der Arbeit: Eingabebereitstellung und Gesamtzeit je Aufruf, Median aus 1.200 Aufrufen.</sub>

</td>
<td width="50%" valign="top">

<img src="06_Ergebnisse/06_Finale_Ergebnisse/3_Abbildungen_und_Tabellen_als_Bild/Abbildung_04_05_Speicherbedarf.png" width="100%" alt="Modelldatei, Tensor-Arena und Bildquellpuffer der neun Hauptkonfigurationen">

<sub>Abb. C.1 der Arbeit: Modelldatei, Tensor-Arena und Bildquellpuffer.</sub>

</td>
</tr>
</table>

### FF2 · Betrieb mit geänderter Bildquelle

*Was passiert, wenn ein fertig trainiertes Modell ohne erneutes Training oder neue Kalibrierung Bilder einer anderen Bildquelle erhält?*

> **Antwort**  
> Unter FP32 und QAT reagieren die Modelle **deutlich empfindlicher auf den Wechsel der Bildquelle als auf die Bittiefe selbst**. Ein eigenes Training auf der 4-Bit-Quelle holt den Verlust fast vollständig zurück. **Unter PTQ kehrt sich das um:** Dort ist es besser, das 8-Bit-Modell unverändert weiterzuverwenden.

<p align="center">
  <img src="06_Ergebnisse/06_Finale_Ergebnisse/3_Abbildungen_und_Tabellen_als_Bild/Abbildung_04_03_Kreuzbetrieb.png" width="88%" alt="Makro-F1-Wert der Modelle mit eigener und fremder Bildquelle">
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

### Betrieb auf dem Zielsystem

<p align="center">
  <img src="06_Ergebnisse/06_Finale_Ergebnisse/3_Abbildungen_und_Tabellen_als_Bild/Abbildung_04_06_Kamera_Zeitanteile.png" width="88%" alt="Zeitanteile eines Zyklus im Kamera-Dauertest">
</p>
<p align="center"><sub>Abb. 4.5 der Arbeit: Zeitanteile eines Zyklus im Kamera-Dauertest.</sub></p>

| | Erkenntnis |
|:-:|---|
| **5** | **Dauertests:** Alle QAT-Konfigurationen liefen je 30 Minuten mit gespeicherten Bildern und mit laufender Kamera ohne technischen Fehler oder Neustart. In allen 42 Messbedingungen stimmen die Entscheidungen des ESP32-S3 mit der PC-Referenz überein. |
| **6** | **Takt der Kamera-Kette:** Ein Zyklus dauert rund 800 ms. Bei 96 × 96 entfallen davon rund **380 ms auf das Warten auf das nächste Kamerabild**, 281 ms auf Zuschnitt und Lanczos-Verkleinerung und 137 ms auf Eingabe, Inferenz und Entscheidung. Den Takt bestimmt also die Bildaufnahme mit nur einem Kamerapuffer, nicht das Netz. Eine schnellere Inferenz, etwa mit der Tensor-Arena im SRAM (−12 ms), verlängert nur die Wartezeit. |
| **7** | **Live-Ergebnis:** Die Grauwertquantisierung selbst dauert bei 96 × 96 höchstens 0,5 ms (Rundung), Abschneiden nur 0,1 ms. Mit 4 Bit A meldet das Modell die Unterlegscheibe im Hauptlauf in 94 bis 96 % der Zyklen, mit 8 Bit und 4 Bit R in nahezu allen (Abb. 4.7 der Arbeit). |

### Zusatzversuche

> **Ergänzend**  
> Diese Versuche gehören nicht zu den neun Hauptkonfigurationen. Sie prüfen, ob eine höhere Auflösung, Fehlerdiffusion oder die Tensor-Arena im internen SRAM die Ergebnisse ändern. Änderungen in Prozentpunkten (pp), Mittel über fünf Seeds.

| Zusatzversuch | Ergebnis |
|---|---|
| **128 × 128** | Unter PTQ steigt der Makro-F1-Wert mit 4 Bit relevant (R +3,3 pp, A +5,7 pp). Bei FP32 und QAT ist kein Unterschied entscheidbar. Dafür dauert ein Aufruf etwa 1,7-mal so lange (INT8 rund 233 ms), die Tensor-Arena wächst bei INT8 um den Faktor 1,4. |
| **Fehlerdiffusion** | Unter PTQ deutlich besser (R +3,0 pp, A +5,6 pp, beide relevant). Bei FP32 und QAT kein relevanter Unterschied. |
| **Tensor-Arena im SRAM** | Alle sechs INT8-Konfigurationen passen in das interne SRAM. Die Gesamtzeit sinkt um rund 12 ms (etwa 9 %), alle Entscheidungen bleiben gleich. In der Kamera-Kette verlängert sich dadurch nur die Wartezeit. |

> **Fazit**  
> Für das untersuchte System ist **8 Bit mit QAT** die günstigste Konfiguration. Eine 4-Bit-Quelle lohnt sich vor allem dann, wenn der Bildspeicher ein relevanter Engpass ist, und nur mit einem Modell, das auf genau dieser Quelle trainiert wurde.

Alle Abbildungen und Tabellen mit den Nummern der Arbeit: [`06_Ergebnisse/06_Finale_Ergebnisse`](06_Ergebnisse/06_Finale_Ergebnisse/README.md).

---

## Abgrenzung und Grenzen

### Was nicht untersucht wurde

| Bereich | Untersucht | Nicht Teil der Arbeit |
|---|---|---|
| **Objekte** | Schrauben, Muttern und Unterlegscheiben M2 bis M5, je ein Exemplar einer Bauform, in einer kontrolliert beleuchteten Apparatur | andere Bauformen, Werkstoffe, Oberflächen und Hersteller, fremde Datensätze |
| **Aufgabe** | welche Objektarten im Bild vorhanden sind | Lokalisierung, Zählung und Größenbestimmung |
| **Eingang** | 96 × 96 × 1 Pixel, gleichmäßige Quantisierung durch Rundung und Abschneiden im festen Bereich 0 bis 255 | optimierte Quantisierungsgrenzen, nichtlineare oder lernbare Kennlinien, Bildkompression, bildabhängige Normalisierung |
| **Modell** | MobileNetV2 (α = 0,35) in FP32, PTQ und QAT, Fine-Tuning ab `block_13_expand` | Training von Grund auf, 4-Bit-Arithmetik im Netz, gemischte Bitbreiten, Pruning, Architektursuche |
| **Wechsel der Bildquelle** | unverändertes Modell und eigenes Training als Grenzfälle | Nachtraining vorhandener Modelle |
| **Zielsystem** | ESP32-S3 auf dem ESP32-S3-EYE mit TFLM und ESP-NN | andere Mikrocontroller und Laufzeitumgebungen, Energiebedarf, Funkübertragung |

128 × 128 Pixel und Fehlerdiffusion sind nur ergänzend untersucht und gehören nicht zu den Forschungsfragen.

### Grenzen der Ergebnisse

- **Übertragbarkeit:** Alle Bilder stammen aus derselben Apparatur. Ob die Ergebnisse für neue Teile, andere Hintergründe oder ungeregelte Beleuchtung gelten, ist offen.
- **Statistik:** 40 unabhängige Testeinheiten und fünf Seeds begrenzen die Aussagekraft. Kleine Effekte wie der 4-Bit-Verlust unter FP32 und QAT bleiben deshalb unentschieden. Die Relevanzschwelle von einem Prozentpunkt ist eine projektspezifische Festlegung.
- **Nachträgliche 4-Bit-Bilder:** Die 4-Bit-Bilder entstehen aus 8-Bit-Aufnahmen. Ein Sensor mit vierbittiger Wandlung würde andere Bilder liefern.
- **Ressourcen:** Der Faktor 13,6 vergleicht die verfügbaren Implementierungen von FP32 und INT8, nicht allein die Zahlenformate. Die Halbierung des Bildquellpuffers gilt für ein abgelegtes, gepacktes Bild. In der Kamera-Kette wird sie nicht wirksam.
- **Kamera-Dauertest:** Eine nachgestellte Szene, eine Beleuchtung und je Lauf 30 Minuten. Seine Entscheidungen sind ein Funktionsnachweis, kein Maß für die Klassifikationsgüte.

<sub>Ausführlich in Kapitel 1.5.3 (Abgrenzung) und 5.2 (Limitationen) der Arbeit.</sub>

## Ausblick

| Richtung | Ansatz |
|---|---|
| **Daten** | Mehr unabhängige Testszenen, um kleine Effekte sicher zu entscheiden, sowie weitere Bauteile, Hintergründe und weniger kontrollierte Beleuchtung, um die Übertragbarkeit zu prüfen. |
| **Modell** | Eine Biaskorrektur, um die vermutete systematische Verschiebung bei PTQ mit 4-Bit-Quellen gezielt zu prüfen. Rauschen oder Fehlerdiffusion auf den Kalibrierbildern als einfache Gegenmaßnahme. |
| **Bildquelle** | Nichtlineare oder gelernte Kennlinien, die die 16 Stufen besser nutzen. Ein Training mit mehreren Darstellungen, das ein Modell für 8- und 4-Bit-Eingaben gleichermaßen vorbereitet. Ein Nachtraining vorhandener Modelle als Weg zwischen Weiterbetrieb und eigenem Training. |
| **Kamera-Kette** | Ein zweiter Kamerapuffer, damit das nächste Bild schon während der Verkleinerung aufgenommen wird. Der Takt würde nach einer Abschätzung von rund 800 auf etwa 420 ms sinken. Noch kürzer würde er mit einer geringeren Sensorauflösung wie 320 × 240 Pixel, die Aufnahme und Verkleinerung verkürzt. Dafür müsste der Datensatz neu aufgenommen und die Wirkung auf die Güte geprüft werden, vor allem bei den M2-Teilen. |
| **Arbeitsspeicher** | Eine abschnittsweise Verarbeitung der ersten, hochaufgelösten Netzschichten verspricht größere Einsparungen als die Bildquelle. |
| **Offene Fragen** | Ursache der längeren Inferenz bei 128 × 128 mit laufender Kamera, der periodischen Bildausfälle und der Helligkeitsschwankung im Kamera-Dauertest sowie der Energiebedarf der Kette. |

<sub>Ausführlich in Kapitel 5.1 und 6.2 der Arbeit.</sub>

---

## Reproduzieren

Der gesamte Versuch lässt sich mit den Dateien dieses Repositorys nachbauen und wiederholen: von der Aufnahmeapparatur über das Training bis zur Messung auf dem Mikrocontroller. Die Teilprojekte bauen aufeinander auf. Jede README beschreibt ausführlich, was benötigt wird, wie der Schritt abläuft und was dabei entsteht.

| | Schritt | Was dabei passiert | Benötigt |
|:-:|---|---|---|
| **1** | [**Apparatur bauen und Datensatz aufnehmen**](02_Datenerfassung/README.md) | Druckteile und Stückliste, bebilderte Bauanleitung in sieben Schritten, Firmware für Kamera und Arduino, GUI, die alle 2.400 Bilder nach festem Plan aufnimmt | 3D-Drucker, ESP32-S3-EYE, Arduino UNO R4 WiFi, Mac |
| **2** | [**Modelle trainieren und vergleichen**](03_Modellentwicklung/README.md) | szenengetrennte Aufteilung, Pilotstudie, Training über fünf Seeds, PTQ und QAT, statistischer Vergleich, Modellpaket für den Mikrocontroller | Datensatz aus Schritt 1, Rechner mit Python |
| **3** | [**Modelle auf dem ESP32-S3 vermessen**](04_Mikrocontroller_Inferenz/README.md) | eigene Firmware je Bedingung, Laufzeit und Speicher in 42 Bedingungen, Abgleich mit dem PC, Inferenz-Dauertests | Modelle aus Schritt 2, ESP32-S3, ESP-IDF |
| **4** | [**Kamera-Pipeline im Dauerbetrieb testen**](05_Mikrocontroller_Stabilitaetstest/README.md) | vollständige Kette mit laufender Kamera in der Apparatur, Rechenzeit der Quantisierung, 30-Minuten-Dauertests | Modelle aus Schritt 3, Apparatur aus Schritt 1 |
| **5** | [**Ergebnisse auswerten**](06_Ergebnisse/05_Auswertung/README.md) | unabhängige Nachrechnung aller Kennzahlen, Abbildungen und Tabellen der Arbeit aus den Rohdaten | Ergebnisse aus Schritt 1 bis 4 |

---

## Schriftliche Arbeit

Die vollständige Bachelorarbeit liegt in der abgegebenen Fassung als PDF im Ordner [`01_Schriftliche_Arbeit/04_Abgabe`](01_Schriftliche_Arbeit/04_Abgabe/). Sie enthält Grundlagen, Methodik, alle Ergebnisse mit Diskussion und das Literaturverzeichnis. Abbildungs- und Tabellennummern wie „Abb. 4.1“ in diesen READMEs beziehen sich auf die Arbeit.

## Drittanbieter-Code

Die Datenerfassung in [`02_Datenerfassung`](02_Datenerfassung/README.md#8-drittanbieter-code) nutzt Pillow (MIT-CMU) als Bibliothek für die Lanczos-Verkleinerung. Die Lanczos-Implementierung im Teilprojekt [`05_Mikrocontroller_Stabilitaetstest`](05_Mikrocontroller_Stabilitaetstest/README.md#8-drittanbieter-code) wurde auf Grundlage von Pillow 11.3.0 angepasst (MIT-CMU). Die Lizenzhinweise liegen unter [`LICENSES/LICENSE-Pillow-11.3.0.txt`](LICENSES/LICENSE-Pillow-11.3.0.txt). Die Komponenten unter `firmware/managed_components/` stammen aus der ESP-IDF-Komponentenverwaltung und stehen unter ihren eigenen Lizenzen.

---

## Lizenz

| Inhalt | Lizenz |
|---|---|
| Quellcode (Python, Shell, C/C++, Arduino, Konfiguration) | [MIT](LICENSE) |
| Dokumentation, Grafiken, Fotos, CAD-Dateien, Bilddatensatz, Ergebnisdaten | [CC BY 4.0](LICENSES/CC-BY-4.0.md) |
| Die Bachelorarbeit in [`01_Schriftliche_Arbeit`](01_Schriftliche_Arbeit/04_Abgabe/) | alle Rechte vorbehalten |
| Werke Dritter (ESP-IDF-Komponenten, Pillow-Anteile) | Lizenz des jeweiligen Urhebers, siehe [Drittanbieter-Code](#drittanbieter-code) |

Code und Material dürfen frei verwendet, verändert und weitergegeben werden, solange der Urheber genannt wird: **Oliver Braun, [github.com/olli-br](https://github.com/olli-br), [olli-br.de](http://olli-br.de)**. Jede Quelldatei nennt Urheber und Lizenz zusätzlich in ihrem Dateikopf (`SPDX-License-Identifier: MIT`). Alle Lizenztexte und eine Übersicht liegen im Ordner [`LICENSES`](LICENSES/README.md).

---

## Mehr zum Projekt

Eine grafisch aufbereitete Fassung dieser Arbeit und weitere Projekte gibt es auf [**olli-br.de**](http://olli-br.de).

<p align="center"><sub>© 2026 Oliver Braun · <a href="https://github.com/olli-br">github.com/olli-br</a> · <a href="http://olli-br.de">olli-br.de</a></sub></p>
