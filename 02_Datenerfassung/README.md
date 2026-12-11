<div align="center">

# 02 · Datenerfassung

**Aufnahmeapparatur und Aufnahmesoftware für einen kontrollierten 8-/4-Bit-Bilddatensatz**

Teil der Bachelorarbeit *„Systematische Analyse der Trade-offs zwischen Eingangs- und Modellquantisierung<br>in einer CNN-basierten Embedded-Vision-Pipeline auf einem ESP32-S3-Mikrocontroller“*

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/readme/hero_dark.gif">
  <img src="docs/images/readme/hero_light.gif" width="72%" alt="Animiertes CAD-Modell der Aufnahmeapparatur: Die Ansicht umkreist den Aufbau, der Drehteller fährt nacheinander die fünf Aufnahmepositionen an">
</picture>

<sub>CAD-Modell der Apparatur mit 10°-Kamerahalterung. Der Drehteller fährt die fünf Positionen einer Aufnahmegruppe an und kehrt danach auf 0° zurück.</sub>

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![ESP-IDF](https://img.shields.io/badge/ESP--IDF-5.4.4-E7352C?logo=espressif&logoColor=white)
![Arduino](https://img.shields.io/badge/Arduino-UNO_R4_WiFi-00878F?logo=arduino&logoColor=white)
![Aufnahmeplan](https://img.shields.io/badge/Aufnahmeplan-2.400_Bilder-555)

[Überblick](#überblick) · [Aufnahmegeometrie](#1-versuchsaufbau-und-aufnahmeplan) · [Bauanleitung](#3-bauanleitung) · [Installation](#4-firmware-und-installation) · [GUI](#5-gui-und-aufnahmeablauf) · [Ausgabedatensatz](#6-bilderzeugung-und-ausgabedatensatz)

</div>

---

Dieses Teilprojekt umfasst die eigens entwickelte Aufnahmeapparatur und die Software, mit der der Bilddatensatz für die Erkennung von **Schrauben, Muttern und Unterlegscheiben** entsteht. Jede Kameraaufnahme wird als **8-Bit-Grauwertbild** gespeichert, die **4-Bit-Darstellungen** werden daraus abgeleitet. Weil alle Varianten aus derselben Belichtung stammen, lässt sich der Einfluss der Eingangsquantisierung später getrennt von der Modellquantisierung untersuchen.

Ein **Arduino UNO R4 WiFi** steuert Drehteller und Beleuchtung, ein **ESP32-S3-EYE v2.2** mit OV2640-Kamera nimmt die Bilder auf und überträgt sie an einen **Mac Mini M4**. Eine Python-GUI arbeitet einen vorab festgelegten Aufnahmeplan ab, prüft jede Aufnahme und legt sie mit Metadaten ab.

| Eingang | Ergebnis | Weiter in |
|---|---|---|
| Aufnahmeplan [`config/capture_plan.csv`](config/capture_plan.csv), Bauteile auf dem Drehteller | 2.400 Aufnahmen als Y-Kanal-PNG und abgeleitete 96 × 96-Varianten (8 Bit, 4 Bit R, 4 Bit R mit Fehlerdiffusion) | [`03_Modellentwicklung`](../03_Modellentwicklung/README.md) |

> **Hinweis**  
> Die Split-Spalte im Aufnahmeplan (70/15/15) und die dort markierten 24 Verifikationsbilder sind **vorläufig**. Sie bestimmen nur, in welchem Ordner ein Bild abgelegt wird. Die für Training und Auswertung maßgebliche, szenengetrennte Aufteilung (60/20/20) legt die Modellentwicklung in [`config/dataset_split.csv`](../03_Modellentwicklung/config/dataset_split.csv) fest, siehe [Finaler Datensatz-Split](../03_Modellentwicklung/README.md#42-finaler-datensatz-split-configdataset_splitcsv).

## Inhalt

- [Überblick](#überblick)
  - [So läuft eine Aufnahme ab](#so-läuft-eine-aufnahme-ab)
  - [Untersuchungsobjekte und Beispielaufnahmen](#untersuchungsobjekte-und-beispielaufnahmen)
- [1. Versuchsaufbau und Aufnahmeplan](#1-versuchsaufbau-und-aufnahmeplan)
- [2. Hardware und Stückliste](#2-hardware-und-stückliste)
- [3. Bauanleitung](#3-bauanleitung)
- [4. Firmware und Installation](#4-firmware-und-installation)
- [5. GUI und Aufnahmeablauf](#5-gui-und-aufnahmeablauf)
- [6. Bilderzeugung und Ausgabedatensatz](#6-bilderzeugung-und-ausgabedatensatz)
- [7. Projektdateien und Quellen](#7-projektdateien-und-quellen)
- [8. Drittanbieter-Code](#8-drittanbieter-code)

---

## Überblick

<p align="center">
  <img src="docs/images/readme/fotos/01_gesamtaufbau.jpg" width="100%" alt="Fotografie der aufgebauten Datenerfassung: Apparatur mit Drehteller, Kamerahalterung und vier LEDs, daneben Labornetzteil, Steuerplatine und Mac Mini, im Hintergrund die Aufnahme-GUI auf dem Monitor">
  <br><sub><b>Realer Aufbau im Betrieb:</b> Drehteller mit Moosgummi, Kamerahalterung mit ESP32-S3-EYE, vier LEDs mit IRF520-Treibern, Labornetzteil, Mac Mini und die Aufnahme-GUI auf dem Monitor</sub>
</p>

| | |
|---|---|
| **Objekte** | Schrauben M2×12 bis M5×12, Muttern und Unterlegscheiben M2 bis M5 |
| **Belegungszustände** | 8 (leer, drei Einzelteile, alle Zweier- und die Dreierkombination) |
| **Aufnahmeplan** | 2.400 Bilder in 480 Fünfergruppen · 300 Bilder je Zustand · 800 je Kamerawinkel |
| **Variation** | 3 Kameraneigungen (0°, 10°, 20°) · 5 Drehtellerpositionen · 5 Lichtprofile |
| **Sensor** | OV2640, Y-Kanal (Luma) 1600 × 1200, 8 Bit, verlustfrei als PNG |
| **Modell-Eingang** | 96 × 96 Pixel als 8-Bit-Master, 4 Bit R (Rundung) und 4 Bit R mit Floyd–Steinberg-Fehlerdiffusion. 4 Bit A (Abschneiden) leitet die Modellentwicklung aus dem 8-Bit-Master ab |

### So läuft eine Aufnahme ab

Für jede Fünfergruppe werden die Bauteile einmal von Hand platziert. Danach nimmt die Apparatur automatisch fünf Bilder auf, jeweils mit einer anderen Kombination aus Drehtellerposition und Lichtprofil.

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/readme/aufnahmezyklus_dark.gif">
  <img src="docs/images/readme/aufnahmezyklus_light.gif" width="88%" alt="Animation einer Aufnahmegruppe: Der Drehteller fährt 0°, 72°, 144°, 216° und 288° an, je Bild wird ein anderes Lichtprofil geschaltet und das Bild übertragen">
</picture>
</div>

Pro Bild tauschen GUI, Arduino und Kamera die folgenden Befehle aus (Beispiel: zweites Bild der Gruppe `G452`):

```mermaid
sequenceDiagram
    autonumber
    participant GUI as Mac · GUI (app.py)
    participant UNO as UNO R4 · Drehteller + LEDs
    participant CAM as ESP32-S3-EYE · Kamera
    GUI->>UNO: LEDS_OFF
    GUI->>UNO: ANGLE 72.0
    UNO-->>GUI: OK ANGLE table=72.0
    Note over GUI: 0,60 s Beruhigung
    GUI->>CAM: PREPARE_CAPTURE, STATUS
    Note over GUI: Kamera gegen gesperrte Konfiguration prüfen
    GUI->>UNO: LEDS 1 100
    Note over GUI: 1,00 s Licht stabilisieren
    GUI->>CAM: STATUS
    GUI->>UNO: STATUS
    Note over GUI: Winkel, LEDs, PWM und Plan abgleichen
    GUI->>CAM: CAPTURE B2257_W1_T27_P1_D1_L2
    Note over CAM: 2 Frames verwerfen,<br/>1 Y-Frame 1600 × 1200 lesen
    CAM-->>GUI: FRAME_BEGIN … checksum
    GUI->>UNO: LEDS_OFF
    CAM-->>GUI: Y8_CHUNK 0 … 2499 (Base64, je 768 Byte)
    CAM-->>GUI: FRAME_END
    Note over GUI: Länge und FNV-1a-Prüfsumme prüfen,<br/>Kamerastatus vergleichen, Varianten speichern
```

Drehtellerposition (`D0`–`D4`) und Lichtprofil (`L0`–`L4`) sind zyklisch gegeneinander verschoben: Jede Gruppe enthält jede Position und jedes Profil genau einmal, und jedes der fünf Verschiebungsmuster kommt in 96 Gruppen vor.

### Untersuchungsobjekte und Beispielaufnahmen

<p align="center">
  <img src="docs/images/readme/fotos/02_alleUntersuchungsobjekte.jpg" width="56%" alt="Verwendete Schrauben, Muttern und Unterlegscheiben M2 bis M5">
  <br><sub>Schrauben M2×12 bis M5×12, Muttern M2 bis M5 und Unterlegscheiben M2 bis M5 (je ein Exemplar pro Größe)</sub>
</p>

Jede Spalte zeigt **dieselbe Belichtung** in vier Darstellungen: den hochaufgelösten Y-Kanal und die drei daraus abgeleiteten 96 × 96-Varianten.

<table>
<tr>
  <th></th>
  <th><sub>Leer</sub></th><th><sub>Schraube</sub></th><th><sub>Mutter</sub></th><th><sub>Scheibe</sub></th>
  <th><sub>Schraube + Mutter</sub></th><th><sub>Schraube + Scheibe</sub></th><th><sub>Mutter + Scheibe</sub></th><th><sub>alle drei</sub></th>
</tr>
<tr>
  <th><sub>Y-Kanal<br>1600×1200</sub></th>
  <td><img src="docs/images/readme/beispiele/sensor_y_B0183.png" alt="Y-Kanal B0183"></td>
  <td><img src="docs/images/readme/beispiele/sensor_y_B0528.png" alt="Y-Kanal B0528"></td>
  <td><img src="docs/images/readme/beispiele/sensor_y_B0663.png" alt="Y-Kanal B0663"></td>
  <td><img src="docs/images/readme/beispiele/sensor_y_B0963.png" alt="Y-Kanal B0963"></td>
  <td><img src="docs/images/readme/beispiele/sensor_y_B1268.png" alt="Y-Kanal B1268"></td>
  <td><img src="docs/images/readme/beispiele/sensor_y_B1658.png" alt="Y-Kanal B1658"></td>
  <td><img src="docs/images/readme/beispiele/sensor_y_B1863.png" alt="Y-Kanal B1863"></td>
  <td><img src="docs/images/readme/beispiele/sensor_y_B2378.png" alt="Y-Kanal B2378"></td>
</tr>
<tr>
  <th><sub>8 Bit<br>256 Stufen</sub></th>
  <td><img src="docs/images/readme/beispiele/8bit_B0183.png" alt="8 Bit B0183"></td>
  <td><img src="docs/images/readme/beispiele/8bit_B0528.png" alt="8 Bit B0528"></td>
  <td><img src="docs/images/readme/beispiele/8bit_B0663.png" alt="8 Bit B0663"></td>
  <td><img src="docs/images/readme/beispiele/8bit_B0963.png" alt="8 Bit B0963"></td>
  <td><img src="docs/images/readme/beispiele/8bit_B1268.png" alt="8 Bit B1268"></td>
  <td><img src="docs/images/readme/beispiele/8bit_B1658.png" alt="8 Bit B1658"></td>
  <td><img src="docs/images/readme/beispiele/8bit_B1863.png" alt="8 Bit B1863"></td>
  <td><img src="docs/images/readme/beispiele/8bit_B2378.png" alt="8 Bit B2378"></td>
</tr>
<tr>
  <th><sub>4 Bit R<br>16 Stufen</sub></th>
  <td><img src="docs/images/readme/beispiele/4bit_B0183.png" alt="4 Bit B0183"></td>
  <td><img src="docs/images/readme/beispiele/4bit_B0528.png" alt="4 Bit B0528"></td>
  <td><img src="docs/images/readme/beispiele/4bit_B0663.png" alt="4 Bit B0663"></td>
  <td><img src="docs/images/readme/beispiele/4bit_B0963.png" alt="4 Bit B0963"></td>
  <td><img src="docs/images/readme/beispiele/4bit_B1268.png" alt="4 Bit B1268"></td>
  <td><img src="docs/images/readme/beispiele/4bit_B1658.png" alt="4 Bit B1658"></td>
  <td><img src="docs/images/readme/beispiele/4bit_B1863.png" alt="4 Bit B1863"></td>
  <td><img src="docs/images/readme/beispiele/4bit_B2378.png" alt="4 Bit B2378"></td>
</tr>
<tr>
  <th><sub>4 Bit R mit<br>Fehlerdiffusion</sub></th>
  <td><img src="docs/images/readme/beispiele/4bit_dithered_B0183.png" alt="4 Bit Dithering B0183"></td>
  <td><img src="docs/images/readme/beispiele/4bit_dithered_B0528.png" alt="4 Bit Dithering B0528"></td>
  <td><img src="docs/images/readme/beispiele/4bit_dithered_B0663.png" alt="4 Bit Dithering B0663"></td>
  <td><img src="docs/images/readme/beispiele/4bit_dithered_B0963.png" alt="4 Bit Dithering B0963"></td>
  <td><img src="docs/images/readme/beispiele/4bit_dithered_B1268.png" alt="4 Bit Dithering B1268"></td>
  <td><img src="docs/images/readme/beispiele/4bit_dithered_B1658.png" alt="4 Bit Dithering B1658"></td>
  <td><img src="docs/images/readme/beispiele/4bit_dithered_B1863.png" alt="4 Bit Dithering B1863"></td>
  <td><img src="docs/images/readme/beispiele/4bit_dithered_B2378.png" alt="4 Bit Dithering B2378"></td>
</tr>
</table>

<sub>Bilder `B0183`, `B0528`, `B0663`, `B0963`, `B1268`, `B1658`, `B1863`, `B2378` (Ablageordner `validation`). Die räumliche Auflösung bleibt bei 96 × 96, nur die Zahl der Grauwertstufen sinkt von 256 auf 16. Die 96 × 96-Bilder sind hier ohne Glättung dreifach vergrößert, damit die Graustufen sichtbar bleiben. Die Variante mit Fehlerdiffusion wird mitgespeichert und nur im Zusatzversuch verwendet. Originale in voller Auflösung: [`docs/images/03_Datensatzbeispiele/`](docs/images/03_Datensatzbeispiele/).</sub>

---

## 1. Versuchsaufbau und Aufnahmeplan

### Aufnahmegeometrie

Die Kamera blickt aus **65 mm** Abstand auf die Mitte des Drehtellers. Die Neigung wird über drei austauschbare, verschraubte Halterungen eingestellt. Weil jede Halterung die Kamera um den Drehtellermittelpunkt schwenkt, bleiben Abstand und Bildmitte bei allen drei Stellungen gleich, nur der Blickwinkel auf die Objekte ändert sich.

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/readme/kamerawinkel_dark.png">
  <img src="docs/images/readme/kamerawinkel_light.png" width="100%" alt="Schnitt durch die Apparatur bei 0, 10 und 20 Grad Kameraneigung: Die gestrichelte optische Achse trifft jeweils nach 65 mm die Drehtellermitte">
</picture>
<br><sub>Schnitt durch die Kameraachse für die drei Halterungen (CAD-Modell). Die Bezeichnungen W0 bis W2 entsprechen dem Kürzel <code>W</code> im Dateinamen.</sub>
</p>

| Parameter | Realisierter Aufbau |
|---|---|
| Abstand Kamera – Drehtellermittelpunkt | **65 mm** |
| Kameraneigung | **0°, 10° oder 20°** (`W0`, `W1`, `W2`), wechselbare verschraubte Halterungen |
| Beleuchtung | **4 × AXD-1W-5V**, je ein IRF520-Treibermodul |
| Abstand LED – Drehtellermittelpunkt | **110 mm** je LED |
| LED-Neigung | **48°** gegenüber der Drehtellerebene |
| Horizontale LED-Anordnung | je **90°** zwischen benachbarten LEDs |
| Drehtellerpositionen | **0°, 72°, 144°, 216°, 288°** (`D0`–`D4`) |
| Drehtellerantrieb | Servo mit Zahnradübersetzung **50 : 20**, Fahrgeschwindigkeit 25 °/s |
| Drehtellerauflage | schwarzer Moosgummi |

Zum Wechsel des Kamerawinkels wird die Halterung `0gradHalterungESP32`, `10gradHalterungESP32` oder `20gradHalterungESP32` getauscht ([Schritt 6](#schritt-6--esp32-s3-eye-gehäuse-und-kamerahalterung)). Der Rest der Apparatur bleibt unverändert.

### Aufnahmeplan

Der vollständige Plan liegt in [`config/capture_plan.csv`](config/capture_plan.csv), inhaltlich gleich in der Excel-Datei [`config/Aufnahmeplan_2400_LED_explizit_Verifikation24.xlsx`](config/Aufnahmeplan_2400_LED_explizit_Verifikation24.xlsx). Er umfasst **2.400 Bilder in 480 Gruppen zu je fünf Aufnahmen** und deckt alle acht Belegungszustände ab: die leere Szene, die drei Einzelteile und alle Kombinationen. Je Zustand sind 300 Bilder vorgesehen, je Kamerawinkel 800.

Jede Fünfergruppe legt eine Bauteilkombination und eine manuelle Grundplatzierung (`P0`–`P4`) fest, die während der Gruppe unverändert bleibt. Die Apparatur fährt die fünf Kombinationen aus Drehtellerwinkel und Licht automatisch ab, erst danach werden die Teile neu platziert. Bei Mehrfachbelegungen werden jeweils gleiche Nenngrößen kombiniert, z. B. Schraube M4×12 mit Mutter M4.

Der Dateiname kodiert jede Aufnahme, z. B. `B2257_W1_T27_P1_D1_L2.png`:

| `B2257` | `W1` | `T27` | `P1` | `D1` | `L2` |
|---|---|---|---|---|---|
| Bildnummer | Kamerawinkel 10° | Bauteilvariante | Platzierung | Drehteller 72° | Lichtprofil |

### Ablageordner (vorläufige Aufteilung)

| Split im Plan | Bilder | Gruppen |
|---|---:|---:|
| Training (`train` im Plan, `training` im Ausgabeordner) | 1.680 (70 %) | 336 |
| Validation | 360 (15 %) | 72 |
| Test | 360 (15 %) | 72 |

Die Zuordnung steht **vor Beginn der Aufnahmen** im Plan und erfolgt **gruppenweise**: Die fünf Bilder einer unveränderten Platzierung landen nie in verschiedenen Ordnern. Für jede Kombination aus Belegungszustand und Kamerawinkel gilt 70/15/15. Zusätzlich sind **24 Validierungsbilder** (eines je Zustand und Kamerawinkel) als Verifikationsbilder markiert. Sie werden als Kopie nach `verification/` abgelegt und bilden **keinen vierten Datensatzteil**.

Diese Ordner sind nur die Ablage. Training und Auswertung verwenden die szenengetrennte Aufteilung aus der [Modellentwicklung](../03_Modellentwicklung/README.md#42-finaler-datensatz-split-configdataset_splitcsv), die jedes Bild aus seinem Ablageordner liest.

> **Wichtig**  
> Vor der ersten regulären Aufnahme prüfen, ob `config/capture_plan.csv` und die Excel-Datei denselben Aufnahmeplan abbilden. Beim Anlegen eines Datensatzordners kopiert die GUI diese Dateien. Eine spätere Änderung des Plans, auch nur der Split-Spalte, wird für einen bereits angelegten Datensatz nicht akzeptiert.

### Lichtprofile

| Profil | Eingeschaltete LEDs | PWM-Vorgabe | Beschreibung im Plan |
|---|---|---:|---|
| `L0` | 1, 2, 3, 4 | 25 % | dunkle, gleichmäßige Szene |
| `L1` | 1, 2, 3, 4 | 50 % | mittlere Referenzbeleuchtung |
| `L2` | 1 | 100 % | stark gerichtetes Licht von LED 1 |
| `L3` | 1 und 3 (gegenüberliegend) | 75 % | beidseitige Beleuchtung |
| `L4` | 1, 2, 3, 4 | 100 % | maximale gleichmäßige Beleuchtung |

Die Prozentwerte sind PWM-Sollwerte der Steuerung, **keine gemessene Lichtleistung**. Welche Kombination aus Drehtellerwinkel und Lichtprofil ein Bild bekommt, steht für jede Aufnahme einzeln im Plan.

---

## 2. Hardware und Stückliste

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/readme/explosion_dark.png">
  <img src="docs/images/readme/explosion_light.png" width="86%" alt="Explosionsdarstellung der Apparatur aus dem CAD-Modell mit beschrifteten Bauteilen von der Bodenplatte bis zur Kamerahalterung">
</picture>
<br><sub>Explosionsdarstellung aus dem CAD-Modell (ohne LEDs, Treibermodule und Kabel)</sub>
</p>

> **Tipp**  
> Die 3D-Modelle liegen unter [`hardware/`](hardware/): STEP-Dateien der Druckteile in [`hardware/step/`](hardware/step/), das Fusion-360-Archiv der Baugruppe in [`hardware/fusion360/`](hardware/fusion360/). [`docs/3d/apparatur_vorschau.stl`](docs/3d/apparatur_vorschau.stl) ist die zusammengebaute Apparatur, die GitHub im Browser als **drehbares 3D-Modell** anzeigt. Sie dient nur der Ansicht, gedruckt wird aus den STEP-Dateien.

<table>
<tr>
<td valign="top" width="50%">

**Elektronik und Antrieb**

| Anz. | Bauteil | Aufgabe |
|---:|---|---|
| 1 | ESP32-S3-EYE v2.2 mit OV2640 | Kamera, Bildübertragung |
| 1 | Arduino UNO R4 WiFi | Drehteller- und LED-Steuerung |
| 4 | AXD-1W-5V LED-Chip | Beleuchtung |
| 4 | IRF520 MOSFET-Treibermodul | Schalten und Dimmen der LED-Kanäle |
| 1 | MS18-Servo mit Zubehör | Drehtellerantrieb |
| 4 | Kugellager 608, 22 × 8 × 7 mm | zentrale Lagerung (1), Führung (3) |

Zusätzlich: **Mac Mini M4**, USB- und Anschlusskabel, Steckbrett und Steckverbinder, **externes 5-V-/1-A-Labornetzteil** für die LEDs, **schwarzes PLA** für die Druckteile.

</td>
<td valign="top" width="50%">

**Gedruckte Teile**

| Anz. | Datei / Bauteil |
|---:|---|
| 1 | `Bodenplatte` |
| 1 | `Deckel` (Drehteller) |
| 1 | `ServoZahnrad` |
| 3 | `Kugellager_stoepsel` |
| 3 | `Kugellager_stoepsel_kappe` |
| 4 | `CameraMountBoden` |
| 4 | `CameraMountOben` |
| 1 | `esp32s3BoxGehause` (Gehäuse)¹ |
| 1 | `0gradHalterungESP32` |
| 1 | `10gradHalterungESP32` |
| 1 | `20gradHalterungESP32` |

<sub>¹ Basiert auf der [Printables-Vorlage](https://www.printables.com/model/933484-esp32-s3-eye-camera-cover-mount/files). `hardware/step/esp32s3BoxGehause.step` enthält keine Geometrie, deshalb wird das Gehäuse aus der Vorlage gedruckt. In den CAD-Grafiken ist es vereinfacht nachgebildet.</sub>

</td>
</tr>
</table>

<details>
<summary><b>Befestigungsmaterial und Aufnahmeobjekte</b></summary>
<br>

| Verbindung / Baugruppe | Material |
|---|---|
| ESP32-Halterung an `CameraMountOben` | 4 × M2×12, 12 × M2×6×3,2-Einschmelzgewinde |
| LED-Halterungen | 8 × M3×8, 8 × M3-Unterlegscheibe |
| `CameraMountOben` an `CameraMountBoden` | 8 × M2×12, 8 × M2×6×3,2-Einschmelzgewinde |
| Drehtellerauflage | 1 × DIN-A4-Bogen schwarzer Moosgummi |
| Drehteller an Bodenplatte | 1 × Kugellager 608 |
| Drehtellerführung | 3 × Kugellager 608 |
| Servo an `ServoZahnrad` | 1 × M2×8 |
| Servo an Bodenplatte | 2 × M2×12 |
| `CameraMountBoden` an Bodenplatte | 4 × M3×12, 4 × M3×4×4,2-Einschmelzgewinde |

**Aufnahmeobjekte** (je ein physisches Exemplar pro Größe)

| Typ | Varianten |
|---|---|
| Schrauben | M2×12, M3×12, M4×12, M5×12 |
| Muttern | M2, M3, M4, M5 |
| Unterlegscheiben | M2, M3, M4, M5 |

</details>

### Verkabelung

<p align="center">
  <img src="docs/images/readme/verkabelung.svg" width="100%" alt="Verkabelungsschema: Mac Mini, Arduino UNO R4 WiFi, ESP32-S3-EYE, vier IRF520-Kanäle mit LEDs, Servo und Labornetzteil">
</p>

| Arduino UNO R4 WiFi | Verbindung |
|---|---|
| `D3` / `D5` / `D6` / `D10` | IRF520-Eingang für LED 1 / 2 / 3 / 4 (PWM) |
| `D9` | Servo-Steuersignal |
| `5V` | Servo und Steuerelektronik der vier IRF520-Module |
| `GND` | gemeinsame Masse für Servo, Treibermodule und Labornetzteil |
| USB | Mac Mini (serielle Steuerung und Versorgung des Arduino) |

Die LEDs hängen nicht direkt an den Arduino-Ausgängen, sondern werden über die Treibermodule aus dem externen 5-V-Netzteil versorgt. Die Masse des Netzteils ist mit der Arduino-Masse verbunden, damit Steuersignale und Leistungsversorgung ein gemeinsames Bezugspotenzial haben. Zwischen Arduino und ESP32-S3 gibt es keine direkte Verbindung, beide koordiniert die GUI über USB.

---

## 3. Bauanleitung

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/readme/montage_dark.gif">
  <img src="docs/images/readme/montage_light.gif" width="72%" alt="Animation der Montagereihenfolge aus dem CAD-Modell: Bodenplatte und Lager, Servo und Drehteller, untere und obere Kameraträger, Kamerahalterung mit Gehäuse">
</picture>
</div>

| Schritt | Baugruppe | Schrauben / Einsätze |
|:---:|---|---|
| [1](#schritt-1--bauteile-vorbereiten) | Bauteile vorbereiten | Gewindeeinsätze einschmelzen, LEDs löten |
| [2](#schritt-2--bodenplatte-und-kugellager) | Bodenplatte und Kugellager | – |
| [3](#schritt-3--servoantrieb-und-drehteller) | Servoantrieb und Drehteller | 2 × M2×12, 1 × M2×8 |
| [4](#schritt-4--untere-kameraträger) | Untere Kameraträger | 4 × M3×12 |
| [5](#schritt-5--obere-kameraträger) | Obere Kameraträger | 8 × M2×12 |
| [6](#schritt-6--esp32-s3-eye-gehäuse-und-kamerahalterung) | ESP32-S3-EYE, Gehäuse und Kamerahalterung | 4 × M2×12 |
| [7](#schritt-7--led-beleuchtung-und-verkabelung) | LED-Beleuchtung und Verkabelung | 8 × M3×8, 8 × Scheibe M3 |
| [8](#schritt-8--anschluss-an-den-mac-mini) | Anschluss an den Mac Mini | – |

<sub>Jeder Schritt zeigt links die CAD-Ansicht (Teile des Schritts blau hervorgehoben) und darunter nummerierte Fotos des realen Aufbaus (Schritt.Bild, z. B. 3.2).</sub>

### Schritt 1 · Bauteile vorbereiten

Alle Druckteile herstellen und nach ihrer Bezeichnung beschriften, damit sie bei der Montage eindeutig zuzuordnen sind. Danach die Gewindeeinsätze in die vorgesehenen Öffnungen einschmelzen und die Anschlussleitungen an die vier LEDs löten.

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/readme/bauanleitung/schritt1_dark.jpg">
  <img src="docs/images/readme/bauanleitung/schritt1_light.jpg" width="100%" alt="Fotos zu Schritt 1 der Bauanleitung, nummeriert 1.1 bis 1.x">
</picture>
</p>

### Schritt 2 · Bodenplatte und Kugellager

<table>
<tr>
<td width="26%" valign="top" align="center"><img src="docs/images/readme/cad_schritt2.png" width="230" alt="CAD-Ansicht: Bodenplatte und Kugellager hervorgehoben"></td>
<td valign="top">

**Benötigt:** 1 × `Bodenplatte` · 4 × Kugellager 608 · 3 × `Kugellager_stoepsel` · 3 × `Kugellager_stoepsel_kappe`

1. Ein Kugellager in die **zentrale Lageraufnahme** der `Bodenplatte` einsetzen. Es lagert den Drehteller.
2. Die drei weiteren Lager mit `Kugellager_stoepsel` und `Kugellager_stoepsel_kappe` an den vorgesehenen Positionen montieren. Sie führen und stabilisieren den Drehteller seitlich.

</td>
</tr>
</table>

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/readme/bauanleitung/schritt2_dark.jpg">
  <img src="docs/images/readme/bauanleitung/schritt2_light.jpg" width="100%" alt="Fotos zu Schritt 2 der Bauanleitung, nummeriert 2.1 bis 2.x">
</picture>
</p>

### Schritt 3 · Servoantrieb und Drehteller

<table>
<tr>
<td width="26%" valign="top" align="center"><img src="docs/images/readme/cad_schritt3.png" width="230" alt="CAD-Ansicht: Servo, Servo-Zahnrad und Drehteller hervorgehoben, Drehteller halbtransparent"></td>
<td valign="top">

**Benötigt:** 1 × MS18-Servo · 2 × M2×12 · 1 × M2×8 · 1 × `ServoZahnrad` · 1 × `Deckel` (Drehteller) · Moosgummi · Aufbau aus Schritt 2

1. **Servo** in die Aufnahme der `Bodenplatte` setzen und mit zwei M2×12 befestigen.
2. **`ServoZahnrad`** mit dem passenden Servoaufsatz auf die Abtriebswelle setzen und mit einer M2×8 sichern.
3. **Moosgummi** auf die Oberseite des `Deckel` kleben und entlang der Kontur zuschneiden. Er ist die Auflagefläche für die Bauteile.
4. **`Deckel`** in die Lagerung der `Bodenplatte` einsetzen. Er muss mit dem Servo-Zahnrad im Eingriff stehen und sich gleichmäßig drehen lassen.

</td>
</tr>
</table>

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/readme/bauanleitung/schritt3_dark.jpg">
  <img src="docs/images/readme/bauanleitung/schritt3_light.jpg" width="100%" alt="Fotos zu Schritt 3 der Bauanleitung, nummeriert 3.1 bis 3.x">
</picture>
</p>

### Schritt 4 · Untere Kameraträger

<table>
<tr>
<td width="26%" valign="top" align="center"><img src="docs/images/readme/cad_schritt4.png" width="230" alt="CAD-Ansicht: vier untere Kameraträger hervorgehoben"></td>
<td valign="top">

**Benötigt:** 4 × `CameraMountBoden` · 4 × M3×12 · Aufbau aus Schritt 3

1. Die vier `CameraMountBoden` an den Befestigungspunkten der `Bodenplatte` ansetzen.
2. Jeden Träger mit einer M3×12 befestigen. Auf korrekte Ausrichtung und festen Sitz aller vier Träger achten.

</td>
</tr>
</table>

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/readme/bauanleitung/schritt4_dark.jpg">
  <img src="docs/images/readme/bauanleitung/schritt4_light.jpg" width="100%" alt="Fotos zu Schritt 4 der Bauanleitung, nummeriert 4.1 bis 4.x">
</picture>
</p>

### Schritt 5 · Obere Kameraträger

<table>
<tr>
<td width="26%" valign="top" align="center"><img src="docs/images/readme/cad_schritt5.png" width="230" alt="CAD-Ansicht: vier obere Kameraträger hervorgehoben"></td>
<td valign="top">

**Benötigt:** 4 × `CameraMountOben` · 8 × M2×12 · Aufbau aus Schritt 4

1. Je einen `CameraMountOben` auf einen montierten `CameraMountBoden` setzen.
2. Jeden oberen Träger mit zwei M2×12 am unteren Träger befestigen (insgesamt acht Schrauben).

> **Wichtig:** Die Träger nach ihrer **Nummerierung 1 bis 4** ausrichten (siehe Draufsicht).

</td>
</tr>
</table>

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/readme/bauanleitung/schritt5_dark.jpg">
  <img src="docs/images/readme/bauanleitung/schritt5_light.jpg" width="100%" alt="Fotos zu Schritt 5 der Bauanleitung, nummeriert 5.1 bis 5.x">
</picture>
</p>

### Schritt 6 · ESP32-S3-EYE, Gehäuse und Kamerahalterung

<table>
<tr>
<td width="26%" valign="top" align="center"><img src="docs/images/readme/cad_schritt6.png" width="230" alt="CAD-Ansicht: ESP32-S3-EYE mit Gehäuse und 10-Grad-Halterung hervorgehoben"></td>
<td valign="top">

**Benötigt:** 1 × ESP32-S3-EYE · 1 × `esp32s3BoxGehause` · 1 × `10gradHalterungESP32` · 4 × M2×12 · Aufbau aus Schritt 5

1. Das ESP32-S3-EYE in das `esp32s3BoxGehause` einsetzen. Display und Kamera zeigen durch die Öffnungen des Gehäuses nach unten zum Drehteller.
2. Das Gehäuse auf die `10gradHalterungESP32` stecken.
3. Die Halterung unter dem Kreuz der vier `CameraMountOben` positionieren und an jedem Befestigungspunkt mit einer M2×12 verschrauben.

> **Wichtig:** Das USB-Kabel der Kamera muss **zwischen den Kameraträgern 1 und 4 nach außen** geführt werden.

**Kamerawinkel wechseln:** Statt der 10°-Halterung wird `0gradHalterungESP32` oder `20gradHalterungESP32` montiert. Die Kamera bleibt dabei auf die Drehtellermitte ausgerichtet, siehe [Aufnahmegeometrie](#aufnahmegeometrie).

</td>
</tr>
</table>

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/readme/bauanleitung/schritt6_dark.jpg">
  <img src="docs/images/readme/bauanleitung/schritt6_light.jpg" width="100%" alt="Fotos zu Schritt 6 der Bauanleitung, nummeriert 6.1 bis 6.x">
</picture>
</p>

### Schritt 7 · LED-Beleuchtung und Verkabelung

**Benötigt:** Arduino UNO R4 WiFi · Steckbrett · 4 × IRF520-Treibermodul · 4 × vorbereitete AXD-1W-5V-LED · Jumper-Kabel · 8 × M3×8 · 8 × Unterlegscheibe M3 · Labornetzteil · Aufbau aus Schritt 6

1. **LEDs befestigen:** Die vier LEDs in die Halterungen der `CameraMountOben` setzen und je mit zwei M3×8 und einer Unterlegscheibe pro Schraube befestigen.
2. **Treibermodule anschließen:** Jede LED an ein eigenes IRF520-Modul anschließen. Die Module schalten die LEDs und werden über die PWM-Ausgänge des Arduino angesteuert.
3. **Arduino und Versorgung verkabeln:** Steuereingänge an `D3`, `D5`, `D6`, `D10`, Servo-Signal an `D9`. Servo und Modul-Logik aus dem 5-V-Pin des Arduino, LED-Leistung aus dem Labornetzteil, Massen verbinden. Das Steckbrett verteilt Versorgung und Masse. Belegung siehe [Verkabelung](#verkabelung).

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/readme/bauanleitung/schritt7_dark.jpg">
  <img src="docs/images/readme/bauanleitung/schritt7_light.jpg" width="100%" alt="Fotos zu Schritt 7 der Bauanleitung, nummeriert 7.1 bis 7.x">
</picture>
</p>

### Schritt 8 · Anschluss an den Mac Mini

Arduino und ESP32-S3-EYE jeweils per USB mit dem Mac Mini verbinden und das Labornetzteil auf 5 V einstellen. Der Arduino steuert Drehteller und LED-Kanäle, das ESP32-S3-EYE nimmt die Bilder auf. Die GUI koordiniert beide anhand des Aufnahmeplans und speichert Bilder und Metadaten. Der fertige Aufbau im Betrieb ist im [Überblick](#überblick) abgebildet.

---

## 4. Firmware und Installation

| Komponente | Version / Einstellung |
|---|---|
| Rechner | Mac Mini M4 (Apple Silicon) |
| Python | **3.12** mit **Pillow** und **pySerial** ([`requirements.txt`](requirements.txt)) |
| Kamera-Firmware | **ESP-IDF 5.4.4**, Ziel `esp32s3`, Komponente `espressif/esp32_s3_eye` **5.0.2** |
| Arduino-Firmware | **Arduino IDE 2.3.10** |
| Seriell | beide Controller mit **115200 Baud** konfiguriert |
| Kompatibilität | Firmwarekennung `DATASET_Y8_UXGA`, Protokollversion **10**, Datensatzschema **7** |

Firmware und Python-GUI müssen aus demselben Projektstand stammen. Die Kamera ist über die integrierte USB-Serial/JTAG-Schnittstelle angebunden, der Baudratenwert ist dort keine physikalische UART-Grenze. Für große Grauwertbilder nutzt die Firmware den gepufferten USB-Serial/JTAG-Treiber mit geprüften Datenblöcken. Visual Studio Code diente als Entwicklungsumgebung, ist für den Betrieb aber nicht nötig.

### Arduino UNO R4 WiFi

1. [Arduino IDE](https://www.arduino.cc/en/software) öffnen, Board **Arduino UNO R4 WiFi** und den richtigen USB-Port wählen.
2. [`firmware/uno_r4_controller/uno_r4_controller.ino`](firmware/uno_r4_controller/uno_r4_controller.ino) öffnen.
3. Mit **Upload** kompilieren und übertragen. Die USB-Verbindung danach bestehen lassen.

### ESP32-S3-EYE v2.2

ESP-IDF 5.4.4 muss installiert sein. In VS Code bei Bedarf über `Shift` + `Cmd` + `P` das **ESP-IDF-Terminal** öffnen, dann:

```bash
# ESP-IDF-Umgebung aktivieren (Pfad an den eigenen Rechner anpassen)
. "$HOME/.espressif/tools/activate_idf_v5.4.4.sh"

# Aus dem Projektordner 02_Datenerfassung in die Kamerafirmware wechseln
cd firmware/esp32_s3_camera

# Eventuelle fremde Target-Vorgabe aufheben
unset IDF_TARGET

# Build bereinigen, Target setzen, kompilieren
idf.py fullclean
idf.py set-target esp32s3
idf.py build

# Seriellen Anschluss ermitteln und Firmware übertragen
ls /dev/cu.*
idf.py -p /dev/cu.usbmodemXXXX flash
```

### Python-GUI unter macOS

Im Projektordner `02_Datenerfassung`:

```bash
brew install python@3.12 python-tk@3.12
chmod +x scripts/*.sh
./scripts/setup_mac.sh
./scripts/start_gui.sh
```

`setup_mac.sh` legt die virtuelle Umgebung `.venv` an, falls sie noch nicht existiert, installiert die Abhängigkeiten und prüft die Python-Dateien per `py_compile`. Für die Datenerfassung müssen beide Controller verbunden sein.

---

## 5. GUI und Aufnahmeablauf

Die GUI führt von der Verbindung der Controller bis zum vollständigen Datensatz. Bei jedem manuellen Schritt zeigt sie Bauteilkombination, Platzierung und Kameraneigung an, die automatischen Aufnahmen laufen danach mit den Dreh- und Lichtparametern aus dem Plan.

<p align="center">
  <img src="docs/images/readme/fotos/26_gui_screenshot.jpg" width="100%" alt="GUI mit Livebild, Status und Aufnahme-Timeline">
  <br><sub>Aufnahme-GUI mit Livebild, Status und Aufnahme-Timeline</sub>
</p>

1. **Controller verbinden:** Beide Geräte per USB anschließen. Auf **„Scannen“** klicken, bei **UNO R4** und **ESP32-S3** den richtigen Port wählen und **„Verbinden“** drücken. Danach erscheinen Livebild und Verbindungsstatus.
2. **Apparatur testen und fokussieren:** Das OV2640-Objektiv bei der Aufnahmeentfernung (65 mm) und repräsentativer Beleuchtung von Hand scharf stellen, sofern die Linse verstellbar ist, und danach nicht mehr verändern. Im Reiter **„Apparatur testen“** Drehteller, alle vier LEDs, die gegenüberliegenden LEDs 1/3 und das Kamerabild prüfen. Kamerawinkel und Kabellage nach der Bauanleitung kontrollieren.
3. **Datensatzordner wählen:** **„Datensatzordner wählen“** und einen leeren oder bereits von der GUI angelegten Ordner auswählen. Die GUI kopiert den Aufnahmeplan und legt Verzeichnis- und Protokollstruktur an.
4. **Kamera einregeln:** Im Reiter **„Apparatur testen“** unter der Kalibrierbeleuchtung **„Auto-Belichtung EIN“** aktivieren, die Regelung einpendeln lassen und **„Aktuelle Auto-Werte einfrieren“** drücken, dann den **„Status“** prüfen. Das fixiert die Sensorwerte, speichert aber noch keine verbindliche Konfiguration.
5. **Parameter verbindlich speichern:** **„Parameter einfrieren + Datensatz sperren“** anklicken. Die GUI prüft den manuellen Sensorzustand und schreibt Kamera- und Apparaturkonfiguration samt Planbezug nach `configuration/dataset_config.json`. Erst danach ist der Datensatz für Aufnahmen freigegeben.
6. **Aufnehmen:** **„Weiter“** wählt die nächste unvollständige Fünfergruppe. **„Gruppe vorbereiten“** fährt den Drehteller auf 0°, die GUI nennt Kameraneigung, Bauteile und Platzierung. Danach **„Gruppe aufnehmen“**. Während der fünf automatischen Aufnahmen die Objekte nicht berühren. **„Bild aufnehmen“** löst gezielt eine Einzelaufnahme aus.
7. **Kontrollieren und fortsetzen:** Die Timeline zeigt Belegungszustand, Kamerawinkel, Bauteilvariante, Gruppe, Bildstatus, Split und Beleuchtung. Über das Kontextmenü (Rechtsklick) lassen sich Bilder anzeigen, verwerfen und endgültig löschen sowie Gruppen verwerfen oder neu aufnehmen. Nach einer Unterbrechung denselben Ordner wieder öffnen und bei Bedarf **„Gespeicherte Kamera wiederherstellen“** nutzen. Fehlende Aufnahmen erkennt die GUI an den vorhandenen Dateien und Metadaten.

### Eingefrorene Kameraparameter

Für den verwendeten Datensatz wurde die Kamera **einmalig an der Aufnahmegruppe `G421`** eingeregelt: Schraube M2×12, Mutter M2 und Unterlegscheibe M2 (Zustand `S111`, Kameraneigung **0°**, Platzierung `P0`) auf dem schwarzen Drehteller. `G421` diente dabei nur als **Referenzszene**, nicht als zusätzliche Aufnahmegruppe.

Zur Einregelung waren **alle vier LEDs auf 100 % PWM** eingeschaltet (Profil `L4`). Nach **„Auto-Belichtung EIN“** und etwa **5–10 Sekunden**, bis Helligkeit und Farbwiedergabe im Livebild stabil waren, wurden die Werte mit **„Aktuelle Auto-Werte einfrieren“** übernommen. Die LEDs blieben dabei an. Danach wurden der Sensorstatus kontrolliert und die Konfiguration mit **„Parameter einfrieren + Datensatz sperren“** dem Datensatz zugeordnet. Die 5–10 Sekunden beschreiben den durchgeführten Ablauf, die Software erzwingt diese Zeit nicht.

Beim Einfrieren verwirft die Firmware zunächst 20 Frames, liest dann die Register aus und schaltet die Regelungen für Belichtung (`AEC`), Verstärkung (`AGC`) und Weißabgleich (`AWB`) ab. Die ermittelten Weißabgleich-Verstärkungen bleiben aktiv (`AWB_GAIN`). Der Status muss danach `aec=0`, `agc=0`, `awb=0`, `awb_gain=1` und `reg_manual_ok=1` melden. Belichtungs-, Verstärkungs- und RGB-Gain-Register werden bei jeder Aufnahme mit der gesperrten Konfiguration abgeglichen, bei einer Abweichung wird das Bild nicht übernommen.

> **Achtung**  
> **Kalibrierlicht ≠ Aufnahmelicht.** Die Aufnahmen nutzen die fünf Lichtprofile mit 25 % bis 100 % PWM, die Kameraautomatik wird dafür nicht erneut aktiviert. Bei der Qualitätskontrolle deshalb besonders prüfen, ob die dunkler beleuchteten Aufnahmen genug Details zeigen.

<details>
<summary><b>Manuelle Vorab-Einstellung, Konfigurationssperre, Live-Vorschau und Zeitablauf</b></summary>
<br>

**Manuelle Vorab-Einstellung:** Vor der Datensatzsperre lassen sich Belichtung (AEC), Gain, Helligkeit und Kontrast separat setzen. Regler für JPEG-Qualität oder Farbsättigung gibt es nicht, für die direkten Y-Grauwerte sind sie irrelevant. Auto-Belichtung und Register-Freeze bleiben erhalten, einschließlich der konstant gehaltenen RGB-Weißabgleich-Gains. Jede neue Kalibrierung braucht einen neuen, ungesperrten Datensatz oder einen noch nicht begonnenen Aufnahmelauf.

**Konfigurationssperre:** Nach erfolgreichem „Parameter einfrieren + Datensatz sperren“ sind die Auto- und manuellen Kameraregler für diesen Datensatz dauerhaft deaktiviert, auch wenn noch kein Bild gespeichert wurde. Die gespeicherte Konfiguration kann nur unverändert wiederhergestellt und kontrolliert werden. Für eine neue Kalibrierung ist ein anderer, ungesperrter Datensatzordner nötig.

**Live-Vorschau:** Während einer Fünfergruppe pausiert die Vorschau. Der Sensor bleibt für Vorschau und Aufnahme im **UXGA-Modus (1600 × 1200)**. Nur für die Vorschau bildet der ESP32-S3 aus jedem Grauframe durch 4 × 4-Mittelung ein 400 × 300-Bild. Wählbar sind **„8 Bit · 96×96“** (aus der Vorschau abgeleitet) und **„Sensor-Graubild · Vorschau“**. Beide dienen nur der Kontrolle, die 96 × 96-Vorschau ist wegen der 4 × 4-Mittelung nicht pixelgleich mit der gespeicherten Lanczos-Ausgabe. **Datensatzbilder entstehen immer aus vollständigen 1600 × 1200-Y-Frames.** Gespeicherte Bilder lassen sich als Original-Y-PNG, Grauwert-Master, 8-Bit-Master und 4-Bit-Varianten mit und ohne Fehlerdiffusion ansehen.

**Zeitablauf je Bild:** LEDs aus, Drehteller auf den Zielwinkel (25 °/s mit weichem Anfahren und Abbremsen, danach 350 ms Haltezeit in der Firmware). Nach **0,60 s** Wartezeit wird das Lichtprofil geschaltet, **1,00 s** später beginnt die Aufnahme: Die Kamera verwirft zwei Frames und liest einen neuen Y-Frame. Die LEDs bleiben bis zum vollständigen Einlesen an und gehen nach `FRAME_BEGIN`, also **vor der Base64-Übertragung**, aus. Vor und während der Aufnahme werden Kamera- und Apparaturparameter sowie der Plan geprüft. Bei vorübergehenden Kamerafehlern (`CAPTURE_SETTLE_FRAME`, `CAPTURE_FRAME_FAILED`) erfolgt genau ein Wiederholungsversuch, jede andere Abweichung bricht ab, ohne das Bild zu speichern.

</details>

---

## 6. Bilderzeugung und Ausgabedatensatz

### Direkte Gewinnung des Y-Kanals

Für jede abgearbeitete Planzeile wird **genau ein Kamerabild** erfasst. Der OV2640 läuft über den Espressif-Kameratreiber im Modus `PIXFORMAT_GRAYSCALE` mit **1600 × 1200 Pixeln (UXGA)**. Dabei nutzt er einen YUV422-Ausgabepfad, der Treiber liefert daraus den **Y′-Kanal (Luma) mit 8 Bit pro Pixel**. U/V werden nicht gespeichert, es entsteht **kein JPEG** und auf dem Mac wird **nicht aus RGB umgerechnet**.

Der Y′-Kanal stammt aus der internen Signalverarbeitung der Kamera. Er ist **kein unverarbeitetes Bayer-/RAW-Signal und keine linear-physikalische Leuchtdichtemessung**. Relevant bleiben Belichtung (AEC), Analogverstärkung (AGC), digitale Helligkeit, Kontrast und die internen Weißabgleich-Verstärkungen. Diese Werte werden an `G421` eingeregelt, fixiert und vor und nach jeder Aufnahme geprüft.

Die **1.920.000 Y-Bytes** einer Aufnahme gehen mit Längenangabe und FNV-1a-Prüfsumme in **nummerierten Base64-Blöcken** (`Y8_CHUNK`, je höchstens 768 Byte) über USB-Serial/JTAG an den Mac. Die GUI prüft Reihenfolge und Länge jedes Blocks, das vollständige Bild und die Prüfsumme. Fehlende oder abweichende Frames werden nicht übernommen. Das gespeicherte 1600 × 1200-PNG ist **verlustfrei gegenüber dem empfangenen Y-Puffer**.

<p align="center">
  <img src="docs/images/03_grauwert_pipeline.svg" width="100%" alt="Signalfluss der Y-Grauwertverarbeitung vom OV2640 bis zu den gepaarten Grauwertdarstellungen">
  <br><sub>Verarbeitungskette vom OV2640-YUV422-Ausgang über den Y-Kanal zu den gepaarten Grauwertdarstellungen</sub>
</p>

### Reproduzierbare Ableitungen

Aus jedem empfangenen Y-Frame entstehen **ohne weitere Aufnahme**:

1. **Sensor-Y-Frame** 1600 × 1200, 8 Bit, verlustfrei als PNG → `dataset_camera_gray/`
2. **Grauwert-Master:** mittiger Ausschnitt 1200 × 1200 → `dataset_gray_master/`
3. **8-Bit-Master:** Lanczos-Verkleinerung auf 96 × 96 → `dataset_8bit_master/`
4. **4 Bit R** ohne und **mit Floyd–Steinberg-Fehlerdiffusion**, jeweils als PNG mit 16 Stufen und als bitgepackte `.bin` → `dataset_4bit/`, `dataset_4bit_dithered/`

```text
q4(x)       = (15*x + 127) // 255  # ganzzahlige Rundung, Code 0…15
x_hat4(x)   = 17*q4(x)             # Graustufen 0, 17, …, 255
```

Die 4-Bit-PNGs nutzen technisch einen 8-Bit-Container, enthalten aber nur die 16 zulässigen Werte. Die echten 4-Bit-Codes liegen in `.bin`-Dateien mit zwei Pixeln pro Byte (erster Code in den oberen, zweiter in den unteren vier Bits): **4.608 Byte** pro 96 × 96-Bild statt **9.216 Byte** bei 8 Bit. Floyd–Steinberg verteilt den Quantisierungsfehler deterministisch mit 7/16, 3/16, 5/16 und 1/16 auf die Nachbarpixel. Diese Darstellung wird mitgespeichert, ist aber **keine zusätzliche Versuchsdimension** der Hauptuntersuchung.

> **Hinweis**  
> Die Datenerfassung erzeugt nur die gerundete 4-Bit-Variante (`4bit_round` in der Modellentwicklung). Die Variante mit Bitabschneiden (`4bit_cut`, `q = x >> 4`) und die 128 × 128-Bilder leitet die [Modellentwicklung](../03_Modellentwicklung/README.md) später aus den hier gespeicherten Mastern ab.

### Ordnerstruktur eines Datensatzes

```text
DATENSATZ/
├── capture_plan.csv
├── verification_24.csv
├── Aufnahmeplan_2400_LED_explizit_Verifikation24.xlsx
├── capture_log.csv
├── image_metadata.csv
├── configuration/dataset_config.json
├── dataset_camera_gray/              # 1600×1200 · Y-Kanal · 8 Bit · PNG
│   ├── training/  validation/  test/
│   ├── verification/
│   └── rejected/
├── dataset_gray_master/              # mittiger Ausschnitt · 1200×1200 · PNG
│   ├── training/  validation/  test/
│   ├── verification/
│   └── rejected/
├── dataset_8bit_master/              # 96×96 · 8 Bit · PNG
│   ├── training/  validation/  test/
│   ├── verification/
│   └── rejected/
├── dataset_4bit/                     # 96×96 · 16 Graustufen · PNG
│   ├── training/  validation/  test/
│   ├── verification/  rejected/
│   └── packed/                       # bitgepackte .bin-Dateien
│       ├── training/  validation/  test/
│       └── verification/  rejected/
└── dataset_4bit_dithered/            # Floyd–Steinberg · 16 Graustufen
    ├── training/  validation/  test/
    ├── verification/  rejected/
    └── packed/
        ├── training/  validation/  test/
        └── verification/  rejected/
```

| Datei | Inhalt |
|---|---|
| `capture_log.csv` | Aufnahme- und Fehlerereignisse |
| `image_metadata.csv` | u. a. Zeitpunkt, Gruppe, Split, Prüfstatus, Y-Auflösung, eingefrorene Kamerakonfiguration |
| `configuration/dataset_config.json` | Kamera- und Apparaturparameter, Register-Snapshots, Fingerabdruck des Aufnahmeplans |

Alle Varianten einer Aufnahme tragen den Dateinamen aus `capture_plan.csv`, gepackte Dateien dieselbe Stammbezeichnung mit `.bin`. Beim Wiederöffnen zählen nur erfolgreich protokollierte Aufnahmen, fehlende Ableitungen werden **aus dem archivierten Original-Y-PNG** neu erzeugt. Die Modellentwicklung liest später vor allem `dataset_8bit_master/`, `dataset_4bit/` und `dataset_gray_master/`. Wegen des fest definierten Formats und Konfigurationsschemas darf ein Datensatz nur in einem neuen oder bereits passend konfigurierten Ordner erfasst werden.

<details>
<summary><b>Inbetriebnahmeprüfung, Übertragungsgeschwindigkeit und Betriebsgrenzen</b></summary>
<br>

**Inbetriebnahmeprüfung vor der Datensatzaufzeichnung:** Nach dem Flashen muss `PROTOCOL` `version=10`, `pixel_format=GRAYSCALE`, `pixel_source=OV2640_YUV422_Y`, `preview=400x300` und `capture=1600x1200` melden. `STATUS` muss `pixfmt=GRAYSCALE` aus dem aktiven Kameramodus ausgeben. Bei eingeschalteten LEDs `AUTO_ON` ausführen und die automatische Anpassung im Grauwertbild prüfen, danach `FREEZE_NOW` und den Status `aec=0 agc=0 awb=0 awb_gain=1 reg_manual_ok=1` kontrollieren. Manuelle Belichtung, Gain, Helligkeit und Kontrast nur **vor** der Datensatzsperre testen. Ein Probedatensatz muss mit vollständiger Fünfergruppe aufgezeichnet, neu geöffnet und mit „Gespeicherte Kamera wiederherstellen“ auf Registergleichheit geprüft werden. Nach jedem Kameraneustart dürfen vor dem Wiederherstellen keine Datensatzbilder übernommen werden.

**Übertragungsgeschwindigkeit:** Ein UXGA-Y-Frame hat 1.920.000 Byte, Base64-codiert 2.560.000 Zeichen plus Zeilenumbrüche. Bei echter UART-Übertragung wären `115200` Baud ein erheblicher Engpass, die USB-Serial/JTAG-Konsole ist davon technisch zu unterscheiden. Für die Planung die in der GUI angezeigte Übertragungszeit realer Aufnahmen über mehrere Lichtprofile und Gruppen messen und dokumentieren, statt aus der Baudrate zu schließen.

**Technische Betriebsgrenze:** Der unkomprimierte UXGA-Grauwertpfad belastet Speicherbus und USB-Übertragung deutlich stärker als JPEG. Die Espressif-Dokumentation warnt bei hohen Auflösungen in unkomprimierten Formaten vor ausgelassenen Bilddaten. Vor der vollständigen Aufzeichnung deshalb reale Aufnahmen in allen relevanten Licht- und Kamerakonfigurationen auf vollständige Bildzeilen, unveränderte Register, stabile Übertragung und reproduzierbare Schärfe prüfen. Bei wiederholten Übertragungs- oder Kamerafehlern den Datensatzlauf nicht fortsetzen.

</details>

---

## 7. Projektdateien und Quellen

```text
02_Datenerfassung/
├── app.py                  # GUI und Aufnahmeablauf
├── controllers.py          # serielle Steuerung von UNO R4 und ESP32-S3
├── protocol.py             # Aufnahmeplan, Datensatzsperre, Metadaten
├── imaging.py              # Bildableitungen (Ausschnitt, Lanczos, 4 Bit, Fehlerdiffusion, Packen)
├── requirements.txt
├── config/                 # capture_plan.csv, verification_24.csv, Excel-Aufnahmeplan
├── firmware/
│   ├── esp32_s3_camera/    # ESP-IDF-Projekt, Firmware DATASET_Y8_UXGA
│   └── uno_r4_controller/  # Arduino-Sketch für Drehteller und LEDs
├── hardware/
│   ├── step/               # STEP-Dateien der Druckteile
│   └── fusion360/          # Fusion-360-Archiv der Apparatur
├── scripts/                # setup_mac.sh, start_gui.sh
└── docs/
    ├── 3d/                 # STL-Vorschau für den GitHub-3D-Viewer
    └── images/             # Originalfotos und Beispielaufnahmen in voller Auflösung
        └── readme/         # README-Grafiken: Animationen, CAD-Ansichten, verkleinerte Fotos
```

Für die Kamera ist die Kombination aus **Firmware `DATASET_Y8_UXGA`**, **Protokoll 10** und **Datensatzschema 7** verbindlich. Die GUI prüft bei jeder Aufnahme Kameramodus, eingefrorene Sensorparameter, Licht- und Drehtellerzustand, Datenlänge und Prüfsumme. Ein Bild gilt erst als abgeschlossen, wenn alle Darstellungen geschrieben sind und der Metadateneintrag existiert.

**Teilequellen:** [IRF520-Treibermodul](https://www.amazon.de/dp/B0DGCZ6C3H) · [AXD-1W-5V-LED](https://www.amazon.de/dp/B0GPVT222Y) · [Vorlage des ESP32-S3-EYE-Gehäuses auf Printables](https://www.printables.com/model/933484-esp32-s3-eye-camera-cover-mount/files)

## 8. Drittanbieter-Code

| Komponente | Verwendung | Lizenz |
|---|---|---|
| [Pillow](https://python-pillow.org/) | Bildbibliothek der GUI: Lanczos-Verkleinerung (`Image.Resampling.LANCZOS`) und PNG-Dateien in [`imaging.py`](imaging.py), eingebunden über [`requirements.txt`](requirements.txt) | MIT-CMU, siehe [`LICENSES/LICENSE-Pillow-11.3.0.txt`](../LICENSES/LICENSE-Pillow-11.3.0.txt) |
| ESP-IDF-Komponenten | Board-Unterstützung für den ESP32-S3-EYE (`espressif/esp32_s3_eye`) und Kameratreiber, bezogen über die ESP-IDF-Komponentenverwaltung nach `firmware/esp32_s3_camera/managed_components/` | jeweils eigene Lizenz im Komponentenordner |

Pillow wird hier unverändert als Bibliothek genutzt. Die Lanczos-Verkleinerung auf dem Mikrocontroller in [`05_Mikrocontroller_Stabilitaetstest`](../05_Mikrocontroller_Stabilitaetstest/README.md#8-drittanbieter-code) ist dagegen aus Pillow übernommener und angepasster Code. Ihr Ergebnis wird vor jedem Dauertest bitgleich mit Pillow verglichen.

<sub>Dieses README dokumentiert Technik und Nachbau der Datenerfassung. Die Begründung des Versuchsdesigns, die finale Datenaufteilung und die Auswertung behandeln die Bachelorarbeit und [`03_Modellentwicklung`](../03_Modellentwicklung/README.md).</sub>

---

## Mehr zum Projekt

Einen Überblick über die gesamte Arbeit gibt das [Haupt-README](../README.md). Eine grafisch aufbereitete Fassung und weitere Projekte gibt es auf [**olli-br.de**](http://olli-br.de).

<p align="center"><sub>© 2026 Oliver Braun · <a href="https://github.com/olli-br">github.com/olli-br</a> · <a href="http://olli-br.de">olli-br.de</a></sub></p>
