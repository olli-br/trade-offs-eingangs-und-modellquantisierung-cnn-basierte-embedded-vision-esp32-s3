# Ergebnisse der Auswertung

<!-- AUSWERTUNG_VERSION: BA_ERGEBNISSE -->

Werte, Tabellen und Abbildungen aus Datensatz, Modellentwicklung, Mikrocontroller-Messungen und Kamera-Dauertest, gegliedert wie die Arbeit. Der Ordner zeigt die Ergebnisse, die Deutung steht in der Arbeit.

Abschnitte, Abbildungen und Tabellen tragen dieselben Nummern wie in der Arbeit. Eindeutig zuordnen lassen sie sich außerdem über ihre Kennung (Dateiname) und ihr LaTeX-Label, das in der Arbeit gleich ist.

**Alle Abbildungen und Tabellen als PDF:** [`Vorschau_Abbildungen_und_Tabellen.pdf`](1_LaTeX_fuer_die_Arbeit/Vorschau_Abbildungen_und_Tabellen.pdf)

[Ziele und Forschungsfragen](#ziele-und-forschungsfragen) · [Kapitel 3 – Methodik](#kapitel-3--methodik) · [Kapitel 4 – Ergebnisse](#kapitel-4--ergebnisse) · [Anhang A – Aufnahmeapparatur, Datenerfassung und digitale Forschungsartefakte](#anhang-a--aufnahmeapparatur-datenerfassung-und-digitale-forschungsartefakte) · [Anhang B – Pilotstudie, Exportprüfung und Auswahlregeln](#anhang-b--pilotstudie-exportprüfung-und-auswahlregeln) · [Anhang C – Ergänzende Ergebnisse](#anhang-c--ergänzende-ergebnisse) · [Weitere Auswertungen](#weitere-auswertungen) · [Rohdaten](#rohdaten) · [Prüfprotokoll](#prüfprotokoll) · [Festlegungen](#festlegungen)

## Ziele und Forschungsfragen

| Ziel | Inhalt | Forschungsfrage | Ergebnisse in Abschnitt |
|---|---|---|---|
| Z1 | Kontrollierte Datenerhebung und Datenvorverarbeitung | Grundlage für FF1 und FF2 | [4.1](#41-datensatzerfassung-und-technische-datenprüfung), [4.2](#42-kennlinien-und-wertebereich-der-4-bit-quantisierung) |
| Z2 | Einfluss der Bildquelle (Bittiefe und 4-Bit-Kennlinie) | FF1 | [4.3](#43-modellentwicklung-und-klassifikationsgüte), [4.4](#44-einfluss-von-eingangs--und-modellquantisierung) |
| Z3 | Einfluss der Modellquantisierung | FF1 | [4.3](#43-modellentwicklung-und-klassifikationsgüte), [4.4](#44-einfluss-von-eingangs--und-modellquantisierung) |
| Z4 | Wechselwirkung beider Quantisierungsebenen | FF1 | [4.4](#44-einfluss-von-eingangs--und-modellquantisierung) |
| Z5 | Empfindlichkeit gegenüber einem Wechsel der Bildquelle | FF2 | [4.5](#45-betrieb-mit-geänderter-bildquelle) |
| Z6 | Ressourcenbedarf und Ausführungszeit | FF1 | [4.6](#46-embedded-inferenz-und-laufzeitmessungen), [4.7](#47-speicherbedarf-und-systemvergleich), [4.8.4](#484-dauertests) |
| Z7 | Gemeinsame Bewertung der Trade-offs | FF1 | [4.7](#47-speicherbedarf-und-systemvergleich) |
| Zusatz | Zusatzversuche ohne eigenes Ziel | ergänzend | [4.8](#48-ergänzende-untersuchungen), [4.8.1](#481-höhere-bildauflösung), [4.8.2](#482-fehlerdiffusion-vor-der-4-bit-quantisierung), [4.8.3](#483-tensor-arena-im-internen-sram) |

Kennzahlen je Ziel und Forschungsfrage mit Verweis auf die zugehörige Abbildung oder Tabelle: [`Kennzahlen_je_Ziel_und_Forschungsfrage.xlsx`](Kennzahlen_je_Ziel_und_Forschungsfrage.xlsx) bzw. [`Kennzahlen_je_Ziel_und_Forschungsfrage.csv`](Kennzahlen_je_Ziel_und_Forschungsfrage.csv). Ob für jedes Ziel alle nötigen Größen vorliegen, prüft die Auswertung bei jedem Lauf ([Prüfprotokoll](#prüfprotokoll), [`Abdeckung_Ziele_und_Forschungsfragen.csv`](6_Pruefprotokoll/Abdeckung_Ziele_und_Forschungsfragen.csv)).

## Kapitel 3 – Methodik

### 3.3 Modellentwicklung und Modellquantisierung

<sub>Z2 bis Z5</sub>

**Tabelle 3.2** In der Pilotstudie festgelegter Trainingsplan <sub>(`Tabelle_03_01_trainingsplan`)</sub>

![In der Pilotstudie festgelegter Trainingsplan](3_Abbildungen_und_Tabellen_als_Bild/Tabelle_03_01_trainingsplan.png)

<sub>[LaTeX](1_LaTeX_fuer_die_Arbeit/03_Tabellen/03_Methodik/03_01_tab_trainingsplan.tex) · [Daten](2_Daten_zu_Abbildungen_und_Tabellen/Tabelle_03_01_trainingsplan.csv) · [PDF](3_Abbildungen_und_Tabellen_als_Bild/Tabelle_03_01_trainingsplan.pdf)</sub>

### 3.4 Embedded-Deployment und Inferenzmessungen

<sub>Z6</sub>

**Tabelle 3.3** Messbedingungen auf dem ESP32-S3 <sub>(`Tabelle_03_02_messbedingungen`)</sub>

![Messbedingungen auf dem ESP32-S3](3_Abbildungen_und_Tabellen_als_Bild/Tabelle_03_02_messbedingungen.png)

<sub>[LaTeX](1_LaTeX_fuer_die_Arbeit/03_Tabellen/03_Methodik/03_02_tab_messbedingungen.tex) · [Daten](2_Daten_zu_Abbildungen_und_Tabellen/Tabelle_03_02_messbedingungen.csv) · [PDF](3_Abbildungen_und_Tabellen_als_Bild/Tabelle_03_02_messbedingungen.pdf)</sub>

## Kapitel 4 – Ergebnisse

### 4.1 Datensatzerfassung und technische Datenprüfung

<sub>Z1</sub>

**Tabelle 4.1** Aufteilung des Datensatzes <sub>(`Tabelle_04_01_datensatz`)</sub>

![Aufteilung des Datensatzes](3_Abbildungen_und_Tabellen_als_Bild/Tabelle_04_01_datensatz.png)

<sub>[LaTeX](1_LaTeX_fuer_die_Arbeit/03_Tabellen/04_Ergebnisse/04_01_tab_datensatz.tex) · [Daten](2_Daten_zu_Abbildungen_und_Tabellen/Tabelle_04_01_datensatz.csv) · [PDF](3_Abbildungen_und_Tabellen_als_Bild/Tabelle_04_01_datensatz.pdf)</sub>

### 4.2 Kennlinien und Wertebereich der 4-Bit-Quantisierung

<sub>Z1 (Vorversuch)</sub>

**Tabelle 4.2** Kennlinien und Wertebereiche der 4-Bit-Quantisierung <sub>(`Tabelle_04_02_perzentil`)</sub>

![Kennlinien und Wertebereiche der 4-Bit-Quantisierung](3_Abbildungen_und_Tabellen_als_Bild/Tabelle_04_02_perzentil.png)

<sub>[LaTeX](1_LaTeX_fuer_die_Arbeit/03_Tabellen/04_Ergebnisse/04_02_tab_perzentil.tex) · [Daten](2_Daten_zu_Abbildungen_und_Tabellen/Tabelle_04_02_perzentil.csv) · [PDF](3_Abbildungen_und_Tabellen_als_Bild/Tabelle_04_02_perzentil.pdf)</sub>

### 4.3 Modellentwicklung und Klassifikationsgüte

<sub>Z2, Z3</sub>

**Abbildung 4.1** Klassifikationsgüte der neun Hauptkonfigurationen <sub>(`Abbildung_04_01_Klassifikationsguete`)</sub>

![Klassifikationsgüte der neun Hauptkonfigurationen](3_Abbildungen_und_Tabellen_als_Bild/Abbildung_04_01_Klassifikationsguete.png)

<sub>[LaTeX](1_LaTeX_fuer_die_Arbeit/02_Abbildungen/04_Ergebnisse/04_01_Klassifikationsguete.tex) · [Daten](2_Daten_zu_Abbildungen_und_Tabellen/Abbildung_04_01_Klassifikationsguete.csv) · [PDF](3_Abbildungen_und_Tabellen_als_Bild/Abbildung_04_01_Klassifikationsguete.pdf)</sub>

**Tabelle 4.3** Testgüte der neun Hauptkonfigurationen <sub>(`Tabelle_04_03_testguete`)</sub>

![Testgüte der neun Hauptkonfigurationen](3_Abbildungen_und_Tabellen_als_Bild/Tabelle_04_03_testguete.png)

<sub>[LaTeX](1_LaTeX_fuer_die_Arbeit/03_Tabellen/04_Ergebnisse/04_03_tab_testguete.tex) · [Daten](2_Daten_zu_Abbildungen_und_Tabellen/Tabelle_04_03_testguete.csv) · [PDF](3_Abbildungen_und_Tabellen_als_Bild/Tabelle_04_03_testguete.pdf)</sub>

**Tabelle 4.4** Exact-Match-Rate je Nenngröße <sub>(`Tabelle_04_04_nenngroesse`)</sub>

![Exact-Match-Rate je Nenngröße](3_Abbildungen_und_Tabellen_als_Bild/Tabelle_04_04_nenngroesse.png)

<sub>[LaTeX](1_LaTeX_fuer_die_Arbeit/03_Tabellen/04_Ergebnisse/04_04_tab_nenngroesse.tex) · [Daten](2_Daten_zu_Abbildungen_und_Tabellen/Tabelle_04_04_nenngroesse.csv) · [PDF](3_Abbildungen_und_Tabellen_als_Bild/Tabelle_04_04_nenngroesse.pdf)</sub>

### 4.4 Einfluss von Eingangs- und Modellquantisierung

<sub>Z2 bis Z4 (FF1)</sub>

**Abbildung 4.2** Gepaarte Effekte der Eingangs- und Modellquantisierung auf den Makro-F1-Wert <sub>(`Abbildung_04_02_Quantisierungseffekte`)</sub>

![Gepaarte Effekte der Eingangs- und Modellquantisierung auf den Makro-F1-Wert](3_Abbildungen_und_Tabellen_als_Bild/Abbildung_04_02_Quantisierungseffekte.png)

<sub>[LaTeX](1_LaTeX_fuer_die_Arbeit/02_Abbildungen/04_Ergebnisse/04_02_Quantisierungseffekte.tex) · [Daten](2_Daten_zu_Abbildungen_und_Tabellen/Abbildung_04_02_Quantisierungseffekte.csv) · [PDF](3_Abbildungen_und_Tabellen_als_Bild/Abbildung_04_02_Quantisierungseffekte.pdf)</sub>

**Tabelle 4.5** Gepaarte Effekte der Eingangs- und Modellquantisierung <sub>(`Tabelle_04_05_kontraste`)</sub>

![Gepaarte Effekte der Eingangs- und Modellquantisierung](3_Abbildungen_und_Tabellen_als_Bild/Tabelle_04_05_kontraste.png)

<sub>[LaTeX](1_LaTeX_fuer_die_Arbeit/03_Tabellen/04_Ergebnisse/04_05_tab_kontraste.tex) · [Daten](2_Daten_zu_Abbildungen_und_Tabellen/Tabelle_04_05_kontraste.csv) · [PDF](3_Abbildungen_und_Tabellen_als_Bild/Tabelle_04_05_kontraste.pdf)</sub>

### 4.5 Betrieb mit geänderter Bildquelle

<sub>Z5 (FF2)</sub>

**Abbildung 4.3** Klassifikationsgüte bei geänderter Bildquelle <sub>(`Abbildung_04_03_Kreuzbetrieb`)</sub>

![Klassifikationsgüte bei geänderter Bildquelle](3_Abbildungen_und_Tabellen_als_Bild/Abbildung_04_03_Kreuzbetrieb.png)

<sub>[LaTeX](1_LaTeX_fuer_die_Arbeit/02_Abbildungen/04_Ergebnisse/04_03_Kreuzbetrieb.tex) · [Daten](2_Daten_zu_Abbildungen_und_Tabellen/Abbildung_04_03_Kreuzbetrieb.csv) · [PDF](3_Abbildungen_und_Tabellen_als_Bild/Abbildung_04_03_Kreuzbetrieb.pdf)</sub>

**Tabelle 4.6** Änderung der Klassifikationsgüte bei geänderter Bildquelle <sub>(`Tabelle_04_06_kreuzbetrieb`)</sub>

![Änderung der Klassifikationsgüte bei geänderter Bildquelle](3_Abbildungen_und_Tabellen_als_Bild/Tabelle_04_06_kreuzbetrieb.png)

<sub>[LaTeX](1_LaTeX_fuer_die_Arbeit/03_Tabellen/04_Ergebnisse/04_06_tab_kreuzbetrieb.tex) · [Daten](2_Daten_zu_Abbildungen_und_Tabellen/Tabelle_04_06_kreuzbetrieb.csv) · [PDF](3_Abbildungen_und_Tabellen_als_Bild/Tabelle_04_06_kreuzbetrieb.pdf)</sub>

### 4.6 Embedded-Inferenz und Laufzeitmessungen

<sub>Z6</sub>

**Abbildung 4.4** Eingabebereitstellung und Gesamtverarbeitungszeit auf dem ESP32-S3 <sub>(`Abbildung_04_04_Laufzeit`)</sub>

![Eingabebereitstellung und Gesamtverarbeitungszeit auf dem ESP32-S3](3_Abbildungen_und_Tabellen_als_Bild/Abbildung_04_04_Laufzeit.png)

<sub>[LaTeX](1_LaTeX_fuer_die_Arbeit/02_Abbildungen/04_Ergebnisse/04_04_Laufzeit.tex) · [Daten](2_Daten_zu_Abbildungen_und_Tabellen/Abbildung_04_04_Laufzeit.csv) · [PDF](3_Abbildungen_und_Tabellen_als_Bild/Abbildung_04_04_Laufzeit.pdf)</sub>

**Tabelle 4.7** Laufzeiten der neun Hauptkonfigurationen auf dem ESP32-S3 <sub>(`Tabelle_04_07_laufzeit`)</sub>

![Laufzeiten der neun Hauptkonfigurationen auf dem ESP32-S3](3_Abbildungen_und_Tabellen_als_Bild/Tabelle_04_07_laufzeit.png)

<sub>[LaTeX](1_LaTeX_fuer_die_Arbeit/03_Tabellen/04_Ergebnisse/04_07_tab_laufzeit.tex) · [Daten](2_Daten_zu_Abbildungen_und_Tabellen/Tabelle_04_07_laufzeit.csv) · [PDF](3_Abbildungen_und_Tabellen_als_Bild/Tabelle_04_07_laufzeit.pdf)</sub>

**Tabelle 4.8** Rechenzeit der Grauwertquantisierung auf dem ESP32-S3 <sub>(`Tabelle_04_08_rechenzeit_quantisierung`)</sub>

![Rechenzeit der Grauwertquantisierung auf dem ESP32-S3](3_Abbildungen_und_Tabellen_als_Bild/Tabelle_04_08_rechenzeit_quantisierung.png)

<sub>[LaTeX](1_LaTeX_fuer_die_Arbeit/03_Tabellen/04_Ergebnisse/04_08_tab_rechenzeit_quantisierung.tex) · [Daten](2_Daten_zu_Abbildungen_und_Tabellen/Tabelle_04_08_rechenzeit_quantisierung.csv) · [PDF](3_Abbildungen_und_Tabellen_als_Bild/Tabelle_04_08_rechenzeit_quantisierung.pdf)</sub>

### 4.7 Speicherbedarf und Systemvergleich

<sub>Z6, Z7</sub>

**Tabelle 4.9** Speicherbedarf der neun Hauptkonfigurationen auf dem ESP32-S3 <sub>(`Tabelle_04_09_speicher`)</sub>

![Speicherbedarf der neun Hauptkonfigurationen auf dem ESP32-S3](3_Abbildungen_und_Tabellen_als_Bild/Tabelle_04_09_speicher.png)

<sub>[LaTeX](1_LaTeX_fuer_die_Arbeit/03_Tabellen/04_Ergebnisse/04_09_tab_speicher.tex) · [Daten](2_Daten_zu_Abbildungen_und_Tabellen/Tabelle_04_09_speicher.csv) · [PDF](3_Abbildungen_und_Tabellen_als_Bild/Tabelle_04_09_speicher.pdf)</sub>

**Tabelle 4.10** Gemeinsame Bewertung der Konfigurationen nach Z7 <sub>(`Tabelle_04_10_systemvergleich`)</sub>

![Gemeinsame Bewertung der Konfigurationen nach Z7](3_Abbildungen_und_Tabellen_als_Bild/Tabelle_04_10_systemvergleich.png)

<sub>[LaTeX](1_LaTeX_fuer_die_Arbeit/03_Tabellen/04_Ergebnisse/04_10_tab_systemvergleich.tex) · [Daten](2_Daten_zu_Abbildungen_und_Tabellen/Tabelle_04_10_systemvergleich.csv) · [PDF](3_Abbildungen_und_Tabellen_als_Bild/Tabelle_04_10_systemvergleich.pdf)</sub>

### 4.8 Ergänzende Untersuchungen

<sub>Zusatzversuche</sub>

#### 4.8.1 Höhere Bildauflösung

**Tabelle 4.11** Klassifikationsgüte bei 128×128 gegenüber 96×96 Pixeln <sub>(`Tabelle_04_11_aufloesung_guete`)</sub>

![Klassifikationsgüte bei 128×128 gegenüber 96×96 Pixeln](3_Abbildungen_und_Tabellen_als_Bild/Tabelle_04_11_aufloesung_guete.png)

<sub>[LaTeX](1_LaTeX_fuer_die_Arbeit/03_Tabellen/04_Ergebnisse/04_11_tab_aufloesung_guete.tex) · [Daten](2_Daten_zu_Abbildungen_und_Tabellen/Tabelle_04_11_aufloesung_guete.csv) · [PDF](3_Abbildungen_und_Tabellen_als_Bild/Tabelle_04_11_aufloesung_guete.pdf)</sub>

<sub>Siehe Tabelle C.12 im Anhang.</sub>

#### 4.8.2 Fehlerdiffusion vor der 4-Bit-Quantisierung

**Tabelle 4.12** Einfluss der Fehlerdiffusion bei 4-Bit-Bildquellen <sub>(`Tabelle_04_13_fehlerdiffusion`)</sub>

![Einfluss der Fehlerdiffusion bei 4-Bit-Bildquellen](3_Abbildungen_und_Tabellen_als_Bild/Tabelle_04_13_fehlerdiffusion.png)

<sub>[LaTeX](1_LaTeX_fuer_die_Arbeit/03_Tabellen/04_Ergebnisse/04_13_tab_fehlerdiffusion.tex) · [Daten](2_Daten_zu_Abbildungen_und_Tabellen/Tabelle_04_13_fehlerdiffusion.csv) · [PDF](3_Abbildungen_und_Tabellen_als_Bild/Tabelle_04_13_fehlerdiffusion.pdf)</sub>

#### 4.8.3 Tensor-Arena im internen SRAM

<sub>Siehe Tabelle C.13 im Anhang.</sub>

#### 4.8.4 Dauertests

<sub>Z6</sub>

**Tabelle 4.13** Ergebnisse der Dauertests <sub>(`Tabelle_04_15_dauertests`)</sub>

![Ergebnisse der Dauertests](3_Abbildungen_und_Tabellen_als_Bild/Tabelle_04_15_dauertests.png)

<sub>[LaTeX](1_LaTeX_fuer_die_Arbeit/03_Tabellen/04_Ergebnisse/04_15_tab_dauertests.tex) · [Daten](2_Daten_zu_Abbildungen_und_Tabellen/Tabelle_04_15_dauertests.csv) · [PDF](3_Abbildungen_und_Tabellen_als_Bild/Tabelle_04_15_dauertests.pdf)</sub>

<sub>Siehe Tabelle C.14 im Anhang.</sub>

**Abbildung 4.5** Zeitanteile eines Zyklus im Kamera-Dauertest <sub>(`Abbildung_04_06_Kamera_Zeitanteile`)</sub>

![Zeitanteile eines Zyklus im Kamera-Dauertest](3_Abbildungen_und_Tabellen_als_Bild/Abbildung_04_06_Kamera_Zeitanteile.png)

<sub>[LaTeX](1_LaTeX_fuer_die_Arbeit/02_Abbildungen/04_Ergebnisse/04_06_Kamera_Zeitanteile.tex) · [Daten](2_Daten_zu_Abbildungen_und_Tabellen/Abbildung_04_06_Kamera_Zeitanteile.csv) · [PDF](3_Abbildungen_und_Tabellen_als_Bild/Abbildung_04_06_Kamera_Zeitanteile.pdf)</sub>

**Abbildung 4.6** Bildkette im Kamera-Dauertest <sub>(`Abbildung_04_07_Kamera_Bildkette`)</sub>

![Bildkette im Kamera-Dauertest](3_Abbildungen_und_Tabellen_als_Bild/Abbildung_04_07_Kamera_Bildkette.png)

<sub>[LaTeX](1_LaTeX_fuer_die_Arbeit/02_Abbildungen/04_Ergebnisse/04_07_Kamera_Bildkette.tex) · [Daten](2_Daten_zu_Abbildungen_und_Tabellen/Abbildung_04_07_Kamera_Bildkette.csv) · [PDF](3_Abbildungen_und_Tabellen_als_Bild/Abbildung_04_07_Kamera_Bildkette.pdf)</sub>

**Tabelle 4.14** Entscheidungen im Kamera-Dauertest in Haupt- und Wiederholungsläufen <sub>(`Tabelle_04_17_kameratest_entscheidungen`)</sub>

![Entscheidungen im Kamera-Dauertest in Haupt- und Wiederholungsläufen](3_Abbildungen_und_Tabellen_als_Bild/Tabelle_04_17_kameratest_entscheidungen.png)

<sub>[LaTeX](1_LaTeX_fuer_die_Arbeit/03_Tabellen/04_Ergebnisse/04_17_tab_kameratest_entscheidungen.tex) · [Daten](2_Daten_zu_Abbildungen_und_Tabellen/Tabelle_04_17_kameratest_entscheidungen.csv) · [PDF](3_Abbildungen_und_Tabellen_als_Bild/Tabelle_04_17_kameratest_entscheidungen.pdf)</sub>

**Abbildung 4.7** Ausgabe für die Unterlegscheibe im Kamera-Dauertest mit 4 Bit A <sub>(`Abbildung_04_08_Kamera_Ausgabe_Unterlegscheibe`)</sub>

![Ausgabe für die Unterlegscheibe im Kamera-Dauertest mit 4 Bit A](3_Abbildungen_und_Tabellen_als_Bild/Abbildung_04_08_Kamera_Ausgabe_Unterlegscheibe.png)

<sub>[LaTeX](1_LaTeX_fuer_die_Arbeit/02_Abbildungen/04_Ergebnisse/04_08_Kamera_Ausgabe_Unterlegscheibe.tex) · [Daten](2_Daten_zu_Abbildungen_und_Tabellen/Abbildung_04_08_Kamera_Ausgabe_Unterlegscheibe.csv) · [PDF](3_Abbildungen_und_Tabellen_als_Bild/Abbildung_04_08_Kamera_Ausgabe_Unterlegscheibe.pdf)</sub>

<sub>Siehe Tabelle C.15 im Anhang.</sub>

## Anhang A – Aufnahmeapparatur, Datenerfassung und digitale Forschungsartefakte

### A.2 Ablauf der Datenerfassung

<sub>Z1</sub>

**Tabelle A.3** Eingefrorene Kamerakonfiguration der Datenerfassung <sub>(`Tabelle_A_03_kamerakonfiguration`)</sub>

![Eingefrorene Kamerakonfiguration der Datenerfassung](3_Abbildungen_und_Tabellen_als_Bild/Tabelle_A_03_kamerakonfiguration.png)

<sub>[LaTeX](1_LaTeX_fuer_die_Arbeit/03_Tabellen/06_Anhang/A_03_tab_kamerakonfiguration.tex) · [Daten](2_Daten_zu_Abbildungen_und_Tabellen/Tabelle_A_03_kamerakonfiguration.csv) · [PDF](3_Abbildungen_und_Tabellen_als_Bild/Tabelle_A_03_kamerakonfiguration.pdf)</sub>

### A.3 Aufteilung und Verifikationsbilder

<sub>Z1</sub>

**Tabelle A.4** Aufteilung nach Belegungszustand und Nenngröße <sub>(`Tabelle_A_01_zustand_groesse`)</sub>

![Aufteilung nach Belegungszustand und Nenngröße](3_Abbildungen_und_Tabellen_als_Bild/Tabelle_A_01_zustand_groesse.png)

<sub>[LaTeX](1_LaTeX_fuer_die_Arbeit/03_Tabellen/06_Anhang/A_01_tab_zustand_groesse.tex) · [Daten](2_Daten_zu_Abbildungen_und_Tabellen/Tabelle_A_01_zustand_groesse.csv) · [PDF](3_Abbildungen_und_Tabellen_als_Bild/Tabelle_A_01_zustand_groesse.pdf)</sub>

**Tabelle A.5** Verifikationsbilder für die Messungen auf dem ESP32-S3 <sub>(`Tabelle_A_02_verifikationsbilder`)</sub>

![Verifikationsbilder für die Messungen auf dem ESP32-S3](3_Abbildungen_und_Tabellen_als_Bild/Tabelle_A_02_verifikationsbilder.png)

<sub>[LaTeX](1_LaTeX_fuer_die_Arbeit/03_Tabellen/06_Anhang/A_02_tab_verifikationsbilder.tex) · [Daten](2_Daten_zu_Abbildungen_und_Tabellen/Tabelle_A_02_verifikationsbilder.csv) · [PDF](3_Abbildungen_und_Tabellen_als_Bild/Tabelle_A_02_verifikationsbilder.pdf)</sub>

## Anhang B – Pilotstudie, Exportprüfung und Auswahlregeln

### B.1 Pilotstudie

<sub>Z2 bis Z5</sub>

**Tabelle B.1** Mittlere Validierungs-BCE aller Kandidaten der Pilotstudie <sub>(`Tabelle_B_01_pilot_kandidaten`)</sub>

![Mittlere Validierungs-BCE aller Kandidaten der Pilotstudie](3_Abbildungen_und_Tabellen_als_Bild/Tabelle_B_01_pilot_kandidaten.png)

<sub>[LaTeX](1_LaTeX_fuer_die_Arbeit/03_Tabellen/06_Anhang/B_01_tab_pilot_kandidaten.tex) · [Daten](2_Daten_zu_Abbildungen_und_Tabellen/Tabelle_B_01_pilot_kandidaten.csv) · [PDF](3_Abbildungen_und_Tabellen_als_Bild/Tabelle_B_01_pilot_kandidaten.pdf)</sub>

### B.2 Prüfung der QAT-Exporte

<sub>Z3</sub>

**Tabelle B.2** Prüfung der QAT-Exporte <sub>(`Tabelle_B_02_qat_export`)</sub>

![Prüfung der QAT-Exporte](3_Abbildungen_und_Tabellen_als_Bild/Tabelle_B_02_qat_export.png)

<sub>[LaTeX](1_LaTeX_fuer_die_Arbeit/03_Tabellen/06_Anhang/B_02_tab_qat_export.tex) · [Daten](2_Daten_zu_Abbildungen_und_Tabellen/Tabelle_B_02_qat_export.csv) · [PDF](3_Abbildungen_und_Tabellen_als_Bild/Tabelle_B_02_qat_export.pdf)</sub>

### B.3 Auswahl von Messseed und INT8-Verfahren

<sub>Z6</sub>

**Tabelle B.3** Auswahl des Messseeds <sub>(`Tabelle_B_03_messseed`)</sub>

![Auswahl des Messseeds](3_Abbildungen_und_Tabellen_als_Bild/Tabelle_B_03_messseed.png)

<sub>[LaTeX](1_LaTeX_fuer_die_Arbeit/03_Tabellen/06_Anhang/B_03_tab_messseed.tex) · [Daten](2_Daten_zu_Abbildungen_und_Tabellen/Tabelle_B_03_messseed.csv) · [PDF](3_Abbildungen_und_Tabellen_als_Bild/Tabelle_B_03_messseed.pdf)</sub>

**Tabelle B.4** Validierungsbasierte Wahl des INT8-Verfahrens <sub>(`Tabelle_B_04_int8_auswahl`)</sub>

![Validierungsbasierte Wahl des INT8-Verfahrens](3_Abbildungen_und_Tabellen_als_Bild/Tabelle_B_04_int8_auswahl.png)

<sub>[LaTeX](1_LaTeX_fuer_die_Arbeit/03_Tabellen/06_Anhang/B_04_tab_int8_auswahl.tex) · [Daten](2_Daten_zu_Abbildungen_und_Tabellen/Tabelle_B_04_int8_auswahl.csv) · [PDF](3_Abbildungen_und_Tabellen_als_Bild/Tabelle_B_04_int8_auswahl.pdf)</sub>

### B.4 Prüfung der PTQ-Kalibrierung

<sub>Z3</sub>

**Tabelle B.5** Prüfung der PTQ-Kalibrierung bei 4-Bit-Bildquellen <sub>(`Tabelle_B_05_ptq_diagnose`)</sub>

![Prüfung der PTQ-Kalibrierung bei 4-Bit-Bildquellen](3_Abbildungen_und_Tabellen_als_Bild/Tabelle_B_05_ptq_diagnose.png)

<sub>[LaTeX](1_LaTeX_fuer_die_Arbeit/03_Tabellen/06_Anhang/B_05_tab_ptq_diagnose.tex) · [Daten](2_Daten_zu_Abbildungen_und_Tabellen/Tabelle_B_05_ptq_diagnose.csv) · [PDF](3_Abbildungen_und_Tabellen_als_Bild/Tabelle_B_05_ptq_diagnose.pdf)</sub>

## Anhang C – Ergänzende Ergebnisse

### C.1 Klassifikationsgüte im Detail

<sub>Z2, Z3</sub>

**Tabelle C.1** Präzision und Recall je Objektart <sub>(`Tabelle_C_01_klassen_pr`)</sub>

![Präzision und Recall je Objektart](3_Abbildungen_und_Tabellen_als_Bild/Tabelle_C_01_klassen_pr.png)

<sub>[LaTeX](1_LaTeX_fuer_die_Arbeit/03_Tabellen/06_Anhang/C_01_tab_klassen_pr.tex) · [Daten](2_Daten_zu_Abbildungen_und_Tabellen/Tabelle_C_01_klassen_pr.csv) · [PDF](3_Abbildungen_und_Tabellen_als_Bild/Tabelle_C_01_klassen_pr.pdf)</sub>

**Tabelle C.2** Binäre Kreuzentropie und Brier-Score auf den Testdaten <sub>(`Tabelle_C_02_wahrscheinlichkeit`)</sub>

![Binäre Kreuzentropie und Brier-Score auf den Testdaten](3_Abbildungen_und_Tabellen_als_Bild/Tabelle_C_02_wahrscheinlichkeit.png)

<sub>[LaTeX](1_LaTeX_fuer_die_Arbeit/03_Tabellen/06_Anhang/C_02_tab_wahrscheinlichkeit.tex) · [Daten](2_Daten_zu_Abbildungen_und_Tabellen/Tabelle_C_02_wahrscheinlichkeit.csv) · [PDF](3_Abbildungen_und_Tabellen_als_Bild/Tabelle_C_02_wahrscheinlichkeit.pdf)</sub>

**Tabelle C.3** Entscheidungswechsel zwischen FP32, PTQ und QAT <sub>(`Tabelle_C_03_entscheidungswechsel`)</sub>

![Entscheidungswechsel zwischen FP32, PTQ und QAT](3_Abbildungen_und_Tabellen_als_Bild/Tabelle_C_03_entscheidungswechsel.png)

<sub>[LaTeX](1_LaTeX_fuer_die_Arbeit/03_Tabellen/06_Anhang/C_03_tab_entscheidungswechsel.tex) · [Daten](2_Daten_zu_Abbildungen_und_Tabellen/Tabelle_C_03_entscheidungswechsel.csv) · [PDF](3_Abbildungen_und_Tabellen_als_Bild/Tabelle_C_03_entscheidungswechsel.pdf)</sub>

**Tabelle C.4** Exact-Match-Rate je Belegungszustand und Nenngröße <sub>(`Tabelle_C_10_zustand_nenngroesse_guete`)</sub>

![Exact-Match-Rate je Belegungszustand und Nenngröße](3_Abbildungen_und_Tabellen_als_Bild/Tabelle_C_10_zustand_nenngroesse_guete.png)

<sub>[LaTeX](1_LaTeX_fuer_die_Arbeit/03_Tabellen/06_Anhang/C_10_tab_zustand_nenngroesse_guete.tex) · [Daten](2_Daten_zu_Abbildungen_und_Tabellen/Tabelle_C_10_zustand_nenngroesse_guete.csv) · [PDF](3_Abbildungen_und_Tabellen_als_Bild/Tabelle_C_10_zustand_nenngroesse_guete.pdf)</sub>

**Tabelle C.5** Testszenen mit den meisten Fehlentscheidungen <sub>(`Tabelle_C_14_fehler_szenen`)</sub>

![Testszenen mit den meisten Fehlentscheidungen](3_Abbildungen_und_Tabellen_als_Bild/Tabelle_C_14_fehler_szenen.png)

<sub>[LaTeX](1_LaTeX_fuer_die_Arbeit/03_Tabellen/06_Anhang/C_14_tab_fehler_szenen.tex) · [Daten](2_Daten_zu_Abbildungen_und_Tabellen/Tabelle_C_14_fehler_szenen.csv) · [PDF](3_Abbildungen_und_Tabellen_als_Bild/Tabelle_C_14_fehler_szenen.pdf)</sub>

### C.2 Einordnung bei anderen Relevanzschwellen

<sub>Z2 bis Z4</sub>

**Tabelle C.6** Einordnung der Makro-F1-Kontraste bei anderen Relevanzschwellen <sub>(`Tabelle_C_13_relevanzschwelle`)</sub>

![Einordnung der Makro-F1-Kontraste bei anderen Relevanzschwellen](3_Abbildungen_und_Tabellen_als_Bild/Tabelle_C_13_relevanzschwelle.png)

<sub>[LaTeX](1_LaTeX_fuer_die_Arbeit/03_Tabellen/06_Anhang/C_13_tab_relevanzschwelle.tex) · [Daten](2_Daten_zu_Abbildungen_und_Tabellen/Tabelle_C_13_relevanzschwelle.csv) · [PDF](3_Abbildungen_und_Tabellen_als_Bild/Tabelle_C_13_relevanzschwelle.pdf)</sub>

### C.3 Kreuzbetrieb und höhere Auflösung

<sub>Z5, Zusatzversuche</sub>

**Tabelle C.7** Absolute Klassifikationsgüte im Kreuzbetrieb <sub>(`Tabelle_C_04_kreuz_absolut`)</sub>

![Absolute Klassifikationsgüte im Kreuzbetrieb](3_Abbildungen_und_Tabellen_als_Bild/Tabelle_C_04_kreuz_absolut.png)

<sub>[LaTeX](1_LaTeX_fuer_die_Arbeit/03_Tabellen/06_Anhang/C_04_tab_kreuz_absolut.tex) · [Daten](2_Daten_zu_Abbildungen_und_Tabellen/Tabelle_C_04_kreuz_absolut.csv) · [PDF](3_Abbildungen_und_Tabellen_als_Bild/Tabelle_C_04_kreuz_absolut.pdf)</sub>

**Tabelle C.8** Quantisierungseffekte bei 96×96 und 128×128 Pixeln <sub>(`Tabelle_C_05_effekte_128`)</sub>

![Quantisierungseffekte bei 96×96 und 128×128 Pixeln](3_Abbildungen_und_Tabellen_als_Bild/Tabelle_C_05_effekte_128.png)

<sub>[LaTeX](1_LaTeX_fuer_die_Arbeit/03_Tabellen/06_Anhang/C_05_tab_effekte_128.tex) · [Daten](2_Daten_zu_Abbildungen_und_Tabellen/Tabelle_C_05_effekte_128.csv) · [PDF](3_Abbildungen_und_Tabellen_als_Bild/Tabelle_C_05_effekte_128.pdf)</sub>

**Tabelle C.9** Exact-Match-Rate je Nenngröße bei 128 × 128 Pixeln <sub>(`Tabelle_C_11_nenngroesse_128`)</sub>

![Exact-Match-Rate je Nenngröße bei 128 × 128 Pixeln](3_Abbildungen_und_Tabellen_als_Bild/Tabelle_C_11_nenngroesse_128.png)

<sub>[LaTeX](1_LaTeX_fuer_die_Arbeit/03_Tabellen/06_Anhang/C_11_tab_nenngroesse_128.tex) · [Daten](2_Daten_zu_Abbildungen_und_Tabellen/Tabelle_C_11_nenngroesse_128.csv) · [PDF](3_Abbildungen_und_Tabellen_als_Bild/Tabelle_C_11_nenngroesse_128.pdf)</sub>

### C.4 Messungen auf dem ESP32-S3

<sub>Z5, Z6, Zusatzversuche</sub>

**Abbildung C.1** Speicherbedarf der neun Hauptkonfigurationen auf dem ESP32-S3 <sub>(`Abbildung_04_05_Speicherbedarf`)</sub>

![Speicherbedarf der neun Hauptkonfigurationen auf dem ESP32-S3](3_Abbildungen_und_Tabellen_als_Bild/Abbildung_04_05_Speicherbedarf.png)

<sub>[LaTeX](1_LaTeX_fuer_die_Arbeit/02_Abbildungen/04_Ergebnisse/04_05_Speicherbedarf.tex) · [Daten](2_Daten_zu_Abbildungen_und_Tabellen/Abbildung_04_05_Speicherbedarf.csv) · [PDF](3_Abbildungen_und_Tabellen_als_Bild/Abbildung_04_05_Speicherbedarf.pdf)</sub>

**Tabelle C.10** Zusammensetzung der Modelldateien <sub>(`Tabelle_C_06_modelldatei`)</sub>

![Zusammensetzung der Modelldateien](3_Abbildungen_und_Tabellen_als_Bild/Tabelle_C_06_modelldatei.png)

<sub>[LaTeX](1_LaTeX_fuer_die_Arbeit/03_Tabellen/06_Anhang/C_06_tab_modelldatei.tex) · [Daten](2_Daten_zu_Abbildungen_und_Tabellen/Tabelle_C_06_modelldatei.csv) · [PDF](3_Abbildungen_und_Tabellen_als_Bild/Tabelle_C_06_modelldatei.pdf)</sub>

**Tabelle C.11** Abgleich aller Messungen auf dem ESP32-S3 mit der PC-Referenz <sub>(`Tabelle_C_07_pc_mcu`)</sub>

![Abgleich aller Messungen auf dem ESP32-S3 mit der PC-Referenz](3_Abbildungen_und_Tabellen_als_Bild/Tabelle_C_07_pc_mcu.png)

<sub>[LaTeX](1_LaTeX_fuer_die_Arbeit/03_Tabellen/06_Anhang/C_07_tab_pc_mcu.tex) · [Daten](2_Daten_zu_Abbildungen_und_Tabellen/Tabelle_C_07_pc_mcu.csv) · [PDF](3_Abbildungen_und_Tabellen_als_Bild/Tabelle_C_07_pc_mcu.pdf)</sub>

**Tabelle C.12** Ressourcenbedarf bei 128×128 gegenüber 96×96 Pixeln <sub>(`Tabelle_04_12_aufloesung_ressourcen`)</sub>

![Ressourcenbedarf bei 128×128 gegenüber 96×96 Pixeln](3_Abbildungen_und_Tabellen_als_Bild/Tabelle_04_12_aufloesung_ressourcen.png)

<sub>[LaTeX](1_LaTeX_fuer_die_Arbeit/03_Tabellen/04_Ergebnisse/04_12_tab_aufloesung_ressourcen.tex) · [Daten](2_Daten_zu_Abbildungen_und_Tabellen/Tabelle_04_12_aufloesung_ressourcen.csv) · [PDF](3_Abbildungen_und_Tabellen_als_Bild/Tabelle_04_12_aufloesung_ressourcen.pdf)</sub>

**Tabelle C.13** Tensor-Arena im internen SRAM gegenüber PSRAM <sub>(`Tabelle_04_14_sram_psram`)</sub>

![Tensor-Arena im internen SRAM gegenüber PSRAM](3_Abbildungen_und_Tabellen_als_Bild/Tabelle_04_14_sram_psram.png)

<sub>[LaTeX](1_LaTeX_fuer_die_Arbeit/03_Tabellen/04_Ergebnisse/04_14_tab_sram_psram.tex) · [Daten](2_Daten_zu_Abbildungen_und_Tabellen/Tabelle_04_14_sram_psram.csv) · [PDF](3_Abbildungen_und_Tabellen_als_Bild/Tabelle_04_14_sram_psram.pdf)</sub>

**Tabelle C.14** Laufzeiten der Teilschritte im Kamera-Dauertest <sub>(`Tabelle_04_16_kameratest_zeiten`)</sub>

![Laufzeiten der Teilschritte im Kamera-Dauertest](3_Abbildungen_und_Tabellen_als_Bild/Tabelle_04_16_kameratest_zeiten.png)

<sub>[LaTeX](1_LaTeX_fuer_die_Arbeit/03_Tabellen/04_Ergebnisse/04_16_tab_kameratest_zeiten.tex) · [Daten](2_Daten_zu_Abbildungen_und_Tabellen/Tabelle_04_16_kameratest_zeiten.csv) · [PDF](3_Abbildungen_und_Tabellen_als_Bild/Tabelle_04_16_kameratest_zeiten.pdf)</sub>

**Tabelle C.15** Technische Prüfungen aller Kamera-Dauertests <sub>(`Tabelle_C_12_kameratest`)</sub>

![Technische Prüfungen aller Kamera-Dauertests](3_Abbildungen_und_Tabellen_als_Bild/Tabelle_C_12_kameratest.png)

<sub>[LaTeX](1_LaTeX_fuer_die_Arbeit/03_Tabellen/06_Anhang/C_12_tab_kameratest.tex) · [Daten](2_Daten_zu_Abbildungen_und_Tabellen/Tabelle_C_12_kameratest.csv) · [PDF](3_Abbildungen_und_Tabellen_als_Bild/Tabelle_C_12_kameratest.pdf)</sub>

**Abbildung C.2** Mittlerer Grauwert im Kamera-Dauertest <sub>(`Abbildung_C_01_Kamera_Zeitverlauf`)</sub>

![Mittlerer Grauwert im Kamera-Dauertest](3_Abbildungen_und_Tabellen_als_Bild/Abbildung_C_01_Kamera_Zeitverlauf.png)

<sub>[LaTeX](1_LaTeX_fuer_die_Arbeit/02_Abbildungen/06_Anhang/C_01_Kamera_Zeitverlauf.tex) · [Daten](2_Daten_zu_Abbildungen_und_Tabellen/Abbildung_C_01_Kamera_Zeitverlauf.csv) · [PDF](3_Abbildungen_und_Tabellen_als_Bild/Abbildung_C_01_Kamera_Zeitverlauf.pdf)</sub>

### C.5 Wertebereich der 4-Bit-Quantisierung

<sub>Vorversuch</sub>

**Tabelle C.16** Abgeschnittene Pixel nach Zahl der Bauteile <sub>(`Tabelle_C_09_clipping_teile`)</sub>

![Abgeschnittene Pixel nach Zahl der Bauteile](3_Abbildungen_und_Tabellen_als_Bild/Tabelle_C_09_clipping_teile.png)

<sub>[LaTeX](1_LaTeX_fuer_die_Arbeit/03_Tabellen/06_Anhang/C_09_tab_clipping_teile.tex) · [Daten](2_Daten_zu_Abbildungen_und_Tabellen/Tabelle_C_09_clipping_teile.csv) · [PDF](3_Abbildungen_und_Tabellen_als_Bild/Tabelle_C_09_clipping_teile.pdf)</sub>

## Weitere Auswertungen

| Bereich | Datei | Inhalt |
|---|---|---|
| Methodik und Versuchsplan | [`datensatz_split.csv`](4_Weitere_Auswertungen/01_Methodik_und_Versuchsplan/datensatz_split.csv) | Finaler szenengetrennter Split 60/20/20: Bilder, Aufnahmegruppen, Szenen und unabhängige Einheiten |
|  | [`datensatz_zustand_groesse.csv`](4_Weitere_Auswertungen/01_Methodik_und_Versuchsplan/datensatz_zustand_groesse.csv) | Bilder und Szenen je Teil, Belegungszustand und Nenngröße (Nachweis der Schichtung 3/1/1) |
|  | [`trainingsplan.csv`](4_Weitere_Auswertungen/01_Methodik_und_Versuchsplan/trainingsplan.csv) | In der Pilotstudie (nur Training und Validierung) gewählter und eingefrorener Trainingsplan: Epochen, Lernrate, Optimizer-Updates und Kandidaten je Phase |
|  | [`pilotstudie_kandidaten.csv`](4_Weitere_Auswertungen/01_Methodik_und_Versuchsplan/pilotstudie_kandidaten.csv) | Alle Kandidaten der Pilotstudie mit mittlerer Validierungs-BCE (Anhang) |
|  | [`ptq_kalibrierung.csv`](4_Weitere_Auswertungen/01_Methodik_und_Versuchsplan/ptq_kalibrierung.csv) | 320 PTQ-Kalibrierbilder (nur Training, nicht augmentiert) je Zustand; dieselben Bilder initialisieren die QAT-Aktivierungsbereiche |
|  | [`int8_verfahrenswahl.csv`](4_Weitere_Auswertungen/01_Methodik_und_Versuchsplan/int8_verfahrenswahl.csv) | Validierungsbasierte Präferenz zwischen PTQ und QAT aus den Validierungsvorhersagen (gewichtetes Mittel über 8 Bit (0,5), 4 Bit R und 4 Bit A (je 0,25) und fünf Seeds, ohne Testdaten). Beide Verfahren bleiben vollständig in der Auswertung. |
|  | [`int8_verfahrenswahl_je_bildquelle.csv`](4_Weitere_Auswertungen/01_Methodik_und_Versuchsplan/int8_verfahrenswahl_je_bildquelle.csv) | Validierungs-Makro-F1 und -BCE von PTQ und QAT je Bildquelle (Mittel über fünf Seeds, aus den Validierungsvorhersagen) und das daraus bevorzugte Verfahren; legt die Modelle der Dauertests fest |
|  | [`mcu_seed_auswahl.csv`](4_Weitere_Auswertungen/01_Methodik_und_Versuchsplan/mcu_seed_auswahl.csv) | Auswahl des repräsentativen Seeds für die Messungen auf dem ESP32-S3 aus den Validierungsvorhersagen: Median der mittleren Validierungs-Makro-F1 der neun Hauptkonfigurationen (8 Bit mit Gewicht 0,5, 4 Bit R und 4 Bit A mit je 0,25, ohne Testdaten); 128 × 128 übernimmt diesen Seed |
|  | [`qat_exportpruefung.csv`](4_Weitere_Auswertungen/01_Methodik_und_Versuchsplan/qat_exportpruefung.csv) | Abgleich Keras-QAT-Modell gegen INT8-Datei auf allen 480 Validierungsbildern und Zahl der beim Export korrigierten int32-Biaswerte (Abbruchgrenzen: 1,0 pp bzw. 3 % abweichende Entscheidungen) |
|  | [`mcu_messbedingungen.csv`](4_Weitere_Auswertungen/01_Methodik_und_Versuchsplan/mcu_messbedingungen.csv) | Messbedingungen auf dem ESP32-S3 (aus run.json und Gerätemeldung) |
| Klassifikationsgüte | [`guete_hauptkonfigurationen.csv`](4_Weitere_Auswertungen/02_Klassifikationsguete/guete_hauptkonfigurationen.csv) | Test-Makro-F1 und Exact-Match-Rate der neun Hauptkonfigurationen (96 × 96): Mittelwert, SD, Minimum und Maximum über fünf Seeds; 95-%-Intervall über Testszenen und Seeds (gekreuzter Bootstrap) sowie nur über Seeds (t) |
|  | [`guete_128x128.csv`](4_Weitere_Auswertungen/02_Klassifikationsguete/guete_128x128.csv) | Wie guete_hauptkonfigurationen.csv für 128 × 128 Pixel |
|  | [`guete_fehlerdiffusion.csv`](4_Weitere_Auswertungen/02_Klassifikationsguete/guete_fehlerdiffusion.csv) | Wie guete_hauptkonfigurationen.csv für die Bildquellen mit Fehlerdiffusion |
|  | [`klassen_f1.csv`](4_Weitere_Auswertungen/02_Klassifikationsguete/klassen_f1.csv) | F1-Wert, Präzision und Recall je Objektart (Mittel über fünf Seeds) für die Fehleranalyse |
|  | [`exact_match_je_nenngroesse.csv`](4_Weitere_Auswertungen/02_Klassifikationsguete/exact_match_je_nenngroesse.csv) | Exact-Match-Rate je Nenngröße (Test, 96 × 96 und 128 × 128, mit und ohne Fehlerdiffusion): Mittel, SD, Minimum und Maximum über fünf Seeds; Zahl der Bilder und Szenen je Nenngröße |
|  | [`exact_match_je_zustand_und_nenngroesse.csv`](4_Weitere_Auswertungen/02_Klassifikationsguete/exact_match_je_zustand_und_nenngroesse.csv) | Exact-Match-Rate je Belegungszustand und Nenngröße (Test, 96 × 96, neun Hauptkonfigurationen); jede Kombination mit Objekten umfasst genau eine Testszene mit 15 Bildern |
|  | [`fehler_je_testszene.csv`](4_Weitere_Auswertungen/02_Klassifikationsguete/fehler_je_testszene.csv) | Fehlerrate (1 − Exact Match) je Testeinheit (Szene bzw. Aufnahmegruppe ohne Objekte) für alle neun Hauptkonfigurationen, Mittel über fünf Seeds; häufigste falsche Zustandsvorhersage unter FP32 und QAT, Lichtprofil und Kamerawinkel mit den meisten Fehlern |
|  | [`fehler_nach_licht_und_kamerawinkel.csv`](4_Weitere_Auswertungen/02_Klassifikationsguete/fehler_nach_licht_und_kamerawinkel.csv) | Fehlerrate je Lichtprofil und Kamerawinkel (Test, 96 × 96), getrennt für FP32/QAT und PTQ sowie für M2 und M3 bis M5; beschreibend, da jede Szene jedes Lichtprofil nur dreimal enthält |
|  | [`ausgaben_ohne_objekte.csv`](4_Weitere_Auswertungen/02_Klassifikationsguete/ausgaben_ohne_objekte.csv) | Testbilder ohne Objekte (96 × 96, alle Seeds, auch mit Fehlerdiffusion): Median der Ausgabe als Logit und Zahl falsch positiver Entscheidungen je Objektart und Konfiguration |
| Quantisierungseffekte | [`kontraste_makro_f1.csv`](4_Weitere_Auswertungen/03_Quantisierungseffekte/kontraste_makro_f1.csv) | Gepaarte Makro-F1-Kontraste (Z2–Z4, QAT − PTQ) aus den Einzelvorhersagen mit 90-/95-%-Intervallen aus dem gekreuzten Bootstrap der Auswertung, Seed-Streuung, Vorzeichen über Seeds und Einordnung gegen die Relevanzschwelle; zum Vergleich die Werte der Modellentwicklung |
|  | [`kontraste_exact_match.csv`](4_Weitere_Auswertungen/03_Quantisierungseffekte/kontraste_exact_match.csv) | Dieselben Kontraste für die Exact-Match-Rate, deskriptiv über fünf Seeds (Mittel, SD, Spanne, Vorzeichen); Intervalle aus dem gekreuzten Bootstrap nur ergänzend |
|  | [`einordnung_je_relevanzschwelle.csv`](4_Weitere_Auswertungen/03_Quantisierungseffekte/einordnung_je_relevanzschwelle.csv) | Einordnung der Makro-F1-Kontraste bei Relevanzschwellen von 0,5, 1 und 2 pp sowie kleinste Schwelle, ab der ein Kontrast als praktisch äquivalent gälte (größerer Betrag der 90-%-Grenzen), und größte Schwelle, bis zu der er als relevant gälte |
|  | [`entscheidungswechsel.csv`](4_Weitere_Auswertungen/03_Quantisierungseffekte/entscheidungswechsel.csv) | Entscheidungswechsel zwischen FP32, PTQ und QAT auf denselben Testbildern, aus den Einzelvorhersagen je Seed berechnet und über fünf Seeds gemittelt (Dutta et al. 2024) |
|  | [`bce_und_brier_test.csv`](4_Weitere_Auswertungen/03_Quantisierungseffekte/bce_und_brier_test.csv) | Binäre Kreuzentropie und Brier-Score auf dem Test aus den Einzelvorhersagen (Mittel und SD über Seeds) |
| Kreuzbetrieb | [`kreuzbetrieb_makro_f1.csv`](4_Weitere_Auswertungen/04_Kreuzbetrieb/kreuzbetrieb_makro_f1.csv) | Änderung des Makro-F1-Werts im Kreuzbetrieb gegenüber dem regulären Betrieb desselben Modells und Gewinn durch eigenes Training auf der Zielbildquelle, aus den Einzelvorhersagen mit dem gekreuzten Bootstrap der Auswertung (90-/95-%-Intervalle, Einordnung), zum Vergleich die Werte der Modellentwicklung |
|  | [`kreuzbetrieb_exact_match.csv`](4_Weitere_Auswertungen/04_Kreuzbetrieb/kreuzbetrieb_exact_match.csv) | Änderung der Exact-Match-Rate im Kreuzbetrieb, deskriptiv über fünf Seeds |
|  | [`kreuzbetrieb_absolutwerte.csv`](4_Weitere_Auswertungen/04_Kreuzbetrieb/kreuzbetrieb_absolutwerte.csv) | Absolute Testgüte: regulärer Betrieb, Kreuzbetrieb und Modell mit eigenem Training auf der Zielbittiefe |
|  | [`kreuzbetrieb_esp32s3_pruefung.csv`](4_Weitere_Auswertungen/04_Kreuzbetrieb/kreuzbetrieb_esp32s3_pruefung.csv) | Technische Prüfung aller zwölf Kreuzbetriebsfälle mit den unveränderten Modellartefakten auf dem ESP32-S3 (24 Verifikationsbilder × 50 Runden gegen die PC-Referenz) |
| Ressourcen auf dem ESP32-S3 | [`speicherbedarf.csv`](4_Weitere_Auswertungen/05_Ressourcen_ESP32S3/speicherbedarf.csv) | Modelldatei (Flash), Bildquellpuffer, Eingabetensor, von TFLM gemeldete Arena-Nutzung, reservierte Arena (knapp bemessen plus 4096 Byte Reserve) sowie Heap-Spitzen im internen SRAM und im PSRAM |
|  | [`laufzeit.csv`](4_Weitere_Auswertungen/05_Ressourcen_ESP32S3/laufzeit.csv) | Eingabebereitstellung (inkl. Entpacken), reine Inferenz und Gesamtverarbeitungszeit: Median, 95. Perzentil, Minimum und Maximum über 1200 Aufrufe; Inferenzrate aus dem Median |
|  | [`aenderung_bildquelle.csv`](4_Weitere_Auswertungen/05_Ressourcen_ESP32S3/aenderung_bildquelle.csv) | Absolute und relative Änderung von Speicher und Zeit durch die 4-Bit-Bildquellen je Verfahren (4 Bit R und 4 Bit A gegenüber 8 Bit, 4 Bit A gegenüber 4 Bit R) |
|  | [`aenderung_int8_gegenueber_fp32.csv`](4_Weitere_Auswertungen/05_Ressourcen_ESP32S3/aenderung_int8_gegenueber_fp32.csv) | Faktoren der Modellquantisierung gegenüber FP32 je Bildquelle (Zeit, Modelldatei, Arena, PSRAM-Spitze) |
|  | [`inferenzzeit_buildvergleich.csv`](4_Weitere_Auswertungen/05_Ressourcen_ESP32S3/inferenzzeit_buildvergleich.csv) | Dasselbe 8-Bit-Modellartefakt mit 8-Bit-, 4-Bit-R- und 4-Bit-A-Bildquelle (je eigener Build): Eingabebereitstellung und Inferenz |
|  | [`rechenzeit_grauwertquantisierung.csv`](4_Weitere_Auswertungen/05_Ressourcen_ESP32S3/rechenzeit_grauwertquantisierung.csv) | Rechenzeit der Grauwertquantisierung auf dem ESP32-S3 an Live-Kamerabildern: 8 Bit direkt, 4 Bit R und 4 Bit A direkt in den INT8-Eingabetensor sowie mit Packen und Entpacken; Median, Minimum und Maximum über die Kamerabilder, je Bild Mittel aus den Wiederholungen; abweichende Pixel gegenüber der Rechenvorschrift |
|  | [`rechenzeit_grauwertquantisierung_differenzen.csv`](4_Weitere_Auswertungen/05_Ressourcen_ESP32S3/rechenzeit_grauwertquantisierung_differenzen.csv) | Gepaarte Differenzen der Rechenzeit je Kamerabild (gleiches Bild für alle Vorschriften) |
|  | [`pc_mcu_abgleich.csv`](4_Weitere_Auswertungen/05_Ressourcen_ESP32S3/pc_mcu_abgleich.csv) | Übereinstimmung der Ausgaben auf dem ESP32-S3 mit der PC-Referenz (24 Bilder × 50 Runden) |
|  | [`modelldatei_zusammensetzung.csv`](4_Weitere_Auswertungen/05_Ressourcen_ESP32S3/modelldatei_zusammensetzung.csv) | Zusammensetzung der gemessenen Modelldateien: Tensordaten (Gewichte, Bias), Quantisierungsparameter (je Kanal Skalierung float32 und Nullpunkt int64), Tensornamen und übrige Graphbeschreibung |
| Systembewertung | [`pareto_auswertung.csv`](4_Weitere_Auswertungen/06_Systembewertung/pareto_auswertung.csv) | Fünf Zielgrößen je Konfiguration (Makro-F1 des MCU-Seeds, Gesamtzeit, Arena, Modelldatei, Bildquellpuffer), strikte Pareto-Prüfung nach Z7 und ergänzende Toleranzbetrachtung; zusätzlich Mittel und Spanne des Makro-F1 über fünf Seeds zur Einordnung |
|  | [`pareto_ressourcenvergleich.csv`](4_Weitere_Auswertungen/06_Systembewertung/pareto_ressourcenvergleich.csv) | Für jede nicht dominierte Konfiguration: Makro-F1-Abstand und Ressourcenunterschiede gegenüber jeder Konfiguration mit höherem Makro-F1 |
| Zusatzversuche · Aufloesung 128x128 | [`vergleich_128_zu_96.csv`](4_Weitere_Auswertungen/07_Zusatzversuche/01_Aufloesung_128x128/vergleich_128_zu_96.csv) | Gepaarte Makro-F1-Differenzen 128 × 128 minus 96 × 96 (gleiche Seeds und Testbilder, gekreuzter Bootstrap) und Vergleich bei fast gleich großem Quellpuffer (128 × 128 mit 4 Bit R oder A = 8192 B gegen 96 × 96 mit 8 Bit = 9216 B) |
|  | [`quantisierungseffekte_96_und_128.csv`](4_Weitere_Auswertungen/07_Zusatzversuche/01_Aufloesung_128x128/quantisierungseffekte_96_und_128.csv) | Z2–Z4-Kontraste bei 96 × 96 und 128 × 128 nebeneinander |
|  | [`ressourcen_128_zu_96.csv`](4_Weitere_Auswertungen/07_Zusatzversuche/01_Aufloesung_128x128/ressourcen_128_zu_96.csv) | Gesamtzeit, Arena, Quellpuffer und Modelldatei bei 128 × 128 gegenüber 96 × 96 (MCU-Seed, PSRAM); Pixelverhältnis 1,78. Zum Vergleich der in der 96 × 96-SRAM-Messung vor dem Anlegen der Arena freie interne Speicher. |
| Zusatzversuche · Fehlerdiffusion | [`kontraste_fehlerdiffusion.csv`](4_Weitere_Auswertungen/07_Zusatzversuche/02_Fehlerdiffusion/kontraste_fehlerdiffusion.csv) | Floyd-Steinberg-Fehlerdiffusion vor der 4-Bit-Quantisierung (Rundung und Abschneiden) gegenüber derselben Kennlinie ohne Fehlerdiffusion und beide Kennlinien mit Fehlerdiffusion gegeneinander (gleiches Verfahren; Makro-F1 mit Intervallen aus dem gekreuzten Bootstrap der Auswertung, zum Vergleich die Werte der Modellentwicklung, Exact Match deskriptiv) |
|  | [`guete_mit_fehlerdiffusion.csv`](4_Weitere_Auswertungen/07_Zusatzversuche/02_Fehlerdiffusion/guete_mit_fehlerdiffusion.csv) | Absolute Testgüte (fünf Seeds) für 8 Bit, 4 Bit R/A ohne und mit Fehlerdiffusion |
|  | [`fehlerdiffusion_esp32s3.csv`](4_Weitere_Auswertungen/07_Zusatzversuche/02_Fehlerdiffusion/fehlerdiffusion_esp32s3.csv) | Modelle mit Fehlerdiffusion auf dem ESP32-S3 (Messseed): PC-Abgleich, Eingabebereitstellung und Gesamtzeit |
| Zusatzversuche · Arena SRAM PSRAM | [`arena_sram_psram.csv`](4_Weitere_Auswertungen/07_Zusatzversuche/03_Arena_SRAM_PSRAM/arena_sram_psram.csv) | Dieselben sechs INT8-Artefakte mit Tensor-Arena im internen SRAM statt im PSRAM: Zeiten, Verkürzung, Arena und kleinster gemessener freier interner Speicher nach Aufbau von Modell, Interpreter und Arena (Bildquellpuffer weiterhin im PSRAM) |
| Zusatzversuche · Dauertest | [`dauertest.csv`](4_Weitere_Auswertungen/07_Zusatzversuche/04_Dauertest/dauertest.csv) | 30-Minuten-Inferenz-Dauertests mit den 24 gespeicherten Verifikationsbildern: je Bildquelle die anhand der Validierungsdaten bevorzugte INT8-Konfiguration (QAT), Arena im PSRAM und im SRAM sowie bei 128 × 128. Fehler = fehlgeschlagener Aufruf oder nicht endliche Ausgabe. |
| Zusatzversuche · Perzentilanalyse | [`perzentil_vergleich.csv`](4_Weitere_Auswertungen/07_Zusatzversuche/05_Perzentilanalyse/perzentil_vergleich.csv) | Fester Bereich 0–255 (Rundung R mit Rückabbildung 17q und Abschneiden A mit Rückabbildung 16q + 8) gegenüber Perzentilbereichen (Grenzen aus den Trainingsbildern; Kennzahlen über Trainings- und Validierungsbilder): Stufenweite, genutzte Stufen, RMSE, begrenzte Pixel, Pixel mit anderem Code als bei R und Pixel bei 0 oder 255 |
|  | [`perzentil_abgeschnitten_nach_bauteilzahl.csv`](4_Weitere_Auswertungen/07_Zusatzversuche/05_Perzentilanalyse/perzentil_abgeschnitten_nach_bauteilzahl.csv) | Abgeschnittene Pixel nach Zahl der Bauteile im Bild (Trainings- und Validierungsbilder, globale Perzentilgrenzen) |
|  | [`genutzte_stufen_nach_bauteilzahl.csv`](4_Weitere_Auswertungen/07_Zusatzversuche/05_Perzentilanalyse/genutzte_stufen_nach_bauteilzahl.csv) | Genutzte 4-Bit-Stufen je Bild bei Rundung (R) und Abschneiden (A) im festen Wertebereich nach Zahl der Bauteile im Bild (0 = ohne Objekte), Trainings- und Validierungsbilder |
| Zusatzversuche · PTQ Diagnose | [`ptq_diagnose_validierung.csv`](4_Weitere_Auswertungen/07_Zusatzversuche/06_PTQ_Diagnose/ptq_diagnose_validierung.csv) | PTQ-Diagnose (Seed 20262027, 480 Validierungsbilder, keine Testdaten): FP32 und PTQ des Hauptlaufs sowie PTQ-Exporte mit 320 oder 640 Kalibrierbildern, mit und ohne künstliche Randpixel, aus den Einzelvorhersagen berechnet: Makro-F1, Exact Match, Fehlentscheidungen je Objektart, BCE |
|  | [`ptq_diagnose_reproduktion.csv`](4_Weitere_Auswertungen/07_Zusatzversuche/06_PTQ_Diagnose/ptq_diagnose_reproduktion.csv) | Abweichung der neu erzeugten Modelle von den Modellen des Hauptlaufs (Wahrscheinlichkeiten, Entscheidungen) |
|  | [`ptq_diagnose_skalen.csv`](4_Weitere_Auswertungen/07_Zusatzversuche/06_PTQ_Diagnose/ptq_diagnose_skalen.csv) | Änderung der Tensorskalen gegenüber der Standard-Kalibrierung (Anzahl Tensoren mit mehr als 10 % Änderung); aus den Modelldateien in der Modellentwicklung ausgelesen und unverändert übernommen |
|  | [`ptq_diagnose_aktivierungen.csv`](4_Weitere_Auswertungen/07_Zusatzversuche/06_PTQ_Diagnose/ptq_diagnose_aktivierungen.csv) | Schichtweiser Vergleich FP32 gegen PTQ (Standard-Kalibrierung) auf denselben Validierungsbildern: relativer RMSE der Operatorausgaben für das R- und das A-Modell und ihre Differenz (strukturell zugeordnete Operatoren); die Zwischenaktivierungen selbst sind nicht gespeichert, die Werte sind aus der Modellentwicklung übernommen |
| Zusatzversuche · Kamera Dauertest | [`kameratest_zusammenfassung.csv`](4_Weitere_Auswertungen/07_Zusatzversuche/07_Kamera_Dauertest/kameratest_zusammenfassung.csv) | Kamera-Dauertest je Lauf und Konfiguration (Hauptlauf und Wiederholungen): Bestehen laut Testprotokoll, Zyklen, Fehlerzähler, Registerprüfungen, Prüfbilder, Entscheidungen und Ausgaben je Objektart gegenüber dem Zustand der Szene, mittlerer Grauwert, Heap (Minimum ab Start des Dauerbetriebs) und Zeiten gegenüber der Messung mit gespeicherten Bildern |
|  | [`kameratest_zeiten.csv`](4_Weitere_Auswertungen/07_Zusatzversuche/07_Kamera_Dauertest/kameratest_zeiten.csv) | Hauptlauf: Median, P95, Minimum und Maximum jedes Teilschritts über alle Zyklen (ms). Verarbeitung eines Bildes = Zyklus minus Warten auf das Kamerabild. Abstand zweier Zyklen enthält die serielle Ausgabe. |
|  | [`kameratest_zeitverlauf.csv`](4_Weitere_Auswertungen/07_Zusatzversuche/07_Kamera_Dauertest/kameratest_zeitverlauf.csv) | Hauptlauf je Zyklus: Zeit ab Start, Zyklusabstand, Zyklusdauer, mittlerer Grauwert, Ausgabe und Entscheidung für die Unterlegscheibe, freier Heap |
|  | [`kameratest_ausgabe_unterlegscheibe.csv`](4_Weitere_Auswertungen/07_Zusatzversuche/07_Kamera_Dauertest/kameratest_ausgabe_unterlegscheibe.csv) | Anteil der Zyklen mit Ausgabe für die Unterlegscheibe unter 0,5, 0,9 und 0,99 sowie Korrelation mit dem mittleren Grauwert je Lauf |
|  | [`kameratest_bildausfaelle.csv`](4_Weitere_Auswertungen/07_Zusatzversuche/07_Kamera_Dauertest/kameratest_bildausfaelle.csv) | Ausgefallene Kamerabilder je Lauf und Konfiguration aus den Bildzeitstempeln: mittleres Bildraster der Kette, Zahl der übersprungenen Rasterplätze, Lage der ersten Lücken in Sekunden Betriebszeit seit dem Einschalten und Abstände zwischen den Lücken in Rasterplätzen (Wert × Häufigkeit) |
|  | [`kameratest_momentaufnahmen.csv`](4_Weitere_Auswertungen/07_Zusatzversuche/07_Kamera_Dauertest/kameratest_momentaufnahmen.csv) | Mittlerer Grauwert der alle 5 Minuten gespeicherten Bilder je Lauf; in der Zusammenfassung zusätzlich Steigung und Versatz der Pixel des hellsten gegenüber dem dunkelsten Bild |
|  | [`kameratest_registerpruefungen.csv`](4_Weitere_Auswertungen/07_Zusatzversuche/07_Kamera_Dauertest/kameratest_registerpruefungen.csv) | Kameraregister und Heap-Integrität bei jeder Prüfung (alle 60 s), alle Läufe |
|  | [`kameratest_szene.csv`](4_Weitere_Auswertungen/07_Zusatzversuche/07_Kamera_Dauertest/kameratest_szene.csv) | Verwendete Szene (Verifikationsbild, Teile, Platzierung, Drehteller, Licht) aus dem Testmanifest |
|  | [`*.png`](4_Weitere_Auswertungen/07_Zusatzversuche/07_Kamera_Dauertest/bilder_hauptlauf/*.png) | Prüfbilder des Hauptlaufs vor und nach dem Dauerbetrieb (Rohbild 1600 × 1200, Bild vom Board und mit Pillow, Modelleingabe, 4-Bit-Stufen) und Vergleich mit dem Datensatzbild |

## Rohdaten

| Datei | Inhalt | Zeilen |
|---|---|---:|
| [`01_Bildliste_und_Aufteilung.csv`](5_Rohdaten/01_Bildliste_und_Aufteilung.csv) | Z1: alle 2400 Bilder mit Belegungszustand, Nenngröße, Bauteilset, Platzierung, Szene, Aufnahmegruppe, Kamerawinkel, Lichtprofil, endgültiger szenengetrennter Teilmenge und Kennzeichnung der 24 Verifikationsbilder | 2400 |
| [`02_Vorhersagen_Testdaten_je_Bild_und_Seed.csv`](5_Rohdaten/02_Vorhersagen_Testdaten_je_Bild_und_Seed.csv) | Z2 bis Z5: Entscheidung und Sigmoid-Ausgang je Objektart für jedes Testbild, jeden der fünf Seeds, jede Bildquelle (8 Bit, 4 Bit R, 4 Bit A, Fehlerdiffusion, Kreuzbetrieb) und jedes Verfahren bei 96 × 96 und 128 × 128 Pixeln | 115 200 |
| [`03_Guete_je_Seed.csv`](5_Rohdaten/03_Guete_je_Seed.csv) | Z2 bis Z5: Makro-F1, Exact Match sowie F1, Präzision und Recall je Klasse für jeden Seed, jede Auflösung, Validierung und Test, alle Eingangsvarianten einschließlich Fehlerdiffusion und Kreuzbetrieb (aus den Einzelvorhersagen berechnet) | 360 |
| [`04_ESP32S3_Einzelaufrufe.csv`](5_Rohdaten/04_ESP32S3_Einzelaufrufe.csv) | Z6: jeder einzelne Aufruf auf dem ESP32-S3 (je Messung 50 Runden über die 24 Verifikationsbilder) mit Eingabebereitstellung, Inferenz und Gesamtzeit in Millisekunden sowie Sigmoid-Ausgang und Entscheidung je Objektart auf dem ESP32-S3 und in der PC-Referenz | 50 400 |
| [`05_ESP32S3_Messungen_je_Konfiguration.csv`](5_Rohdaten/05_ESP32S3_Messungen_je_Konfiguration.csv) | Z5 bis Z7: alle Messungen auf dem ESP32-S3 (96 × 96 und 128 × 128, Haupt-, Kreuz-, SRAM- und Fehlerdiffusionsmessungen): Zeiten als Median, 5./95. Perzentil, Minimum und Maximum aus je 1200 Aufrufen; Speicherwerte in Byte | 42 |
| [`06_Kamera_Dauertest_Zyklen.csv`](5_Rohdaten/06_Kamera_Dauertest_Zyklen.csv) | Kamera-Dauertest: alle Zyklen aller Läufe unverändert aus dem Testprotokoll (Zeiten in µs, Ausgaben, Entscheidungen, Summe der Grauwerte, freier Heap) | 51 202 |
| [`07_Vorhersagen_Validierung_je_Bild_und_Seed.csv`](5_Rohdaten/07_Vorhersagen_Validierung_je_Bild_und_Seed.csv) | Methodik: Sigmoid-Ausgang und Entscheidung je Objektart für jedes Validierungsbild, jeden Seed, jede Bildquelle und jedes Verfahren (96 × 96 und 128 × 128); Grundlage der INT8-Präferenz und des Mess-Seeds | 43 200 |
| [`08_PTQ_Diagnose_Vorhersagen_Validierung.csv`](5_Rohdaten/08_PTQ_Diagnose_Vorhersagen_Validierung.csv) | PTQ-Diagnose: Einzelvorhersagen der neu erzeugten PTQ-Exporte (Seed 20262027, 480 Validierungsbilder, drei Kalibrierbedingungen, 4 Bit R und 4 Bit A) | 2880 |
| [`09_Bildstatistik_Kennlinien_und_Wertebereich.csv`](5_Rohdaten/09_Bildstatistik_Kennlinien_und_Wertebereich.csv) | Vorversuch: je 8-Bit-Bild Perzentile, genutzte Stufen, RMSE und begrenzte Pixel für R, A und die Perzentilbereiche (aus den 2400 8-Bit-Bildern des Datensatzes berechnet) | 2400 |
| [`10_ESP32S3_Rechenzeit_Grauwertquantisierung_je_Kamerabild.csv`](5_Rohdaten/10_ESP32S3_Rechenzeit_Grauwertquantisierung_je_Kamerabild.csv) | Rechenzeit der Grauwertquantisierung je Kamerabild, Zielspeicher und Vorschrift (je Bild Mittel aus den Wiederholungen der Firmware) und abweichende Pixel gegenüber der Rechenvorschrift | 240 |
| [`11_ESP32S3_Inferenz_Dauertests.csv`](5_Rohdaten/11_ESP32S3_Inferenz_Dauertests.csv) | Inferenz-Dauertests mit gespeicherten Verifikationsbildern: Zyklen, gemessene Dauer, Startvorgänge, Fehlerereignisse und Statuszeilen je Lauf (die Firmware prüft nur, ob jede Ausgabe endlich ist) | 9 |

## Prüfprotokoll

**Technische Prüfungen:** 211, davon 210 bestanden · 1 Hinweis · 0 Fehler  
**Abdeckung der Ziele:** 28 von 28 Anforderungen erfüllt  
Vollständige Liste: [`6_Pruefprotokoll/pruefungen.csv`](6_Pruefprotokoll/pruefungen.csv)

| Bereich | Prüfung | Ergebnis | Detail |
|---|---|---|---|
| Statistik | Einordnungen (Relevanz/Äquivalenz) identisch | Hinweis | 96 robustness_loss/4bit_round_to_8bit/QAT; 128 8bit_minus_4bit_cut/FP32; 128 4bit_cut_minus_8bit/FP32 |

Geprüfte Bereiche: Modellentwicklung 96 (8), Modellentwicklung 128 (8), Modellentwicklung Fehlerdiffusion (4), Datensatz (5), Statistik (4), Mikrocontroller 96 (8), Mikrocontroller 128 (7), Mikrocontroller Fehlerdiffusion (4), Dauertest (9), Perzentilanalyse (3), 4-Bit-Quantisierung (Rechenregel) (3), Kamera-Dauertest (148), Abdeckung (28).

## Festlegungen

- Änderungen sind immer Ziel minus Referenz in Prozentpunkten (pp), Mittel über fünf Seeds.
- Intervalle: gekreuzter, reskalierter Bootstrap über Testszenen und Seeds (90 % und 95 %); Exact Match deskriptiv.
- Einordnung gegen die vorab festgelegte Relevanzschwelle ±1,0 pp: relevant, nachweisbar, praktisch äquivalent oder nicht entscheidbar (Regel wie in der Methodik der Arbeit).
- Bildquellen: 8 Bit, 4 Bit R (Rundung, q = (15x + 127) // 255, Rückabbildung 17q) und 4 Bit A (Abschneiden der unteren vier Bit, q = x >> 4, Rückabbildung 16q + 8).
- ESP32-S3: Modellartefakte des Messseeds, Median über 1200 Aufrufe, Tensor-Arena im PSRAM, sofern nicht anders angegeben.
- Kamera-Dauertest: Hauptlauf und Wiederholungsläufe mit unveränderter Firmware und Szene; ob ein Lauf bestanden hat, entscheidet das Testprotokoll.

