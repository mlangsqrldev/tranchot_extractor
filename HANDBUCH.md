<p align="center">
  <img src="docs/logo.png" alt="HistMap Extractor Logo" width="160" />
</p>

<h1 align="center">📖 Benutzerhandbuch — HistMap Extractor für QGIS</h1>

<p align="center">
  <strong>Praxis-Leitfaden für Historiker:innen, Archäolog:innen und Historische Geograf:innen</strong><br/>
  Bonn Center for Digital Humanities (BCDH), Universität Bonn
</p>

---

## Inhaltsverzeichnis

1. [Wofür ist der HistMap Extractor gedacht?](#1-wofür-ist-der-histmap-extractor-gedacht)
2. [Installation & Einrichtung in QGIS 3 und QGIS 4](#2-installation--einrichtung-in-qgis-3-und-qgis-4)
3. [Vorbereitung: Kartenblatt laden & optional entgilben](#3-vorbereitung-kartenblatt-laden--optional-entgilben)
4. [Arbeitsablauf 1: Siedlungen, Gebäude & Hofanlagen vektorisieren](#4-arbeitsablauf-1-siedlungen-gebäude--hofanlagen-vektorisieren)
5. [Arbeitsablauf 2: Kulturlandschaft & Landnutzung extrahieren](#5-arbeitsablauf-2-kulturlandschaft--landnutzung-extrahieren)
6. [GOV-Gazetteer & LVR-Siedlungstypen (SKOS) zuweisen](#6-gov-gazetteer--lvr-siedlungstypen-skos-zuweisen)
7. [Export, Symbolik & Weiterverarbeitung](#7-export-symbolik--weiterverarbeitung)
8. [Quellenkritik & Methodische Hinweise für wissenschaftliche Arbeiten](#8-quellenkritik--methodische-hinweise-für-wissenschaftliche-arbeiten)
9. [Häufige Fragen & Problemlösung (FAQ)](#9-häufige-fragen--problemlösung-faq)

---

## 1. Wofür ist der HistMap Extractor gedacht?

Der **HistMap Extractor** unterstützt die halbautomatische Vektorisierung handkolorierter historischer Kartenwerke des 18.–20. Jahrhunderts — insbesondere der **Tranchot- und von Müffling-Aufnahme der Rheinlande (1803–1820)** — direkt in **QGIS**.

Typische Forschungsfragen, die das Werkzeug beschleunigt:
- **Siedlungs- und Hofmorphologie:** Erfassung von Hausgrundrissen, geschlossenen Vierkant- und Dreiseithöfen (inkl. ausgesparter Innenhöfe) sowie Berechnung überbauter Siedlungsflächen (m² / ha).
- **Historische Kulturlandschaftsanalyse:** Kartierung von Waldflächen, Wiesen/Auen, Fließgewässern, Weinbergen, Gärten und Kies-/Schotterbänken um 1805–1820.
- **Nachnutzbare DH-Forschungsdaten:** Anreicherung der Vektordaten mit standardisierten **GOV-Ortsnamen** und **LVR-Siedlungstypen (SKOS-URIs)**.

> 💡 **Grundprinzip:** Historische Kartenblätter sind handkolorierte Unikate. Das Plugin arbeitet daher als **interaktives Assistenzsystem mit Live-Vorschau** — Sie kontrollieren das Ergebnis jederzeit visuell über dem historischen Kartenblatt.

---

## 2. Installation & Einrichtung in QGIS 3 und QGIS 4

### Voraussetzungen
- **QGIS 3.28+** oder **QGIS 4.x** (getestet mit QGIS 3.42 und QGIS 4.2.3)
- Georeferenzierte historische Kartenblätter als **lokales GeoTIFF** (z. B. `EPSG:25832`)

### Schritt-für-Schritt-Installation
1. Öffnen Sie ein Terminal im Repository-Verzeichnis `tranchot_extractor` und führen Sie aus:
   ```powershell
   python install_to_qgis.py
   ```
   Das Skript verknüpft das Plugin automatisch in Ihren QGIS-Profilen (`QGIS4` und `QGIS3`) und registriert die benötigte Python-Bibliothek.
2. **Starten Sie QGIS neu.**
3. Öffnen Sie im Menü **Erweiterungen → Erweiterungen verwalten und installieren → Installiert** und setzen Sie den Haken bei **HistMap Extractor**.
4. Klicken Sie in der Werkzeugleiste auf das **HistMap Extractor**-Icon (oder Menü **Raster → HistMap Extractor**). Das Bedienpanel öffnet sich rechts als andockbares Fenster.

---

## 3. Vorbereitung: Kartenblatt laden & optional entgilben

1. Ziehen Sie Ihr georeferenziertes **GeoTIFF-Kartenblatt** in das QGIS-Projekt.
2. Wählen Sie das Kartenblatt ganz oben im HistMap-Extractor-Panel im Dropdown **Active Historical Map Sheet** aus.
3. **Optional — Entgilbung (*Normalized*):**
   - Stark vergilbte oder abgedunkelte Blätter lassen sich über den Umschalter **✨ Normalized (De-yellowed)** global weißabgleichen.
   - Das Originalblatt bleibt dabei unverändert — es wird lediglich eine normalisierte Ansichtsebene erzeugt, zwischen der Sie jederzeit umschalten können.

---

## 4. Arbeitsablauf 1: Siedlungen, Gebäude & Hofanlagen vektorisieren

Wechseln Sie in den Reiter **🏛️ Buildings & Settlements**.

### Schritt 1: Siedlungsbereich (ROI) einzeichnen
- Klicken Sie auf **Draw Settlement Polygon (ROI)**.
- Umfahren Sie das Dorf oder den Weiler per **Linksklick** auf dem Kartenfenster.
  - `Rücktaste` löscht den letzten Punkt.
  - `Rechtsklick` oder `Doppelklick` schließt das Polygon ab.
  - `Esc` bricht den Vorgang ab.
- **Warum ein ROI wichtig ist:** Ohne Eingrenzung werden auch rötliche Chausseen, Gemarkungsgrenzen oder rote Signaturen weit außerhalb des Ortes mitgescannt.

### Schritt 2: Live-Vorschau prüfen & Regler feinjustieren
Sobald der ROI gezeichnet ist, zeigt die **Live-Vorschau** die erkannten Gebäude direkt über der Karte an.

| Regler | Standard | Empfehlung aus der Praxis |
|---|---|---|
| **🔴 Lower Threshold (Min)** | `24` | **Niedriger (15–20):** bei stark ausgeblichenen Blättern. **Höher (26–35):** wenn braune Hecken, Baumsignaturen oder Sepia-Wege fälschlich als Häuser erscheinen. |
| **🔴 Upper Threshold (Max)** | `255` | Im Normalfall auf `255` belassen. |
| **Minimum Wall Thickness (px)** | `1.5 px` | Filtert feine 1-px-Konturlinien und Baumstriche aus. Für extrem filigrane Gartenmauern auf `0.6–1.0` senken. |
| **Minimum Building Area (px)** | `15 px` | Unterdrückt kleine Scan-Artefakte. Bei sehr kleinen Schuppen auf `8–10` senken, bei starkem Rauschen auf `20–30` erhöhen. |
| **Subtract Courtyards** | ✅ Aktiv | **Unbedingt aktiviert lassen** für rheinische Vierkant- und Dreiseithöfe — spart Innenhöfe als saubere Donut-Polygone aus. |
| **Capture Monumental Black Buildings** | ☐ Aus | Aktivieren, wenn Kirchen, Klöster oder Burgen in tiefschwarzer Tusche mit erfasst werden sollen. |

### Schritt 3: Finale Extraktion ausführen
- Klicken Sie auf **Extract Buildings**.
- Im Hintergrund entsteht ein neuer Vektorlayer (EPSG:25832) mit allen Gebäuden, Innenhöfen und Attributen (`id`, `area_m2`, `perimeter_m`, `compactness`, `orientation`, `settlement`, `type_uri`).

---

## 5. Arbeitsablauf 2: Kulturlandschaft & Landnutzung extrahieren

Wechseln Sie in den Reiter **🌲 Land Use**.

### Schritt 1: Arbeitsbereich (Scope) wählen
- **Drawn Area (ROI):** Nur innerhalb eines gezeichneten Polygons (ideal für schnelle Tests oder einzelne Gemarkungen).
- **Current View:** Aktueller Bildschirmausschnitt im QGIS-Kartenfenster.
- **Full Map Sheet:** Komplettes Kartenblatt.

### Schritt 2: Zielklasse wählen & Standardergebnis prüfen
Die 6 verfügbaren Klassen sind:
- 🌲 **Forest & Woodland** (Wald, Hangwald, Buschwerk)
- 🌱 **Meadow & Pasture** (Wiesen, Auen, Grünland)
- 💧 **Water Bodies** (Flüsse, Bäche, Mühlgräben, Teiche)
- 🏡 **Gardens & Village Plots** (Dorfgärten, Nutzkulturen)
- 🍇 **Vineyards & Slopes** (Weinberge / Rebhänge)
- 🏖️ **Gravel & Sandbars** (Kies- und Schotterbänke — standardmäßig deaktiviert; bei Bedarf aktivieren oder direkt abstempeln)

> 💡 **Tipp zu „Extract ONLY selected Target Class“:** Selbst wenn diese Option aktiv ist, konkurrieren im Hintergrund alle aktiven Klassen gegeneinander — so erhalten Sie eine saubere Einzelebene, ohne dass z. B. Wald versehentlich Wiesen oder Pergament schluckt.

### Schritt 3: Blatt-spezifisches Abstempeln (Pipette / Polygon-Sampling)
Da die Aquarellfarben von Blatt zu Blatt variieren, liefern **1–3 eigene Farb-Stempel** oft das beste Ergebnis:
1. Wählen Sie unter *Target Class* die gewünschte Klasse (z. B. *Forest* oder *Gravel*).
2. Klicken Sie auf **Sample Nuance (Stamp)** (Punkt-Stempel) oder **Draw Sample Polygon** (Flächen-Stempel) und klicken Sie direkt in typische Bereiche der Karte (z. B. schattiger Hangwald + heller Laubwald).
3. Mit `Rechtsklick` oder `Esc` beenden Sie das Stempeln. Die Live-Vorschau aktualisiert sich sofort.

### Schritt 4: Regler für das Feintuning
| Regler | Standard | Wirkung |
|---|---|---|
| **Color Tolerance (ΔE)** | `24` | Höher = akzeptiert größere Farbabweichungen innerhalb einer Klasse (z. B. ausgeblichene Lasur). |
| **Texture Filter** | `0.0` | `0.0` = reine Farberkennung (höchste Vollständigkeit). Höhere Werte (`0.5–1.5`) filtern gezielt nach passender Oberflächenstruktur (z. B. Baumkronen-Signatur vs. glatte Fläche). |
| **Gap Closing (px)** | `18 px` | Schließt Lücken durch Beschriftungen, Brücken oder Wege innerhalb zusammenhängender Wald- oder Flussflächen. |
| **Minimum Area (px)** | klassenspez. | Entfernt kleine Splitterpolygone (für schmale Bäche bis `5 px` einstellbar). |

---

## 6. GOV-Gazetteer & LVR-Siedlungstypen (SKOS) zuweisen

Für eine normierte historische Dokumentation können Sie jedem extrahierten Siedlungslayer direkt Metadaten zuweisen:
1. **GOV-Ortsname:** Klicken Sie im Gebäude-Tab auf den Gazetteer-Picker und wählen Sie den Ort direkt auf der Karte (oder per Suche). Der historische Ortsname wird automatisch in das Attribut `settlement` übernommen.
2. **LVR-Siedlungstyp:** Wählen Sie im Dropdown den passenden historischen Siedlungstyp (z. B. *Haufendorf*, *Straßendorf*, *Einzelhof*, *Weiler*). Die zugehörige **SKOS-URI** wird automatisch im Feld `type_uri` gespeichert und macht Ihre Daten interoperabel mit Linked-Open-Data-Repositorien.

---

## 7. Export, Symbolik & Weiterverarbeitung

- **Speichern:** Da extrahierte Layer zunächst als temporäre QGIS-Memory-Layer angelegt werden, speichern Sie abgeschlossene Ergebnisse per Rechtsklick auf den Layer → **Exportieren → Objekte speichern als… → GeoPackage (`.gpkg`)** oder **GeoJSON**.
- **Historische Symbolik:** Über die mitgelieferte Stildatenbank `symbology-style.db` stehen vorkonfigurierte Signaturen im Stil historischer Atlanten bereit.
- **Nachbearbeitung in QGIS:** Mit den regulären QGIS-Digitalisierwerkzeugen (Knotenwerkzeug, Polygon teilen/verschmelzen) können einzelne verschmolzene Häuserzeilen oder Randbereiche in Sekunden verfeinert werden.

---

## 8. Quellenkritik & Methodische Hinweise für wissenschaftliche Arbeiten

Für belastbare historische und archäologische Auswertungen empfiehlt sich folgende Praxis:

1. **Fläche vs. Gebäudezahl:** Im Maßstab 1:25.000 liegen benachbarte Häuser oft nur 1–2 Pixel auseinander und können zu Baukörper-Riegeln verschmelzen. Die **überbaute Gesamtfläche (m²/ha)** ist bereits sehr verlässlich; für **Hausstellen- oder Einwohner-Schätzungen** sollten verschmolzene Zeilen kurz visuell geprüft und ggf. getrennt werden.
2. **Gealterte vs. normalisierte Blätter:** Dokumentieren Sie in Ihrem Forschungsprojekt, ob Sie auf dem Original-Scan oder auf der normalisierten Ansicht gearbeitet haben.
3. **Parameter protokollieren:** Notieren Sie für jede Gemarkung/Blattnummer kurz die verwendeten Reglerwerte (z. B. `min_red=24, thick=1.5, area=15`), damit die Extraktion für Dritte nachvollziehbar bleibt.
4. **Topologische Konsistenz:** Alle extrahierten Landnutzungsklassen sind durch das Plugin garantiert **überlappungsfrei** — Flächensummen (z. B. Waldanteil vs. Wiesenanteil einer Gemarkung in Hektar) lassen sich direkt ohne Doppelzählungen auswerten.

---

## 9. Häufige Fragen & Problemlösung (FAQ)

**Das Plugin erscheint nach der Installation nicht in QGIS.**
- Prüfen Sie unter *Erweiterungen → Installiert*, ob der Haken bei *HistMap Extractor* gesetzt ist, und starten Sie QGIS einmal komplett neu.

**Bei der Gebäude-Extraktion werden viele kleine Punkte in Gärten/Wäldern markiert.**
- Erhöhen Sie **Lower Threshold (Min)** auf `24–30`, **Minimum Wall Thickness** auf `1.5` und **Minimum Building Area** auf `15–20`, und zeichnen Sie unbedingt ein **Settlement-ROI** um das Dorf.

**Eine bestimmte Landnutzungsklasse (z. B. Kiesbank oder ausgeblichene Wiese) wird kaum erkannt.**
- Nutzen Sie das **Stamp-** oder **Polygon-Sampling-Werkzeug** und setzen Sie 1–3 Stempel direkt in den gewünschten Bereich des aktuellen Kartenblatts — das Plugin passt das Farb-Gate dann dynamisch an die Blattfärbung an.

**Live-Vorschau und finales Ergebnis sehen leicht unterschiedlich aus?**
- Beide nutzen denselben nativen Pixelmaßstab (`external_scale_factor`). Beachten Sie nur, dass bei der finalen Extraktion zusätzlich eventuell bereits vorhandene Landnutzungslayer im Projekt als Hindernisse abgezogen werden, um Überlappungen zu vermeiden.
