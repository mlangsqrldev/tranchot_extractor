<p align="center">
  <img src="docs/logo.png" alt="HistMap Extractor Logo" width="180" />
</p>

<h1 align="center">📚 HistMap / Tranchot Extractor — Technical Wiki & Architecture</h1>

<p align="center">
  <strong>AI- & Computer-Vision-basierte Vektorisierung historischer Kartenwerke (Tranchot & von Müffling 1803–1820, Preußische Uraufnahme u. a.) direkt in QGIS 3 & QGIS 4</strong><br/>
  Entwickelt am <strong>Bonn Center for Digital Humanities (BCDH)</strong>, Universität Bonn
</p>

---

## 📑 Inhaltsverzeichnis

1. [Historischer & Kartografischer Kontext](#1-historischer--kartografischer-kontext)
2. [Systemarchitektur & Datenfluss](#2-systemarchitektur--datenfluss)
3. [QGIS 3 & QGIS 4 Plugin-Architektur](#3-qgis-3--qgis-4-plugin-architektur)
4. [Gebäude- & Hofextraktion (`BuildingExtractor`)](#4-gebäude--hofextraktion-buildingextractor)
5. [Kompetitive Landnutzungsklassifikation (`PipetteSampler`)](#5-kompetitive-landnutzungsklassifikation-pipettesampler)
6. [Farbraumnormalisierung & Entgilbung (`ColorEnhancer`)](#6-farbraumnormalisierung--entgilbung-colorenhancer)
7. [Linked Open Data: GOV-Gazetteer & LVR-Vokabular (SKOS)](#7-linked-open-data-gov-gazetteer--lvr-vokabular-skos)
8. [Vollständige Parameter- & Konfigurationsreferenz](#8-vollständige-parameter---konfigurationsreferenz)
9. [Entwicklung, Installation & Qualitätssicherung](#9-entwicklung-installation--qualitätssicherung)

> 📖 **Für Anwender:innen (Historiker:innen, Archäolog:innen, GIS-Praktiker:innen):** Siehe das praxisorientierte **[Benutzerhandbuch (HANDBUCH.md)](HANDBUCH.md)**.  
> 🔬 **Vertiefung Farbnormalisierung:** Siehe [docs/FARBNORMALISIERUNG_UND_GEBAEUDEEXTRAKTION.md](docs/FARBNORMALISIERUNG_UND_GEBAEUDEEXTRAKTION.md).

---

## 1. Historischer & Kartografischer Kontext

Die **Kartenaufnahme der Rheinlande durch Tranchot und von Müffling (1803–1820)** wurde unter französischer militärischer Leitung (Oberst Jean Joseph Tranchot) begonnen und nach 1815 unter preußischer Leitung (Generalmajor Karl von Müffling) vollendet.

| Eigenschaft | Spezifikation |
|---|---|
| **Originalmaßstab** | 1:20.000 (französische Aufnahme) / 1:25.000 (preußische Fortführung & Neuausgabe) |
| **Ziel-KBS (Standard)** | `EPSG:25832` (ETRS89 / UTM Zone 32N) |
| **Typische Auflösung** | ~1,0–1,5 m/Pixel (ca. 300–400 DPI georeferenzierte GeoTIFF-Blätter) |

### Kartografische Signatur-Konventionen (Handkolorierte Aquarell-Lasuren)

| Objektklasse | Historische Signatur | Spektrale & Strukturelle Merkmale |
|---|---|---|
| **Wohn- & Wirtschaftsgebäude** | Karminrot (*Karmin*) | Hoher Rotüberschuss (`R - max(G, B)`), kompakte Rechteck-/Winkelformen, oft geschlossene Vierkant-/Dreiseithöfe mit hellem Innenhof |
| **Monumental- & Steinbauten** | Tiefschwarze Tusche | Kirchen, Kapellen, Klöster, Burgen, Stadttore (`R, G, B < 75`) |
| **Wald & Hangwald** | Grünlasur / Olivgrün | Baumkronen-Signatur, in Höhenlagen mit Böschungsschraffen überlagert |
| **Wiesen & Auen** | Blassgrün / Türkisgrün | Glatte Aquarelllasur entlang von Bach- und Flusstälern |
| **Gewässer (Flüsse, Bäche)** | Preußischblau / Graublau | Niedriger CIE-Lab $b^*$-Wert ($\le 130{,}5$), keine Böschungsschraffen |
| **Weinberge** | Blass-Terrakotta / Schraffur | Feine parallele Terrassenschraffen, klar von gesättigtem Karminrot (Dörfer) getrennt |
| **Kies- & Schotterbänke** | Ocker + feine Punktierung | Gleithänge an Flüssen; warmes Ocker (`R > G`, $a^* > 129$) |
| **Ackerland & Wege** | Unkoloriertes Pergament | Neutral-helles Papier, häufig durch Alterung vergilbt |

---

## 2. Systemarchitektur & Datenfluss

```mermaid
flowchart LR
    subgraph Input["1. Karteneingabe (QGIS)"]
        TIF["Georeferenziertes GeoTIFF<br/>(EPSG:25832)"]
        ROI["Interaktives ROI-Polygon<br/>(Map Tools)"]
        STAMPS["Pipette / Polygon-Stempel<br/>(Multi-Nuancen)"]
    end

    subgraph Pre["2. Vorverarbeitung"]
        NORM["ColorEnhancer<br/>Globale Pergament-Entgilbung<br/>(LAB-Weißabgleich)"]
    end

    subgraph Core["3. Extraktions-Engines (tranchot_extractor)"]
        BLD["BuildingExtractor<br/>Rotüberschuss + Distanz-Opening<br/>+ Innenhof-Subtraktion"]
        LU["PipetteSampler<br/>Hachure-Deconvolution + CIE-Lab<br/>Mahalanobis + Textur + Gates"]
        TXT["TextExtractor<br/>OCR / Toponyme"]
    end

    subgraph Post["4. Topologie & LOD-Anreicherung"]
        TOPO["Rekursives Polygon-Flattening<br/>(make_valid / Non-Overlap)"]
        LOD["GOV-Gazetteer &<br/>LVR-Siedlungstypen (SKOS-URI)"]
        STYLE["QGIS-Layer & Stildatenbank<br/>(symbology-style.db)"]
    end

    TIF --> NORM
    TIF --> BLD
    TIF --> LU
    NORM -.-> BLD
    NORM -.-> LU
    ROI --> BLD
    ROI --> LU
    STAMPS --> LU
    BLD --> TOPO
    LU --> TOPO
    TXT --> TOPO
    TOPO --> LOD --> STYLE
```

### Repository-Struktur

```text
tranchot_extractor/
├── docs/
│   └── logo.png                      # Projekt-Logo (BCDH / HistMap Extractor)
├── tranchot_qgis_plugin/             # Natives QGIS 3 & QGIS 4 Plugin
│   ├── __init__.py                   # QGIS Entry Point (classFactory) + SafeStream-Guard
│   ├── metadata.txt                  # Plugin-Metadaten (QGIS 3.28 – 4.99)
│   ├── plugin.py                     # Toolbar, Menüs, Qt5/Qt6-sicherer Lifecycle
│   ├── dockwidget.py                 # Hauptpanel (4 Tabs, Live-Preview, Map Tools)
│   ├── map_tools.py                  # ROI-Polygon, Pipette, Gazetteer-Pick, Stempel-Tools
│   ├── tasks.py                      # Asynchrone QgsTask-Worker (Building, LandUse, Text)
│   ├── symbology-style.db            # QGIS-Stildatenbank im Stil historischer Atlanten
│   └── resources/
│       ├── icon.png                  # Toolbar- & Menü-Icon
│       ├── gazeteer_gov.geojson      # Historischer GOV-Ortsnamensdatensatz
│       └── siedlungstypen_lvr_vokabular.csv  # LVR-Siedlungstypen mit SKOS-URIs
├── tranchot_extractor/               # Kernbibliothek (Python)
│   ├── config.py                     # Zentrale Dataclasses (BuildingConfig, LandUseConfig, ...)
│   ├── preprocessing/
│   │   └── color_enhancer.py         # Globale Pergament-Schätzung & Entgilbung
│   └── extractors/
│       ├── building_extractor.py     # Gebäude- & Innenhof-Extraktion
│       ├── pipette_sampler.py        # Kompetitive Multi-Nuancen-Landnutzungs-Engine
│       ├── landuse_extractor.py      # Standalone Landnutzungs-Fallback
│       ├── road_extractor.py         # Wegenetz-Extraktion
│       └── text_extractor.py         # Toponym-OCR
├── install_to_qgis.py                # Auto-Linker (Directory Junction) für QGIS 4 & QGIS 3
├── WIKI.md                           # Diese technische Dokumentation
└── HANDBUCH.md                       # Praxis-Handbuch für Historiker:innen
```

---

## 3. QGIS 3 & QGIS 4 Plugin-Architektur

Das Plugin ist vollständig kompatibel mit **QGIS 3.28+ (PyQt5 / Qt 5.15)** und **QGIS 4.x (PyQt6 / Qt 6.11)**:

- **Scoped Qt6-Enums:** Alle Qt-Enums nutzen die explizite Scoped-Syntax (`Qt.DockWidgetArea.RightDockWidgetArea`, `QMessageBox.ButtonRole.ActionRole`, `box.exec()`), die in PyQt5 ≥ 5.15 und PyQt6 identisch funktioniert.
- **Sichere Pfad-Auflösung über Windows-Junctions:** `dockwidget.py` und `tasks.py` lösen den Backend-Pfad über `os.path.realpath(__file__)` auf und prüfen gezielt auf `tranchot_extractor/__init__.py`, sodass symbolische Links/Junctions niemals durch Nachbarordner überschattet werden.
- **Qt6-sicherer Plugin-Lifecycle:** `plugin.py` nutzt kein unsicheres In-Place-`importlib.reload` auf laufenden `QDockWidget`-Instanzen (vermeidet `Access violation - no RTTI data` unter PyQt6/SIP).
- **Non-blocking Threading:** Schwere Extraktionen laufen als `QgsTask` (`BuildingExtractionTask`, `LandUseExtractionTask`, `TextExtractionTask`) im Hintergrundthread; QGIS-Layer werden erst thread-sicher im Hauptthread (`finished()`) erzeugt.

---

## 4. Gebäude- & Hofextraktion (`BuildingExtractor`)

Die Gebäude-Pipeline in [`building_extractor.py`](tranchot_extractor/extractors/building_extractor.py) arbeitet in fünf klar getrennten Stufen:

1. **Karminrot-Bandpass-Segmentierung:**
   - Berechnet den normalisierten Rotüberschuss $\text{red\_excess} = R - \max(G, B)$ und das Rotverhältnis $\text{red\_ratio} = \frac{R}{0{,}5(G + B) + \varepsilon}$ in Kombination mit einem breiten Rot-Farbtonfenster ($H \le 25 \lor H \ge 155$, $S \ge 3$).
   - Standardwerte: `min_red_excess = 24.0`, `max_red_excess = 255.0` (unterdrückt braune Sepia-Baumsignaturen und Heckenpunkte effektiv).
2. **Euklidischer Wandstärken-Filter (`min_building_thickness_px`):**
   - Bei `min_building_thickness_px <= 1.0`: keine Öffnung — feinste 1–2 px Hofmauern und Nebengebäude bleiben erhalten.
   - Bei `min_building_thickness_px > 1.0`: exakte euklidische Öffnung via `cv2.distanceTransform` mit Radius $r = \frac{\text{thickness}}{2}$, auf die Originalmaske geklemmt. Monoton und ohne Konturverformung dicker Baukörper.
3. **Pixelgenaue Flächenfilterung (`min_building_area_px`):**
   - Verwendet das Pick-korrigierte Flächenmaß $A_{\text{px}} = \text{contourArea} + 0{,}5 \cdot \text{arcLength} + 1{,}0$ (mit Guard `contourArea > 0`), sodass kleine $3 \times 3$-Gebäude (9 px) nicht durch `cv2.contourArea = 4.0` fälschlich verworfen werden.
4. **Innenhof-Subtraktion (`preserve_courtyards`):**
   - `cv2.RETR_CCOMP` erkennt geschlossene Innenhöfe (Vierkant- und Dreiseithöfe) als Kind-Konturen (`h_elem[2]`) ab `40 px²` Außenfläche und subtrahiert sie topologisch sauber als Donut-Polygone.
5. **Rekursives `make_valid`-Flattening:**
   - `_extract_valid_polygons(geom)` entpackt rekursiv `Polygon`, `MultiPolygon` und verschachtelte `GeometryCollection`-Objekte, sodass selbstberührende Konturen nach `make_valid()` oder `.difference()` niemals still verloren gehen.

---

## 5. Kompetitive Landnutzungsklassifikation (`PipetteSampler`)

Die Landnutzungs-Engine in [`pipette_sampler.py`](tranchot_extractor/extractors/pipette_sampler.py) kombiniert **Schraffen-Dekonvolution**, **Mahalanobis-Distanzen im CIE-Lab-Farbraum**, **kartografische Plausibilitäts-Gates** und **strikte Non-Overlap-Topologie**:

### Algorithmische Pipeline

1. **Auflösungsskalierung & Parität:**
   - Große Kartenblätter (> 2.400 px) werden intern auf max. 2.400 px herunterskaliert; `external_scale_factor` sorgt dafür, dass Live-Preview und `LandUseExtractionTask` exakt im selben nativen Pixelmaßstab arbeiten (< 2 % Differenz bei 4.800×4.800 px).
2. **Cartographic Hachure Deconvolution:**
   - Schwarze und sepiafarbene Tusche-Schraffen (Böschungsschraffen, Beschriftungen) werden erkannt und über eine $5 \times 5$-Dilatation mit der darunterliegenden Aquarelllasur aufgefüllt (`pigment_rgb`).
3. **Kompetitives $\arg\min$ über alle aktiven Klassen + Baselines:**
   - Index `0`: Neutrales Pergament (`d_paper`), Index `1`: Unkolorierte Böschungsschraffen (`d_relief_slope`), Index `2..N+1`: aktive Landnutzungsklassen.
   - Distanz pro Stempel $s$ einer Klasse:
     $$d_{\text{col}} = \sqrt{\left(\frac{L - \mu_L}{\sigma_L \cdot \tau}\right)^2 + \left(\frac{a^* - \mu_a}{\sigma_a \cdot \tau}\right)^2 + \left(\frac{b^* - \mu_b}{\sigma_b \cdot \tau}\right)^2}$$
     $$d_{\text{total}} = d_{\text{col}} + w_{\text{tex}} \cdot \left(0{,}35 \cdot \frac{|E_{\text{tex}} - \mu_{\text{tex}}|}{\sigma_{\text{tex}}} + 0{,}20 \cdot \frac{|C_{\text{dir}} - \mu_{\text{dir}}|}{\sigma_{\text{dir}}}\right)$$
   - **Target-Only-Modus (`output_class_ids`):** Auch wenn nur eine Zielklasse exportiert wird, läuft der $\arg\min$-Wettbewerb über **alle** aktiven Klassen — dadurch bleibt das Ergebnis 1:1 identisch zur Multi-Class-Extraktion und die Zielklasse „frisst“ keine Nachbarklassen.
4. **Kartografische Plausibilitäts-Gates (auf Tranchot-Blättern kalibriert):**
   - **Gewässer (`gate_water`):** $b^* \le 130{,}5 \land B \ge R + 2 \land \text{hatch\_density} \le 0{,}12$ — trennt Flüsse sauber von Wiesen und schraffierten Hängen.
   - **Wiesen (`has_meadow_wash`):** $a^* \le 126{,}5 \land 132{,}0 \le b^* \le 146{,}0 \land G \ge B + 8$ — verhindert Fluss-Verwechslungen.
   - **Wald (`has_forest_wash`):** Klassisches Grün + Oliv-Hangwald ($a^* \le 129{,}0 \land R \le G + 18 \land L \le 185{,}0$) — trennt Wald sauber von ockerfarbenen Fluss-Kiesbänken.
   - **Weinberge (`gate_vineyard`):** Schließt gesättigte karminrote Dorfgebäude & Chausseen (`~is_carmine_building`) explizit aus.
   - **Dynamische User-Gates:** Sobald Benutzer eigene Stempel setzen (`cx != 0` oder `cy != 0`), wird das Gate automatisch um die gestempelte LAB-Verteilung erweitert.
5. **Strikte Non-Overlap-Topologie (Step 8):**
   - Prioritätsreihenfolge `water → forest → vineyard → meadow → garden → gravel`. Höhere Klassen werden exakt von niedrigeren subtrahiert → **0,0000 px² Überlappung** zwischen Klassen, rekursiv entpackt via `_extract_valid_polygons`.

---

## 6. Farbraumnormalisierung & Entgilbung (`ColorEnhancer`)

Historische Kartenblätter weisen starke lokale Vergilbung (Papieralterung) auf. `ColorEnhancer` schätzt den globalen Pergament-Weißpunkt des gesamten Kartenblatts aus einem Thumbnail und normalisiert das Blatt kachelweise (`2048×2048 px`) als georeferenziertes LZW-GeoTIFF im lokalen Cache (`%TEMP%/tranchot_norm_cache`). Im Plugin lässt sich global zwischen **Original (Aged)** und **Normalized (De-yellowed)** umschalten.

---

## 7. Linked Open Data: GOV-Gazetteer & LVR-Vokabular (SKOS)

- **GOV-Gazetteer (`resources/gazeteer_gov.geojson`):** Ermöglicht direkte Zuordnung von Siedlungs-ROIs zu historischen Ortsnamen, GOV-IDs und Koordinaten per Kartenklick (`GazetteerPickMapTool`) oder Suchfeld.
- **LVR-Siedlungstypen (`resources/siedlungstypen_lvr_vokabular.csv`):** Kontrolliertes Vokabular (z. B. *Weiler, Haufendorf, Straßendorf, Einzelhof, Vierkanthof, Burg, Kloster*) inklusive persistenter **SKOS-URIs** im Attributfeld `type_uri`.

---

## 8. Vollständige Parameter- & Konfigurationsreferenz

### Gebäude-Parameter (`BuildingConfig` / Tab 1)

| Parameter (`config.py`) | UI-Regler | Bereich | Default | Wirkung |
|---|---|---|---|---|
| `min_red_excess` | Lower Threshold (Min) | `5 – 150` | `24` | Minimale Rot-Dominanz; höher = strenger (filtert Sepia/Hecken) |
| `max_red_excess` | Upper Threshold (Max) | `30 – 255` | `255` | Maximale Rot-Dominanz (`min <= max` gekoppelt) |
| `min_building_thickness_px` | Minimum Wall Thickness | `0.4 – 5.0 px` | `1.5 px` | Euklidische Mindest-Wandstärke (filtert dünne Linien/Striche) |
| `min_building_area_px` | Minimum Building Area | `2 – 200 px` | `15 px` | Minimale Gebäudefläche (Pick-korrigiert) |
| `preserve_courtyards` | Subtract Courtyards | Checkbox | `True` | Innenhöfe als Donut-Löcher aussparen |
| `enable_black_buildings` | Capture Black Buildings | Checkbox | `False` | Schwarze Monumentalbauten (Kirchen, Burgen) miterfassen |

### Landnutzungs-Parameter (`PipetteSampler` / Tab 2)

| Parameter | UI-Regler | Bereich | Default | Wirkung |
|---|---|---|---|---|
| `tolerance` | Color Tolerance (ΔE) | `10 – 80` | `24` | Skalierung des Mahalanobis-Farbradius |
| `texture_weight` | Texture Filter | `0.0 – 2.5` | `0.0` | Gewichtung von Laplacian-Textur & Richtungskohärenz (`0.0` = reine Farbe, höher = strenger texturselektiv) |
| `closing_kernel_px` | Gap Closing | `4 – 60 px` | `18 px` | Morphologisches Schließen von Lücken (Brücken, Beschriftungen, Baumkronen) |
| `min_area_px` | Minimum Area | `5 – 100.000 px` | klassenspez. (`15–200`) | Minimale Polygonfläche im nativen Kartenmaßstab |

---

## 9. Entwicklung, Installation & Qualitätssicherung

### Live-Installation in QGIS 3 & QGIS 4
```powershell
python install_to_qgis.py
```
Das Skript erstellt automatisch eine **Directory Junction** (`tranchot_qgis`) in allen gefundenen QGIS-3- und QGIS-4-Profilen und registriert `tranchot_extractor` per `pip install --user --no-deps -e .` in den jeweiligen QGIS-Python-Umgebungen.

### Abhängigkeiten (in QGIS Python)
- **Kern (Gebäude & Landnutzung):** `numpy`, `opencv-python`, `shapely`, `scipy`, `scikit-image`, `geopandas`, `osgeo.gdal`
- **Optional (Toponym-OCR):** `easyocr`
