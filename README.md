# Generative Design Desktop

Ein Python-Desktop-Prototyp für flächenbasierte Topologieoptimierung. Die
Anwendung verbindet eine 3D-Ansicht und Studienverwaltung mit voxelbasierter
FEM, SIMP-Optimierung und der Rückführung des Ergebnisses in ein Dreiecksnetz.

> **Forschungs- und Lernsoftware:** Die Ergebnisse sind kein Festigkeits- oder
> Sicherheitsnachweis. Lastannahmen, Lagerung, Materialdaten, Netzkonvergenz
> und Fertigung müssen unabhängig überprüft werden.

## Funktionen

- STL und OBJ öffnen und exportieren; STEP/STP optional mit CadQuery importieren
  und als facettiertes STEP exportieren.
- Design- und Erhaltungsflächen, Festlager sowie Kräfte, Druck, Drehmomente
  und radiale Lochlasten zuweisen; mehrere Lastfälle getrennt berücksichtigen.
- Flächen einzeln, als zusammenhängende Gruppe, per Lasso, Pinsel oder über
  eine Lochwand auswählen.
- Voxel-FEM und SIMP auf der CPU; optional Extrusionsbedingung,
  2D-Ebenspannungsnäherung und Coarse-to-Fine-Vergleich.
- Varianten vergleichen, Geometrie rekonstruieren, erneut voxelbasiert
  nachrechnen und als vollständiges Projekt speichern.

## Installation und Start

Unter Windows wurde Python 3.13 verwendet. Eine virtuelle Umgebung im
Projektordner anlegen und die Abhängigkeiten installieren:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m generative_design
```

Falls PowerShell die Aktivierung blockiert, kann stattdessen der Interpreter
direkt verwendet werden, z. B. `.\.venv\Scripts\python.exe -m generative_design`.
Für STEP/STP wird zusätzlich CadQuery benötigt:

```powershell
python -m pip install cadquery
```

Das Paket für `import skimage` heißt **`scikit-image`**, nicht `skimage`. Bei
Installationsproblemen mit einer sehr neuen Python-Version empfiehlt sich eine
frische Umgebung mit Python 3.13, für die passende Binärpakete verfügbar sind.
Die Abhängigkeiten, darunter PySide6 und PARDISO/MKL, haben eigene Lizenzen
und Plattformanforderungen; die MIT-Lizenz dieses Projekts ersetzt diese nicht.

## Erste Studie

1. Ein geschlossenes, wasserdichtes Modell öffnen. Die Geometrie wird in
   Millimetern interpretiert.
2. Eine Flächenrolle und ein Auswahlwerkzeug wählen. **Shift gedrückt halten**
   und klicken bzw. ziehen; ohne Shift lässt sich die Kamera bedienen.
3. Designraum, Festlager und Lasten auswählen und jeweils übernehmen.
   Erhaltungsflächen und zusätzliche Lastfälle bei Bedarf ergänzen.
4. Unter „Voxeloptimierung“ Material, Voxelgröße, Designraum-Tiefe,
   Volumenanteil und weitere Einstellungen prüfen. Die Tooltips erläutern
   deren Wirkung.
5. „Optimieren und Variante speichern“ starten. Danach Varianten vergleichen,
   die Warnungen und die FEM-Nachrechnung prüfen und das Ergebnis exportieren.

„Projekt speichern/öffnen“ (`.femproject`) speichert das Originalnetz, die
Studie, Einstellungen, Varianten und Ergebnisse. Die separate
Flächenzuordnung verweist auf eine externe Modelldatei. Projektdateien können
auch den ursprünglichen **lokalen Dateipfad** enthalten; vor einer Weitergabe
zusammen mit Geometrie, Lasten und Ergebnissen auf vertrauliche Inhalte prüfen.

## Hinweise zur Berechnung

- Eine feinere Voxelauflösung bildet kleine Details besser ab, benötigt aber
  deutlich mehr Rechenzeit und Speicher. Das Voxelzellenlimit und die
  RAM-Warnung sind keine Garantie gegen Speichermangel.
- Die Nachbearbeitung verwendet das projizierte Dichtefeld. Bei aktivierter
  Volumenanpassung wird ein passender Isowert gesucht; der Designraum und die
  Erhaltungsgeometrie werden anschließend per Boolean verbunden.
- Für entlang der Extrusionsachse konstante Dichte wird eine 2D-Kontur mit
  Innenkonturen extrudiert, andernfalls wird eine 3D-Isosurface verwendet.
  Konturglättung und Taubin-Glättung können Details verändern. Taubin prüft
  vollständige Schrittpaare und reduziert bei Bedarf die Glättungsstärke;
  ungerade Teilschrittzahlen werden auf ein vollständiges Paar aufgerundet.
- Die einstellbare Taubin-Volumenverlustgrenze bezieht sich auf das gesamte
  Netz vor Taubin und ist unabhängig von der Designraum-Volumentoleranz.
  Wasserdichtheit allein garantiert keinen zusammenhängenden Lastpfad.
- Der 2D-Modus ist eine Näherung für geeignete durchgehend prismatische
  Geometrie und Randbedingungen; bei nicht erfüllten Voraussetzungen wird mit
  entsprechender Meldung 3D verwendet.
- Material-Presets, insbesondere für 3D-Druck, sind Näherungswerte. Die
  Nachprüfung erfolgt auf einem erneut voxelisierten Netz, nicht als
  Tetraeder-FEM auf der exportierten Oberfläche. Kontakte, Nichtlinearität,
  Stabilität und Druckanisotropie werden nicht ausreichend abgebildet.

## Beispiele und Tests

Konsolenbeispiele für eine Studie und eine kleine SIMP-Optimierung:

```powershell
python -m examples.cantilever_bracket
python -m examples.cantilever_topology
```

Die Benchmarks `examples.benchmark_initializers` und
`examples.benchmark_solver_performance` können je nach Einstellung viel
Rechenzeit und Speicher benötigen. Werkzeuge zur Auswertung archivierter
Läufe unter `examples` benötigen eigene Ergebnisdateien; für
`examples.make_result_plots` wird zusätzlich Matplotlib benötigt.

```powershell
python -m pip install pytest
python -m pytest -q
```

## Projektstruktur

- `generative_design/core/` – Studien, Auswahl, Voxelisierung und Netzrückführung
- `generative_design/solver/` – FEM, SIMP, Materialien und Löser
- `generative_design/gui/` – Oberfläche und Optimierungs-Worker
- `generative_design/io/` – Import, Export und Projektdateien
- `generative_design/ml/` – Startwert-Schnittstelle und Coarse-to-Fine
- `examples/` und `tests/` – Beispiele und automatisierte Tests

Lokale Ergebnisarchive in `results/`, virtuelle Umgebungen und eigene Modell-
und Projektdateien sind durch `.gitignore` ausgeschlossen. Sie werden weder
gelöscht noch beim Klonen automatisch bereitgestellt. Vor einer
Veröffentlichung bitte auch bewusst hinzugefügte Dateien, lokale Pfade,
Geometrie und die Rechte an Modellen prüfen. `.gitignore` schützt weder bereits
versionierte Dateien noch Dateien, die ausdrücklich mit `git add -f`
hinzugefügt werden.

## Lizenz

Der Projektcode steht unter der [MIT-Lizenz](LICENSE). Abhängigkeiten und
gegebenenfalls verwendete Modelle unterliegen ihren jeweiligen eigenen
Lizenzen.
