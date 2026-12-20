# Reverse Game of Life

Interaktiver Prototyp der WIPRO-Arbeit von Valentin Vollenweider. Der Prototyp sucht einen Vorgänger für genau einen Life-Schritt und prüft ihn. Die drei CNN-Stufen lassen sich direkt mit der globalen SAT-Suche vergleichen.

## Start unter Windows

1. Den vollständigen Ordner Prototyp auf einem beschreibbaren Laufwerk ablegen. Ein heruntergeladenes ZIP vorher entpacken.
2. Bei der ersten Einrichtung Python 3.11 (64 Bit) mit Tcl/Tk und Python Launcher installieren.
3. Einrichten.bat doppelklicken. Das Skript erstellt im Prototyp-Ordner die Umgebung .venv, installiert die Pakete aus requirements.txt über PyPI und startet einen Selbsttest. Dafür wird Internet benötigt.
4. Start.bat doppelklicken. Nach der Einrichtung läuft die Anwendung offline. Ist bereits ein passendes Python mit allen Paketen vorhanden, genügt Start.bat.

[Handbuch mit drei Vorführbeispielen](Handbuch.html)

## Vorgänger auf 3×3 prüfen

Wähle bei «Brettgrösse» die 3 und bei «Rand» Torus oder Fixed Live. Zeichne das Ziel links ein und klicke auf «SAT global». Auf dem 3×3-Torus sind genau die Ziele mit 0, 4 oder 9 lebenden Zellen erreichbar. Für 3×3 gibt es kein trainiertes CNN. Der Prototyp deaktiviert deshalb «CNN + Reparaturen» auf diesem Brett.

## Zufallsziele

Die Zieldichte ist ein Wunschwert von 0 bis 100 Prozent. Die Anwendung prüft bis zu 4’096 Vorwärtsschritte in Gruppen von 256 und wählt den Treffer mit dem kleinsten Abstand zur gerundeten Zellzahl. Die Kopfzeile zeigt die tatsächliche Dichte. Die Auswahl ist keine Gleichverteilung über alle erreichbaren Ziele.

## Anforderungen und Umfang

Getestet mit Windows, CPython 3.11.9 x64, NumPy 2.4.6, SciPy 1.17.1 und python-sat 1.9.dev15. Der Paketname ist python-sat. Das Modul heisst pysat. CaDiCaL und Glucose sind enthalten. Empfohlen sind mindestens 1280 × 720 nutzbare Bildpunkte. Es braucht weder GPU noch PyTorch, Projektlaufwerk oder Trainingsdaten.

Das Programm verwendet die acht gespeicherten Modelle der Variante C. Quadrate mit 5, 10, 15 oder 20 Zellen pro Seite verwenden das Modell ihrer Grösse. Rechtecke verwenden das 20×20-Modell des betreffenden Rands. Die Gewichte wurden aus den PyTorch-Modellständen exportiert. Eine NumPy-Berechnung gibt die Faltungen mit Leaky ReLU wieder. Eine Ausgabe ab null vor dem Sigmoid entspricht einer Wahrscheinlichkeit ab 0.5. Rundungseffekte nahe der Schwelle sind möglich. Die Oberfläche dient der Demonstration. Zeiten daraus sind nicht mit dem parallelen Messlauf gleichzusetzen.

## Inhalt

- demo.py und engine.py enthalten Oberfläche, Modellauswertung und Vorwärtsprüfung.
- boards.py erzeugt HSLU, kodiert rechteckige SAT-Probleme und prüft die Life-Regel nochmals Zelle für Zelle.
- gol enthält die eingesetzten Projektmodule für Life, SAT und Reparaturen.
- modelle enthält die acht Gewichtssätze und die SHA-256-Prüfsummen der ursprünglichen Modellstände in Herkunft.txt.
- selbsttest.py prüft den direkten CNN-Treffer, die Torus-Reparatur, ein unerreichbares und ein erreichbares SAT-Ziel sowie den Abbruch.
- Die vollständigen Trainings- und Messprogramme sind im Ordner [simulation](../simulation/README.md) enthalten.

## Bei Problemen

Im entpackten Ordner in PowerShell `.\Start.bat test` für den Selbsttest ausführen. Bei einem Installationsfehler Python-Version, Tcl/Tk, Internet und Schreibrechte prüfen. Die Umgebung .venv ist ortsgebunden. Für einen anderen Rechner eine frische Kopie ohne .venv verwenden und Einrichten.bat dort erneut ausführen. Falls eine Richtlinie Batchdateien blockiert, die lokale IT kontaktieren.

Alternativ im Prototyp-Ordner mit Python 3.11 in PowerShell ausführen:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --only-binary=:all: -r requirements.txt
.\.venv\Scripts\python.exe selbsttest.py
.\.venv\Scripts\python.exe demo.py
```
