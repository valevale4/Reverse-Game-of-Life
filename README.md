# Reverse Game of Life

**Valentin Vollenweider · Wirtschaftsprojekt 2026 · Hochschule Luzern – Informatik**

Aus einem Zielbrett soll ein Vorgänger entstehen, der nach genau einem Schritt von Conway’s Game of Life das Ziel ergibt. Mehrere Vorgänger können gültig sein. Im Projekt vergleiche ich einen SAT-Solver mit einem Faltungsnetz (CNN). Zusätzlich prüfe ich, wie oft eine Zellkorrektur und eine kurze lokale SAT-Suche die Vorschläge des CNN verbessern.

[Prototyp starten](#prototyp-unter-windows-starten) · [Ergebnisse prüfen](#ergebnisse-prüfen) · [Bericht und Daten](Abbildungen/README.md) · [Versuche wiederholen](simulation/README.md) · [Rohdaten](Rohdaten/README.md)

## Prototyp unter Windows starten

1. Das Repository lokal speichern. Bei einem ZIP-Download zuerst alles entpacken. Für die Vorführung genügt der vollständige Ordner [Prototyp](Prototyp/).
2. Python 3.11 (64 Bit) mit Tcl/Tk und Python Launcher installieren.
3. Im Ordner `Prototyp` einmal **Einrichten.bat** ausführen. Die Einrichtung lädt die Pakete und startet den Selbsttest.
4. Anschliessend **Start.bat** öffnen. Die acht Modelle sind enthalten. Der Prototyp funktioniert nach der Einrichtung offline und benötigt weder GPU noch PyTorch.

Für das abgebildete Beispiel **Fixed Live**, zwei freie Spalten zwischen den Buchstaben und eine freie Zelle am Rand wählen. **Schriftzug laden** und anschliessend **CNN + Reparaturen** anklicken. Das CNN findet für dieses 7×20-Brett bereits im ersten Durchlauf einen gültigen Vorgänger.

![HSLU als Ziel, CNN-Vorgänger und Kontrollschritt unter Fixed Live](Abbildungen/Abb_53.png)

Das [Kurzhandbuch](Prototyp/Handbuch.html) lässt sich lokal im Browser öffnen. Die [Anleitung zum Prototyp](Prototyp/README.md) beschreibt weitere Beispiele und die Installation ohne Batchdateien.

## Ergebnisse prüfen

Für die Prüfung der gespeicherten Ergebnisse genügen Python 3.11, NumPy und SciPy. Die folgenden PowerShell-Befehle im Hauptordner ausführen. Sie verwenden eine eigene Python-Umgebung und lassen die Messdaten unverändert.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r simulation/requirements_bruteforce.txt
.\.venv\Scripts\python.exe simulation/pruefen.py --sat
```

Wer den Prototyp bereits eingerichtet hat, kann stattdessen direkt `.\Prototyp\.venv\Scripts\python.exe simulation/pruefen.py --sat` verwenden.

Das [Prüfprogramm](simulation/pruefen.py) kontrolliert die Herkunft der Modellstände, die Brute-Force-Vergleichsprotokolle und die gemeinsamen Testfälle. Es berechnet einen exakten Life-Schritt für die gespeicherten CNN-Vorschläge, die Korrekturen und die HSLU-Versuche. Mit `--sat` prüft es zusätzlich die gespeicherten SAT-Treffer direkt aus den ZIP-Dateien. Es trainiert keine Modelle und startet keine neue Suche.

## SAT und CNN im Vergleich

Alle Verfahren erhalten dieselben **25’020 erreichbaren Testziele** auf 5×5-, 10×10-, 15×15- und 20×20-Brettern. Auf dem Torus schliessen die gegenüberliegenden Seiten aneinander an. Bei Fixed Live sind alle Zellen ausserhalb des Bretts dauerhaft lebendig.

| Verfahren | Vollständig gelöst | Lösungsquote | Richtige Zielzellen | Mittlere Zeit pro Brett |
|---|---:|---:|---:|---:|
| CNN | 8’400 | 33.57 % | 97.13 % | 0.958 ms |
| CNN + Zellkorrektur | 9’911 | 39.61 % | 97.98 % | 1.278 ms |
| CNN + Zellkorrektur + lokale SAT-Suche | 14’445 | 57.73 % | 98.19 % | 23.517 ms |
| Globale SAT-Suche | 24’952 | 99.73 % | – | 926.505 ms |

Ein Brett gilt erst als gelöst, wenn nach einem Life-Schritt jede Zielzelle stimmt. Die Zellgenauigkeit zählt dagegen alle richtigen Zielzellen über alle Bretter. Bei der globalen SAT-Suche fehlte in 67 Fällen wegen des Zeitlimits und in einem Fall wegen eines technischen Abbruchs ein vollständiges Ergebnis. Die Zeitrechnung berücksichtigt diese Fälle mit je 60 Sekunden. Die [Messbeschreibung](simulation/auswertungen/cnn/laufzeit_C_19122026/README.txt) erläutert, welche Zeiten in den Vergleich eingehen.

## HSLU als Zielbrett

Der Schriftzug ist ein eigener Versuch mit 16 Anordnungen. Zwei Ziele gelangen direkt mit dem CNN, drei nach der Zellkorrektur und insgesamt 13 nach der lokalen SAT-Suche. Die drei übrigen Fälle bleiben offen. Für diesen Versuch wurde keine globale SAT-Suche eingesetzt.

[Ergebnisse je Anordnung](simulation/auswertungen/cnn/single_C_32396_seed42/hslu_randabstand/vergleich.csv) · [Vergleich mit 1’600 Kontrollbrettern](simulation/auswertungen/cnn/single_C_32396_seed42/dichte_C/hslu_kontrollen.csv)

## Orientierung

| Ordner | Inhalt |
|---|---|
| [Prototyp](Prototyp/) | Bedienoberfläche, acht exportierte Modelle, Startskripte, Selbsttest und Handbuch |
| [simulation](simulation/README.md) | Datenaufbereitung, Training, Solver, Reparaturen, Tests und Versuchsprogramme |
| [simulation/auswertungen](simulation/auswertungen/) | Modellstände, Konfigurationen, Vorhersagen, Messreihen und Auswertungen |
| [Abbildungen](Abbildungen/README.md) | Zuordnung der Tabellen und ausgewählter Abbildungen des Berichts zu den Daten |
| [Rohdaten](Rohdaten/README.md) | Verlustfrei komprimierte Einzelprotokolle von Brute Force und SAT mit Prüfsummen |
