# Einzelprotokolle der Versuche

Die komprimierten Dateien enthalten die ursprünglichen JSON-Protokolle. Die kompakten [Auswertungen](../simulation/auswertungen/) und [CNN-Vorhersagen](../simulation/auswertungen/cnn/single_C_32396_seed42/) stehen separat zur Verfügung. Für die Vorführung und das [Prüfprogramm](../simulation/pruefen.py) können die Archive geschlossen bleiben.

| Archiv | Inhalt | Ablage nach dem Entpacken unter `simulation/auswertungen/` |
|---|---|---|
| `bruteforce.zip` | 8’485 vollständig ausgewertete Dateien zum SAT-Abgleich auf 3×3, 4×4 und 5×5 | `bruteforce/results/` und `bruteforce/results_batch/` |
| `dichte_bruteforce*.zip` und `dichte_sat*.zip` | Je Verfahren 180 vollständige Aufzählungen auf 5×5. Die beiden grossen Fälle mit leerem Ziel und Fixed Live liegen je in einem eigenen Archiv für Seed 3 und Seed 8. | `results_density/bruteforce/` und `results_density/sat/` |
| `klassen.zip` | Je 1’800 Klassifikationen mit Brute Force und SAT. Die ersten 180 Zielkonfigurationen der vollständigen Serie sind auch in dieser Stichprobe enthalten. | `results_density_classification/` |
| `sat_dichte_N*_ziele.zip` und `sat_dichte_N*_sat.zip` | Separater SAT-Dichteversuch mit zufälligen Zielen. Je Grösse 18’000 Fälle, insgesamt 72’000. Erreichbarkeit ist hier nicht vorausgesetzt. | `sat/results_sat_N5/` bis `sat/results_sat_N20/` |
| `sat_N5.zip`, `sat_N10.zip`, `sat_N15.zip`, `sat_N20.zip` | Einzelmessungen der globalen SAT-Suche auf den 25’020 erreichbaren CNN-Testzielen, einschliesslich Zeitüberschreitungen und technischem Abbruch | `sat/results_sat_measurements_w10/records/` |

**Entpacken ist optional.** Die ZIP-Dateien haben voneinander unabhängige Inhalte. Für den vollständigen 5×5-Dichtevergleich alle sechs Dateien mit dem Präfix `dichte_` entpacken. Jede Datei enthält den Pfad ab dem Hauptordner des Repositorys. Das Ziel für das Entpacken ist deshalb immer der Hauptordner.

Beispiel in PowerShell für den Brute-Force-Abgleich aus dem Hauptordner mit Python 3.11

```powershell
py -3.11 -m zipfile -e Rohdaten/bruteforce.zip .
```

Beispiel für den 5×5-Dichtevergleich

```powershell
Get-ChildItem Rohdaten/dichte_*.zip | ForEach-Object {
    py -3.11 -m zipfile -e $_.FullName .
}
```

Die Zielbretter und Zusammenfassungen der beiden 5×5-Serien stehen bereits in den Auswertungsordnern. Die grössten Einzeldateien sind entpackt jeweils rund 293 MiB gross. Für alle Archive zusammen empfiehlt sich ein kurzer lokaler Pfad mit mindestens 3 GB freiem Platz.

## Zuordnung und Kontrolle

- [SHA256SUMS](SHA256SUMS) enthält die Prüfsummen der Archive. Zum Vergleich etwa `Get-FileHash Rohdaten/bruteforce.zip -Algorithm SHA256` im Hauptordner ausführen.
- Im [Abgleich mit Brute Force](../simulation/auswertungen/sat/sat_validation/ground_truth_report.json) stehen Dateipfade und Prüfsummen der 8’485 untersuchten Dateien. Mehrfach erzeugte Ziele kommen darin mehrfach vor.
- Im [SAT-Zeitvergleich](../simulation/auswertungen/sat/results_sat_measurements_w10/measurements.csv) identifizieren `n`, `condition` und `target_id` einen Fall. Die Datei `paired.csv.gz` in [leaky_repair_final_seed42](../simulation/auswertungen/cnn/leaky_repair_final_seed42/) enthält die frühere Vergleichsserie. Für die Tabellen 2 und 3 übernimmt das Auswertungsskript daraus nur die Zeilen der globalen SAT-Suche.

[Zurück zur Übersicht](../README.md)
