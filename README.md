# Personal Lens 🔍

> Die mobile Persönlichkeitslinse für Large Language Models.
> Eine `.lens`-Datei – kein Server, kein Cloud-Konto, kein neuronales Netz.

[![Version](https://img.shields.io/badge/version-1.2-blue)](docs/CHANGELOG.md)
[![Python](https://img.shields.io/badge/python-3.8%2B-blue)](https://www.python.org)
[![Dependencies](https://img.shields.io/badge/dependencies-none-success)](#)
[![License](https://img.shields.io/badge/license-Non--Commercial-orange)](LICENSE.txt)
[![Tests](https://img.shields.io/badge/tests-28%2F28%20passing-success)](test_lens.py)

---

## Was ist das?

**Personal Lens** speichert die kognitive Signatur eines Nutzers – *wie* er denkt, kommuniziert, fragt und reagiert – in einer einzelnen, portablen `.lens`-Datei. Vor jeder Chat-Sitzung wird diese Signatur dem LLM als Prompt-Zusatz mitgegeben; nach der Sitzung wird sie aus den User-Nachrichten verfeinert.

Die Linse funktioniert mit **jedem LLM**, das einen System-Prompt akzeptiert: Maestro, Ollama, OpenAI, Claude, Mistral, lokale GGUFs – egal.

```
   USER-INPUT  ──▶  lens.inject()  ──▶  LLM  ──▶  Antwort
                                                       │
                                            lens.extract(user_msg)
                                                       │
                                                   .lens-Datei
```

## Warum?

| Klassische Personalisierung | Personal Lens |
|---|---|
| Cloud-Profil pro Anbieter | Eine Datei, überall mitnehmbar |
| Fine-Tuning des Modells | Layer **vor** dem Modell |
| Vektordatenbank, GPU nötig | Reines Python, ~600 Byte–1.5 KB |
| Speichert Chatverläufe | Speichert **keine Wörter**, nur Zahlen |
| Anbieterabhängig | Modell-agnostisch |

## Schnellstart

```bash
# 1. Linse anlegen
python lens_cli.py create Jakob.lens --user Jakob

# 2. Verhaltensregeln setzen
python lens_cli.py set-rule Jakob.lens prefer_architecture_over_patching on
python lens_cli.py set-rule Jakob.lens diagnose_before_propose on

# 3. Chat starten (mit Maestro-Backend)
python app.py --user Jakob --gguf "D:\models\llama-3-70b-q4.gguf"

# Oder offline testen (Echo-Backend, kein LLM nötig)
python app.py --user Jakob --backend echo

# 4. Profilzustand jederzeit anzeigen
python lens_cli.py inspect Jakob.lens
```

## Was steht in der `.lens`-Datei?

```json
{
  "schema_version": "1.2",
  "user": "Jakob",
  "profile_dim": 38,
  "profile":      [0.42, 0.31, 0.18, ...],   // 38 floats
  "confidence":   [0.65, 0.71, 0.42, ...],   // 38 floats, pro Merkmal
  "sample_count": 17,
  "interaction_rules": {
    "prefer_architecture_over_patching": true,
    "diagnose_before_propose": true
  },
  "created_at":   1778490000.0,
  "last_updated": 1778492341.0
}
```

**Niemals:** keine Texte, keine Wörter, keine Chatverläufe.

## Was lernt die Linse?

Der 38-D-Vektor zerfällt in vier Blöcke:

| Block | Dim. | Beispiel-Merkmale |
|---|---|---|
| **Struktur** | 14 | Ø-Satzlänge, Frageanteil, Modalverben, lexikalische Vielfalt |
| **Themen** | 12 | Physik, Mathematik, Informatik, Philosophie, Emotion, … |
| **Denkoperationen** | 6 | Analyse, Kritik, Systemdenken, Planung, Umsetzung, Abstraktion |
| **Reserve** | 6 | für künftige Erweiterungen |

## Drei Injection-Modi

```bash
python lens_cli.py inject Jakob.lens --mode compact   # 3 Zeilen
python lens_cli.py inject Jakob.lens --mode normal    # Standard
python lens_cli.py inject Jakob.lens --mode strict    # mit "WICHTIG:"-Imperativ
```

## Stabilität & Sicherheit

- **Ausreißerschutz**: weicht ein Text stark vom Profil ab (`distance > 0.65`), wird er nur schwach eingemischt (`β=0.98` statt `0.92`).
- **Confidence pro Merkmal**: wächst als EMA der Stabilität. Bei wenig Daten zeigt die Linse Demut.
- **Atomares Speichern**: Stromausfall-sicher (Temp-Datei + Rename).
- **Schema-Migration**: alte `.lens`-Dateien (z. B. 32-D) werden beim Öffnen automatisch auf das aktuelle Schema gehoben, **ohne** Daten zu verlieren.

## Test-Suite

```bash
python -m unittest test_lens.py -v
```

28 Tests, u. a.:
- Vektor-Dimensionen, Stilerkennung, Tiefe
- Schema-Migration von älteren Versionen
- Ausreißerschutz und Confidence-Wachstum
- Privacy-Test: keine User-Wörter in der `.lens`-Datei
- Atomares Speichern (kein `.tmp`-Leichenfile)

## Dateien im Projekt

```
personal_lens/
├── nano_ki.py                    # Merkmalsextraktion (38-D)
├── lens_capsule.py               # .lens-Verwaltung
├── app.py                        # Chat-App + Maestro-Integration
├── lens_cli.py                   # Kommandozeile
├── test_lens.py                  # Unit-Tests
├── docs/
│   ├── PROJEKTDATENBLATT_v1.2.md
│   └── CHANGELOG.md
├── examples/
│   └── Jakob.lens.example        # Beispiel-Linse
├── README.md
├── LICENSE.txt
└── requirements.txt              # leer – Standardbibliothek genügt
```

## Integration in Maestro Unified

Personal Lens ist als **eigenständiger Layer** vor jedem LLM gedacht. In der mitgelieferten `app.py` ist die Anbindung an den Maestro-Daemon (Windows Named Pipes, `maestro_unified_client.py`) bereits umgesetzt. Der Code zeigt das saubere Muster:

```python
from lens_capsule import LensCapsule
from maestro_unified_client import MaestroUnifiedClient

lens = LensCapsule("Jakob.lens", user_name="Jakob")
cli = MaestroUnifiedClient()
sid = cli.gpu_open_session("path/to/model.gguf")

while True:
    user_msg = input("Du: ")

    # 1) Lens vor dem LLM
    prompt = lens.inject(mode="normal") + "\n\nUser: " + user_msg
    answer = cli.gpu_generate(sid, prompt, n_tokens=256)
    print("Assistant:", answer["text"])

    # 2) Lens nach der User-Eingabe (nicht nach der KI-Antwort!)
    lens.extract(user_msg)
```

## Lizenz

Copyright © 2026 AHMET Ase. Kommerzielle Nutzung nicht erlaubt.
Siehe [LICENSE.txt](LICENSE.txt).

## Kontakt

ase-a@web.de
