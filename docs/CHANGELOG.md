# Changelog

Alle bemerkenswerten Änderungen an Personal Lens werden hier dokumentiert.

## [1.2] – 2026-05-11

### Hinzugefügt
- **Confidence pro Merkmal** (`confidence`: List[float], 38 Werte) – wächst als EMA der Stabilität.
- **Sample-Counter** (`sample_count`: int) – steuert Lernrate (`alpha_early=0.20` bis Sample 10, danach `alpha_late=0.05`).
- **Ausreißerschutz**: neuer Vektor wird gegen Profil verglichen; bei `distance > 0.65` greift `β=0.98` statt `β=0.92`.
- **Schema-Version** (`schema_version: "1.2"`) – mit automatischer Aufwärtsmigration alter Linsen.
- **Profil-Dimensions-Feld** (`profile_dim: 38`) und Hilfsfelder `created_at`, `last_updated`.
- **Drei Injection-Modi**: `compact` (3 Zeilen), `normal` (Standard), `strict` (mit Imperativ-Form).
- **`inspect()`-Methode**: lesbarer Profilstatus mit Stil, Tiefe, prägenden Merkmalen, Confidence, Samples, aktiven Regeln, Schema-Version, Zeitstempeln.
- **CLI** (`lens_cli.py`) mit Befehlen: `create / inspect / reset / migrate / rules / set-rule / extract / inject`.
- **Unit-Test-Suite** (`test_lens.py`, 28 Tests) inkl. Migrations-, Privacy-, Outlier- und Atomic-Write-Tests.
- **Atomares Speichern** der `.lens`-Datei (Temp-Datei + Rename).
- **Demut-Hinweis** im Injection-Header bei geringer Confidence (< 30 %).
- **Beispiel-Backend** (`EchoBackend`) für Offline-Tests ohne LLM.

### Geändert
- Formulierung „Struktur + Kognition + **Inhalt**" → „Struktur + **Denkoperationen** + **Themengewichtung**" (präziser, im Einklang mit dem Privacy-Anspruch).
- Privacy-Aussage präzisiert: *„Die `.lens`-Datei speichert keine Wörter, keine Texte und keine Chatverläufe. Die Wortlisten bleiben nur lokal im Programmcode."*
- Reserve-Strukturmerkmal (Index 13) durch `uppercase_ratio` belegt.

### Stabilisiert
- Bei sample_count=0 wird das erste Sample zu 100 % übernommen (β=0.0), damit das Profil nicht ewig auf Null bleibt.
- Sehr kurze Texte (< 5 Wörter) liefern einen Null-Vektor und zählen nicht als Sample – schützt vor Rauschen.

---

## [1.1] – Mai 2026 (Konzept)

### Hinzugefügt
- 6 kognitive Marker (Analyse, Kritik, Systemdenken, Planung, Umsetzung, Abstraktion).
- Explizite Interaktionsregeln (`interaction_rules`-Dict).
- Strikte Trennung: nur User-Text fließt in `extract()`, nicht die KI-Antwort.
- Profilvektor wuchs von 32 auf **38 Dimensionen**: 14 Struktur + 12 Themen + 6 Kognition + 6 Reserve.

### Geändert
- Strukturierte Prompt-Injektion mit „Verhaltensregeln für die Antwort".

---

## [1.0] – Mai 2026 (Konzept)

### Initiale Konzeption
- 32-dimensionaler Profilvektor (Struktur + Themen).
- Einfacher gleitender Mittelwert (`β=0.92`).
- Mobile `.lens`-Datei als alleiniger Träger der Personalisierung.
- Reines Python, keine externen Abhängigkeiten.
