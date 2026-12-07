# PROJEKTDATENBLATT

## Personal Lens – Die mobile Persönlichkeitslinse für Large Language Models

| Feld | Inhalt |
|------|--------|
| **Projektname** | Personal Lens („Die Linse") |
| **Version** | 1.2 – Konzept, Spezifikation und Referenzimplementierung |
| **Stand** | 11. Mai 2026 |
| **Lizenz** | Copyright © 2026 AHMET Ase. Kommerzielle Nutzung nicht erlaubt. |
| **Autor** | ase-a@web.de |
| **Status** | ✅ Konzept abgeschlossen · ✅ Implementierung Phase 1 abgeschlossen · ⏳ Realbetrieb startet |

---

### 1. Kurzbeschreibung

**Personal Lens** ist eine mobile, modell-agnostische Personalisierungsschicht für Large Language Models. Sie speichert die kognitive Signatur eines Nutzers – *wie* er denkt, kommuniziert, fragt und reagiert – in einer portablen `.lens`-Datei. Vor jeder Chat-Sitzung wird diese Signatur als Prompt-Zusatz **injiziert**, nach der Sitzung wird sie durch Analyse der **User-Texte** **extrahiert** und das Profil durch einen gleitenden Mittelwert mit Ausreißerschutz geschliffen. Die Linse funktioniert mit jedem LLM, benötigt keine GPU, keine externen ML-Frameworks und verlässt nie den Rechner des Nutzers.

**Kerninnovation:** Erstmalige Verbindung von Computational Stylometry, kognitiver Stilanalyse und LLM-Personalisierung in einer mobilen, autarken Nano-KI, die ohne neuronale Netze auskommt – inklusive Stabilitätsmodell, Confidence pro Merkmal und Ausreißerschutz.

---

### 2. Vision & Abgrenzung

#### 2.1 Was die Linse IST
- Ein **portabler Persönlichkeits-Fingerabdruck** als einzelne Datei
- Eine **autarke Nano-KI** – reines Python, nur Standardbibliothek
- **Modell-agnostisch** – funktioniert mit Maestro, Ollama, GPT-API, Claude API
- **Privat** – keine Cloud, kein Server; die kognitive Signatur verlässt nie die Kontrolle des Nutzers
- **Schleifend lernend** – gleitender Mittelwert verfeinert das Profil kontinuierlich
- **Stabil** – Confidence pro Merkmal und Ausreißerschutz gegen Profilvergiftung

#### 2.2 Was die Linse NICHT ist
- Kein Fine-Tuning (das Backend-Modell bleibt unverändert)
- Kein permanenter Daemon (reines Injizieren/Extrahieren)
- Kein Textspeicher (keine Wörter, keine Chatverläufe in der `.lens`-Datei)
- Keine Vektordatenbank (kein ChromaDB, FAISS, Pinecone)
- Kein neuronales Netz (kein PyTorch, kein Sentence-Transformers)

#### 2.3 Abgrenzung zu bekannten Systemen

| System | Speichert | Lernt Stil? | Modell-agnostisch? | Mobil? | Ohne neuronale Netze? |
|--------|-----------|-------------|---------------------|--------|------------------------|
| **Mem0** | Fakten + Vektoren | ❌ | ✅ | ❌ (Server) | ❌ |
| **ProfiLLM** | Taxonomie-Kategorien | ✅ | ❌ | ❌ | ❌ |
| **PerFit** | Repräsentationsvektoren | ✅ | ❌ | ❌ | ❌ |
| **PRISM** | Q&A-Fingerprint | ✅ | ✅ | ❌ (Server) | ❌ |
| **Personal Lens** | Struktur + Denkoperationen + Themengewichtung | ✅ | ✅ | ✅ (`.lens`-Datei) | ✅ |

---

### 3. Architektur

#### 3.1 Systemübersicht

```
┌──────────────────────────────────────────────────────────────────┐
│                      PERSONAL LENS SYSTEM                        │
│                                                                  │
│  ┌──────────┐     ┌────────────────┐     ┌─────────────────┐    │
│  │ Chat-App │────▶│ lens_capsule.py│────▶│ LLM (Maestro,   │    │
│  │(app.py)  │     │ (Injektion)    │     │ Ollama, GPT …)  │    │
│  │          │◀────│ lens_capsule.py│◀────│                 │    │
│  │          │     │ (Extraktion)   │     │                 │    │
│  └──────────┘     └───────┬────────┘     └─────────────────┘    │
│                           │                                       │
│                   ┌───────▼────────┐                              │
│                   │  nano_ki.py    │                              │
│                   │ (NanoKi-Klasse)│                              │
│                   │                │                              │
│                   │ • text_to_vec  │                              │
│                   │ • blend        │                              │
│                   │ • distance     │                              │
│                   │ • classify     │                              │
│                   │ • depth        │                              │
│                   │ • top_topics   │                              │
│                   │ • top_cognitive│                              │
│                   └───────┬────────┘                              │
│                           │                                       │
│                   ┌───────▼────────┐                              │
│                   │  Jakob.lens    │                              │
│                   │  (JSON-Datei)  │                              │
│                   │                │                              │
│                   │ • schema_ver   │                              │
│                   │ • profile      │ (38× float)                  │
│                   │ • confidence   │ (38× float)                  │
│                   │ • sample_count │                              │
│                   │ • interaction  │ (Regelwerk)                  │
│                   │ • created_at   │                              │
│                   │ • last_updated │                              │
│                   └────────────────┘                              │
└──────────────────────────────────────────────────────────────────┘
```

#### 3.2 Datenfluss

**Injektion (vor dem Chat):**
1. `.lens`-Datei laden → `profile`-Vektor + `interaction_rules` + Confidence
2. `NanoKi.classify(profile)` → Stil-Label
3. `NanoKi.depth(profile)` → Tiefe (1–10)
4. `NanoKi.top_topics(profile)` → Themen-Schwerpunkte
5. `NanoKi.top_cognitive(profile)` → dominante Denkoperationen
6. `inject(mode=...)` generiert Prompt-Zusatz – wahlweise *compact*, *normal* oder *strict*

**Extraktion (nach dem Chat):**
1. **Nur** User-Text wird in einen Merkmalsvektor umgewandelt (`NanoKi.text_to_vector(user_msg)`)
2. **Ausreißerschutz**: Abstand zum alten Profil wird gemessen. Bei `distance > 0.65` wird der neue Vektor nur schwach eingemischt (`β = 0.98` statt `β = 0.92`)
3. **Gleitender Mittelwert**: `profile = β × alter_vektor + (1−β) × neuer_vektor`
4. **Confidence-Update**: Pro Merkmal wird ein EMA der Stabilität gerechnet – konsistente Samples erhöhen das Vertrauen, große Sprünge senken es
5. **Sample-Count** wird inkrementiert
6. Profil wird **atomar** in `.lens` zurückgeschrieben (Temp-Datei + Rename)

#### 3.3 Komponenten

| Komponente | Datei | Funktion |
|------------|-------|----------|
| **NanoKi** | `nano_ki.py` | Extrahiert 38-dimensionale Merkmalsvektoren aus Text (14 Struktur + 12 Themen + 6 Kognition + 6 Reserve). Klassifiziert Stil, Tiefe, Themen und Denkoperationen. Rein Python, keine ML-Frameworks. |
| **LensCapsule** | `lens_capsule.py` | Verwaltet `.lens`-Datei; stellt `inject()`, `extract()`, `inspect()`, `reset()` und `set_rule()` bereit; automatische Schema-Migration. |
| **Linsen-Datei** | `Jakob.lens` | JSON mit Profilvektor (38× float), Confidence (38× float), sample_count, Interaktionsregeln, Schema-Version und Zeitstempeln. Mobil, portabel, privat. |
| **Integration** | `app.py` | Zwei Aufrufe: `lens.inject(mode)` vor der Generierung, `lens.extract(user_msg)` danach. Maestro-Backend als Beispiel, Echo-Backend für Offline-Tests. |
| **CLI** | `lens_cli.py` | `create / inspect / reset / migrate / rules / set-rule / extract / inject` |

---

### 4. Die Nano-KI: Merkmalsextraktion ohne neuronale Netze

#### 4.1 Strukturmerkmale (14 Dimensionen)

Diese Merkmale erfassen *wie* eine Person kommuniziert – ihre kognitive Signatur.

| # | Merkmal | Erfasst | Wissenschaftliche Grundlage |
|---|---------|---------|-----------------------------|
| 1 | Worthäufigkeit (tanh-skaliert) | Ausführlichkeit | Basis-Stylometrie |
| 2 | Ø-Wortlänge (tanh-skaliert) | Bildungsniveau, Komplexität | Stylometrie-Standardmerkmal |
| 3 | Ø-Satzlänge (tanh-skaliert) | Kognitive Komplexität | Syntaktische Komplexitätsforschung |
| 4 | Frageanteil | Explorativer vs. deklarativer Stil | Diskursanalyse |
| 5 | Ausrufeanteil | Emotionale Intensität | Affektive Linguistik |
| 6 | Modalverben-Anteil | Vorsicht, Differenzierung | Pragmatik |
| 7 | Ich-Anteil | Selbstreferenzialität | LIWC-Tradition |
| 8 | Du/Sie-Anteil | Dialogizität, soziale Orientierung | Gesprächsanalyse |
| 9 | Konjunktionen-Anteil | Logische Verknüpfung, Hypotaxe | Syntaktische Komplexität |
| 10 | Negationsanteil | Kritische Distanz, Widerspruch | Argumentationsanalyse |
| 11 | Abstrakta-Anteil | Abstraktionsniveau | Kognitive Linguistik |
| 12 | Zahlenanteil | Quantitative Orientierung | Fachsprachenanalyse |
| 13 | Lexikalische Vielfalt (TTR) | Wortschatzumfang | Type-Token-Ratio |
| 14 | Großschreib-Anteil | Hervorhebungsverhalten | Textgestaltung |

#### 4.2 Themenmerkmale (12 Dimensionen)

12 universelle Themenfelder, die *worüber* eine Person spricht erfassen, ohne konkrete Wörter zu speichern.

`Physik`, `Mathematik`, `Informatik`, `Philosophie`, `Emotion`, `Alltag`, `Wissenschaft`, `Technik`, `Kunst`, `Gesellschaft`, `Wirtschaft`, `Spiritualität`

Jedes Feld ist mit charakteristischen Wörtern (deutsch/englisch) hinterlegt. Der Score ist der relative Anteil dieser Wörter am Gesamttext – ein rein statistisches Maß. **Die Wortlisten liegen ausschließlich im Programmcode (`nano_ki.py`) und werden niemals in die `.lens`-Datei geschrieben.**

#### 4.3 Kognitive Marker (6 Dimensionen) – v1.1

Diese Dimensionen erfassen *welche Denkoperationen* ein Nutzer bevorzugt anwendet.

| Marker | Signalwörter (de/en) |
|--------|----------------------|
| **Analyse** | warum, ursache, analyse, struktur, zerlegen, why, cause, analysis, break down |
| **Kritik** | fehler, falsch, problem, widerspruch, error, wrong, contradiction, issue |
| **Systemdenken** | system, ebene, schicht, wechselwirkung, architektur, layer, interaction, architecture |
| **Planung** | phase, roadmap, schritt, ziel, strategie, plan, goal, strategy, milestone |
| **Umsetzung** | bauen, implementieren, code, starten, testen, build, implement, deploy, test |
| **Abstraktion** | prinzip, konzept, modell, theorie, allgemein, principle, concept, model, theory |

#### 4.4 Der Profilvektor (38 Dimensionen)

```
[14 Struktur] + [12 Themen] + [6 Kognition] + [6 Reserve] = 38 floats
```

**Datenschutz:** Aus diesem numerischen Vektor sind keine konkreten Texte rekonstruierbar. Grobe Stil- und Themenpräferenzen bleiben absichtlich erkennbar, jedoch keine Chatverläufe, keine Formulierungen, keine identifizierenden Wörter. **Die `.lens`-Datei speichert keine Wörter, keine Texte und keine Chatverläufe. Die Wortlisten bleiben nur lokal im Programmcode.**

---

### 5. Interaktionsregeln

Zusätzlich zum Profilvektor speichert die `.lens`-Datei explizite Verhaltensregeln, die nicht automatisch gelernt, sondern bewusst gesetzt werden (per CLI oder API).

```json
"interaction_rules": {
  "prefer_architecture_over_patching": true,
  "separate_concerns_training_chat_webui": true,
  "avoid_tests_on_production": true,
  "ask_before_destructive_actions": true,
  "prefer_direct_technical_language": true,
  "diagnose_before_propose": true
}
```

Diese Regeln werden bei der Injektion in den Prompt übersetzt und steuern das Verhalten des LLM präziser als reine Stilbeschreibungen.

### 5.1 Stabilität, Vertrauen und Ausreißerschutz – v1.2

Die Linse speichert pro Merkmal eine **Confidence**. Neue Interaktionen verändern das Profil abhängig von Stabilität und Abstand zum bisherigen Profil. **Extreme Abweichungen werden nur schwach eingemischt**, um Profilvergiftung und einmalige Ausreißer zu vermeiden.

| Konstante | Wert | Bedeutung |
|-----------|------|-----------|
| `OUTLIER_THRESHOLD` | 0.65 | normierter Abstand, ab dem Ausreißerschutz greift |
| `BETA_NORMAL` | 0.92 | gleitender Mittelwert im Regelfall |
| `BETA_OUTLIER` | 0.98 | abgeschwächte Einmischung bei Ausreißern |
| `CONF_ALPHA_EARLY` | 0.20 | Confidence-Lernrate in den ersten 10 Samples |
| `CONF_ALPHA_LATE` | 0.05 | Confidence-Lernrate ab Sample 11 |

**Confidence-Formel pro Merkmal:**
```
point_conf  = max(0, 1 − 2 × |new[i] − old[i]|)
conf[i]    ← (1 − α) × conf[i] + α × point_conf
```

Stabile, konsistente Eingaben treiben die Confidence eines Merkmals gegen 1.0; volatile Eingaben halten sie niedrig.

---

### 6. Beispiel: Prompt-Injektion (drei Modi)

#### Modus `compact` (3 Zeilen)
```
[Personal Lens: Jakob | analytisch-systemisch | Tiefe 8/10]
Schwerpunkte: Physik, Informatik, Philosophie. Denkweise: Analyse, Systemdenken, Kritik.
Denke in Architekturbildern, nicht in Einzelpatches.
```

#### Modus `normal` (Standard)
```
[Personal Lens: Jakob]
Stil: analytisch-systemisch
Tiefe: 8/10
Schwerpunkte: Physik, Informatik, Philosophie
Denkweise: Analyse, Systemdenken, Kritik

Verhaltensregeln für die Antwort:
- Denke in Architekturbildern, nicht in Einzelpatches.
- Trenne strikt zwischen Training, Chat und WebUI.
- Frage vor destruktiven Aktionen explizit nach Bestätigung.
- Erst Diagnose, dann Vorschlag – keine blinden Lösungen.
```

#### Modus `strict` (mit Imperativ-Form)
```
[Personal Lens: Jakob]
Stil: analytisch-systemisch
Tiefe: 8/10
Schwerpunkte: Physik, Informatik, Philosophie
Denkweise: Analyse, Systemdenken, Kritik

Verhaltensregeln für die Antwort:
- WICHTIG: Denke in Architekturbildern, nicht in Einzelpatches.
- WICHTIG: Trenne strikt zwischen Training, Chat und WebUI.
- WICHTIG: Frage vor destruktiven Aktionen explizit nach Bestätigung.
- WICHTIG: Erst Diagnose, dann Vorschlag – keine blinden Lösungen.
```

Hinweis: Bei geringer Profil-Sicherheit (< 30 %) wird automatisch ein Demut-Hinweis angehängt: *„Profil-Sicherheit gering – orientiere dich primär an der konkreten Anfrage, nicht an der Linse."*

---

### 7. Wissenschaftliche Fundierung

Die folgenden Forschungstraditionen sind die konzeptionelle Grundlage; die Implementierung ist eine eigenständige, pragmatische Vereinfachung.

1. **Computational Stylometry** – Die Kombination lexikalischer, syntaktischer und diskursiver Merkmale verbessert Autorschaftsanalyse. Die Linse folgt diesem Prinzip mit 14 Strukturmerkmalen.
2. **Cognitive Style Detection** – Sprachliche Merkmale können kognitive Stile mit hoher Aussagekraft anzeigen. Die 6 Denkoperationen sind eine pragmatische Operationalisierung.
3. **Structure over Content (Soler Company, 2017)** – Für Author Profiling ist die Fokussierung auf Struktur statt Inhalt effektiver – genau der Ansatz der Linse.
4. **LIWC-Tradition (Pennebaker)** – Pronominal- und Modalwortanteile als Indikatoren für Selbstreferenzialität und Differenzierung.

> Hinweis: Für ein veröffentlichtes Whitepaper sollten genaue Quellen mit Autor, Jahr, Titel und Venue ergänzt werden. Im internen Konzept dient diese Liste der Ideenzuordnung.

---

### 8. Technische Spezifikation

| Parameter | Wert |
|-----------|------|
| Sprache | Python 3.8+ |
| Abhängigkeiten | **Keine** (nur Standardbibliothek: `re`, `math`, `json`, `time`) |
| Vektordimension | 38 (14 Struktur + 12 Themen + 6 Kognition + 6 Reserve) |
| Profilgröße | ~1.5 KB (`.lens`-Datei mit Confidence) |
| Extraktionszeit | <1 ms pro Interaktion |
| Speicher | Kein (alles in der `.lens`-Datei) |
| Betriebssystem | Alle (Windows, Linux, macOS) |
| LLM-Kompatibilität | Alle Modelle mit System-Prompt-Unterstützung |
| Atomares Speichern | ja (Temp-Datei + Rename) |
| Schema-Migration | automatisch (alte 32-D-Linsen werden behutsam auf 38-D ergänzt) |

#### .lens-Schema (v1.2)
```json
{
  "schema_version": "1.2",
  "user": "Jakob",
  "profile_dim": 38,
  "profile":      [/* 38 floats */],
  "confidence":   [/* 38 floats */],
  "sample_count": 0,
  "interaction_rules": {
    "prefer_architecture_over_patching": false,
    "separate_concerns_training_chat_webui": false,
    "avoid_tests_on_production": false,
    "ask_before_destructive_actions": true,
    "prefer_direct_technical_language": false,
    "diagnose_before_propose": false
  },
  "created_at":   1778490000.0,
  "last_updated": 1778490000.0
}
```

---

### 9. Alleinstellungsmerkmale

1. **Erste mobile KI-Linse:** Kein bestehendes System bietet eine portable `.lens`-Datei als alleinigen Träger der Personalisierung.
2. **Keine neuronalen Netze:** Die NanoKi arbeitet rein statistisch – inspiriert von Computational Stylometry, nicht von Deep Learning.
3. **Struktur + Denkoperationen + Themengewichtung:** Die Linse speichert nicht *was* gesagt wurde, sondern *wie* gedacht, argumentiert und priorisiert wird.
4. **Explizite Verhaltensregeln:** Zusätzlich zum impliziten Profilvektor können harte Interaktionsregeln definiert werden, die das LLM-Verhalten präzise steuern.
5. **Stabilität by Design:** Confidence pro Merkmal, Ausreißerschutz und Schema-Migration – die Linse altert robust.
6. **Modell-Agnostik als Kernprinzip:** Die Linse ist kein Plugin für ein bestimmtes LLM, sondern eine universelle Abstraktionsschicht.
7. **Privacy by Design:** Kein Text, keine Wörter, keine Chatverläufe in der `.lens`-Datei – nur statistische Kennzahlen.
8. **Unabhängiger Layer:** Keine Vermischung mit bestehenden Trainingssystemen (SAHO/GIST); sitzt als separates Modul vor jedem LLM.

---

### 10. Integration in das SAHO/GIST-Ökosystem

Die Linse ist ein **eigenständiger Layer** und bleibt strikt getrennt von SAHO/GIST und Maestro. Mögliche spätere Verbindungspunkte (nicht Teil von v1.2):

- **User-SOUL-Vektor:** Die `.lens`-Datei kann als initialer SOUL-Vektor für einen menschlichen Teilnehmer im GIST-Schwarm dienen.
- **Agenten-Auswahl:** Der kognitive Marker `Systemdenken` könnte die Auswahl bestimmter Agenten im Schwarm beeinflussen.
- **Feedback für Training:** Langfristig könnten Nutzerpräferenzen in das verstärkende Lernen von SAHO/GIST einfließen – mit klarer Opt-in-Steuerung.

---

### 11. Nächste Schritte

1. ✅ **Implementierung** der NanoKi-Klasse mit 38 Dimensionen, getrennter User-/KI-Text-Verarbeitung und kognitiven Markern
2. ✅ **Implementierung** der LensCapsule mit Interaktionsregeln, Confidence, Ausreißerschutz und strukturierter Prompt-Injektion
3. ✅ **Test-Suite** mit 28 Unit-Tests, inkl. Migrations- und Privacy-Tests
4. ✅ **CLI** für create / inspect / reset / migrate / rules
5. ✅ **Integration** in `app.py` mit Maestro- und Echo-Backend
6. ⏳ **Testlauf** mit realen Chat-Sitzungen über Maestro + 70B-Modell
7. ⏳ **Dokumentation** der Profilentwicklung über Wochen
8. ⏳ **Evaluierung** der konvergenten Validität (Vergleich mit externen Persönlichkeitsmaßen wie BFI-10)

---

### 12. Lizenz & Kontakt

Copyright © 2026 AHMET Ase. Kommerzielle Nutzung nicht erlaubt.
ase-a@web.de
