"""
lens_capsule.py
===============

Personal Lens – die Kapsel.

Verwaltet eine portable .lens-Datei mit:

    - profile           (38 floats)              gleitender Mittelwert der Signatur
    - confidence        (38 floats)              Vertrauen pro Merkmal in [0, 1]
    - sample_count      (int)                    Anzahl beigetragener Texte
    - interaction_rules (dict)                   bewusst gesetzte Verhaltensregeln
    - schema_version    (str)                    Migrationsschlüssel
    - created_at        (float)                  Unix-Zeit der ersten Erstellung
    - last_updated      (float)                  Unix-Zeit der letzten Änderung
    - profile_dim       (int)                    Hilfsfeld für Schemamigration
    - user              (str)                    Anzeigename

Drei Injection-Modi
-------------------
    compact   → 3 Zeilen, minimaler Kontext
    normal    → 6–8 Zeilen, Stil + Tiefe + Themen + Regeln
    strict    → wie normal, plus harte Anweisungen ("Niemals...", "Frage vor...")

Designprinzipien
----------------
1. Niemals Text, Wörter oder Chatverläufe persistieren – nur Zahlen + Regeln.
2. Ausreißerschutz: Texte, deren Merkmalsvektor sich extrem vom Profil
   unterscheidet, werden nur schwach eingemischt (β=0.98 statt 0.92).
3. Confidence pro Merkmal wächst als EMA der Stabilität: viele konsistente
   Samples erhöhen das Vertrauen, große Sprünge senken es.
4. Schema-Migration ist automatisch – alte Linsen werden behutsam ergänzt.

Copyright © 2026 AHMET Ase. Kommerzielle Nutzung nicht erlaubt.
"""

from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, List, Optional

from nano_ki import (
    NanoKi,
    PROFILE_DIM,
    STRUCTURE_LABELS,
    TOPIC_LABELS,
    COGNITIVE_LABELS,
)

CURRENT_SCHEMA = "1.2"

# Ausreißerschutz-Schwelle. Texte mit Abstand > THRESHOLD werden nur
# schwach gemischt (beta_outlier statt beta_normal).
OUTLIER_THRESHOLD = 0.65
BETA_NORMAL = 0.92
BETA_OUTLIER = 0.98

# Confidence-EMA-Geschwindigkeit. In den ersten Samples wächst die
# Confidence schneller (lernen), später langsamer (stabilisieren).
CONF_ALPHA_EARLY = 0.20
CONF_ALPHA_LATE = 0.05
CONF_EARLY_LIMIT = 10  # Anzahl Samples bis zur "Stabilisierungsphase"


# ---------------------------------------------------------------------------
# Standard-Interaktionsregeln (gemeinsame Sprache für Prompt-Generierung)
# ---------------------------------------------------------------------------

DEFAULT_INTERACTION_RULES: Dict[str, bool] = {
    "prefer_architecture_over_patching": False,
    "separate_concerns_training_chat_webui": False,
    "avoid_tests_on_production": False,
    "ask_before_destructive_actions": True,
    "prefer_direct_technical_language": False,
    "diagnose_before_propose": False,
}

# Übersetzungstabelle für Prompt-Generierung (Deutsch).
RULE_TEXT: Dict[str, str] = {
    "prefer_architecture_over_patching":
        "Denke in Architekturbildern, nicht in Einzelpatches.",
    "separate_concerns_training_chat_webui":
        "Trenne strikt zwischen Training, Chat und WebUI.",
    "avoid_tests_on_production":
        "Führe keine Tests auf der Produktivumgebung aus.",
    "ask_before_destructive_actions":
        "Frage vor destruktiven Aktionen explizit nach Bestätigung.",
    "prefer_direct_technical_language":
        "Bevorzuge direkte technische Sprache, keine Beschönigungen.",
    "diagnose_before_propose":
        "Erst Diagnose, dann Vorschlag – keine blinden Lösungen.",
}


# ---------------------------------------------------------------------------
# LensCapsule
# ---------------------------------------------------------------------------

class LensCapsule:
    """Kapsel um eine .lens-Datei.

    Lebenszyklus
    ------------
    1. Konstruktor lädt oder erstellt die Datei.
    2. ``inject(...)`` produziert einen Prompt-Zusatz für die LLM-Anfrage.
    3. Nach der Antwort: ``extract(user_msg)`` aktualisiert das Profil.
    4. ``inspect()`` jederzeit verfügbar als Lese-Operation.
    """

    def __init__(self, path: str, user_name: Optional[str] = None,
                 nano: Optional[NanoKi] = None):
        self.path = path
        self.nano = nano or NanoKi()
        if os.path.exists(path):
            self.data = self._load()
            self.data = self._migrate(self.data)
        else:
            if not user_name:
                user_name = os.path.splitext(os.path.basename(path))[0] or "User"
            self.data = self._create_new(user_name)
            self._save()

    # ----------------------------------------------------------- I/O

    def _load(self) -> Dict[str, Any]:
        with open(self.path, "r", encoding="utf-8") as f:
            return json.load(f)

    def _save(self) -> None:
        self.data["last_updated"] = time.time()
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.data, f, indent=2, ensure_ascii=False)
        os.replace(tmp, self.path)

    # ----------------------------------------------------------- new

    @staticmethod
    def _create_new(user_name: str) -> Dict[str, Any]:
        now = time.time()
        return {
            "schema_version":    CURRENT_SCHEMA,
            "user":              user_name,
            "profile_dim":       PROFILE_DIM,
            "profile":           [0.0] * PROFILE_DIM,
            "confidence":        [0.0] * PROFILE_DIM,
            "sample_count":      0,
            "interaction_rules": dict(DEFAULT_INTERACTION_RULES),
            "created_at":        now,
            "last_updated":      now,
        }

    # ----------------------------------------------------------- migrate

    def _migrate(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Behutsame Aufwärtsmigration alter Linsen.

        Wir fügen fehlende Felder hinzu, vergrößern den Vektor falls nötig,
        und schreiben die schema_version hoch. Wir LÖSCHEN nie etwas.
        """
        changed = False
        version = data.get("schema_version", "1.0")

        if "user" not in data:
            data["user"] = os.path.splitext(os.path.basename(self.path))[0] or "User"
            changed = True

        if "profile" not in data or not isinstance(data["profile"], list):
            data["profile"] = [0.0] * PROFILE_DIM
            changed = True

        # Vektor auf aktuelle Dimension bringen (z.B. von 32 auf 38)
        old_len = len(data["profile"])
        if old_len < PROFILE_DIM:
            data["profile"] = data["profile"] + [0.0] * (PROFILE_DIM - old_len)
            changed = True
        elif old_len > PROFILE_DIM:
            # Ungewöhnlich, aber wir trunkieren behutsam.
            data["profile"] = data["profile"][:PROFILE_DIM]
            changed = True

        # Confidence-Array
        if "confidence" not in data or not isinstance(data["confidence"], list):
            data["confidence"] = [0.0] * PROFILE_DIM
            changed = True
        else:
            cl = len(data["confidence"])
            if cl < PROFILE_DIM:
                data["confidence"] = data["confidence"] + [0.0] * (PROFILE_DIM - cl)
                changed = True
            elif cl > PROFILE_DIM:
                data["confidence"] = data["confidence"][:PROFILE_DIM]
                changed = True

        if "sample_count" not in data:
            data["sample_count"] = 0
            changed = True

        if "interaction_rules" not in data or not isinstance(data["interaction_rules"], dict):
            data["interaction_rules"] = dict(DEFAULT_INTERACTION_RULES)
            changed = True
        else:
            # Fehlende Default-Regeln ergänzen, ohne bestehende zu überschreiben
            for k, v in DEFAULT_INTERACTION_RULES.items():
                if k not in data["interaction_rules"]:
                    data["interaction_rules"][k] = v
                    changed = True

        if "profile_dim" not in data or data["profile_dim"] != PROFILE_DIM:
            data["profile_dim"] = PROFILE_DIM
            changed = True

        if "created_at" not in data:
            data["created_at"] = data.get("last_updated", time.time())
            changed = True

        if version != CURRENT_SCHEMA:
            data["schema_version"] = CURRENT_SCHEMA
            changed = True

        if changed:
            self.data = data
            self._save()

        return data

    # ----------------------------------------------------------- inject

    def inject(self, mode: str = "normal") -> str:
        """Erzeugt den Prompt-Zusatz für die nächste LLM-Anfrage.

        modes
        -----
        compact : 3 Zeilen, minimal
        normal  : Stil + Tiefe + Themen + Denkweise + aktive Regeln
        strict  : zusätzlich harte Imperativ-Form ("Niemals...", "Immer...")

        Bei sample_count == 0 wird ein neutraler Marker zurückgegeben, damit
        die Linse keine erfundenen Eigenschaften suggeriert.
        """
        mode = (mode or "normal").lower()
        if mode not in {"compact", "normal", "strict"}:
            mode = "normal"

        profile = self.data["profile"]
        rules = self.data["interaction_rules"]
        user = self.data.get("user", "User")
        n = self.data.get("sample_count", 0)

        if n == 0:
            # Noch nichts gelernt – wir geben eine sehr zurückhaltende Linse aus.
            return (
                f"[Personal Lens: {user} | noch nicht kalibriert]\n"
                "Antworte in einem sachlich-klaren Stil, bis ein Profil aufgebaut ist."
            )

        style = self.nano.classify(profile)
        d = self.nano.depth(profile)
        topics = self.nano.top_topics(profile, n=3)
        cognition = self.nano.top_cognitive(profile, n=3)

        topics_str = ", ".join(topics) if topics else "noch keine"
        cog_str = ", ".join(cognition) if cognition else "noch keine"

        if mode == "compact":
            lines = [
                f"[Personal Lens: {user} | {style} | Tiefe {d}/10]",
                f"Schwerpunkte: {topics_str}. Denkweise: {cog_str}.",
            ]
            active_rules = [RULE_TEXT[k] for k, v in rules.items() if v and k in RULE_TEXT]
            if active_rules:
                lines.append(active_rules[0])  # nur die wichtigste Regel
            return "\n".join(lines)

        # normal / strict
        lines = [
            f"[Personal Lens: {user}]",
            f"Stil: {style}",
            f"Tiefe: {d}/10",
            f"Schwerpunkte: {topics_str}",
            f"Denkweise: {cog_str}",
        ]

        active_rules = [RULE_TEXT[k] for k, v in rules.items() if v and k in RULE_TEXT]
        if active_rules:
            lines.append("")
            lines.append("Verhaltensregeln für die Antwort:")
            for r in active_rules:
                if mode == "strict":
                    lines.append(f"- WICHTIG: {r}")
                else:
                    lines.append(f"- {r}")

        # Confidence-Hinweis nur bei niedriger Stabilität
        conf_avg = self.profile_confidence()
        if conf_avg < 0.3:
            lines.append("")
            lines.append("Hinweis: Profil-Sicherheit gering – orientiere dich primär an der "
                         "konkreten Anfrage, nicht an der Linse.")
        return "\n".join(lines)

    # ----------------------------------------------------------- extract

    def extract(self, user_msg: str) -> Dict[str, Any]:
        """Aktualisiert das Profil aus einer einzelnen User-Nachricht.

        Niemals die KI-Antwort einbeziehen – sonst lernt sich die Linse
        selbst.

        Returns ein Update-Report-Dict für Logging/Debug.
        """
        new_vec = self.nano.text_to_vector(user_msg)

        # Wenn der Text zu kurz war (Null-Vektor), überspringen
        if all(v == 0.0 for v in new_vec):
            return {
                "updated": False,
                "reason": "text too short",
            }

        old_profile: List[float] = self.data["profile"]
        n_before = self.data.get("sample_count", 0)

        # Erst-Anlegen: das allererste Sample wird zu 100% übernommen,
        # weil das Profil sonst lange auf Null bleibt.
        if n_before == 0:
            new_profile = list(new_vec)
            beta = 0.0
            outlier = False
        else:
            dist = self.nano.distance(old_profile, new_vec)
            outlier = dist > OUTLIER_THRESHOLD
            beta = BETA_OUTLIER if outlier else BETA_NORMAL
            new_profile = self.nano.blend(old_profile, new_vec, beta=beta)

        # Confidence aktualisieren (EMA der Stabilität pro Merkmal)
        new_conf = self._update_confidence(
            old_profile, new_vec, self.data["confidence"], n_before,
        )

        self.data["profile"] = new_profile
        self.data["confidence"] = new_conf
        self.data["sample_count"] = n_before + 1
        self._save()

        return {
            "updated":      True,
            "sample_count": self.data["sample_count"],
            "outlier":      outlier,
            "beta":         beta,
            "confidence":   round(self.profile_confidence(), 3),
        }

    @staticmethod
    def _update_confidence(old: List[float], new: List[float],
                           conf: List[float], n_before: int) -> List[float]:
        """Berechnet die neue Confidence pro Merkmal.

        Die Confidence eines Merkmals ist ein EMA seiner Stabilität.
        Konsistente Samples (kleine Abweichung zwischen alt und neu)
        erhöhen sie; große Sprünge senken sie wieder.
        """
        alpha = CONF_ALPHA_EARLY if n_before < CONF_EARLY_LIMIT else CONF_ALPHA_LATE
        out = list(conf)
        for i in range(len(old)):
            deviation = abs(new[i] - old[i])
            # Punkt-Vertrauen: 1.0 bei perfekter Übereinstimmung, 0.0 bei sehr
            # großer Abweichung. Skala 0.5 = praktische Sättigung.
            point_conf = max(0.0, 1.0 - deviation * 2.0)
            out[i] = (1.0 - alpha) * out[i] + alpha * point_conf
        return out

    # ----------------------------------------------------------- helpers

    def profile_confidence(self) -> float:
        """Durchschnittliche Confidence über alle Merkmale, [0, 1]."""
        conf = self.data.get("confidence", [])
        if not conf:
            return 0.0
        return sum(conf) / len(conf)

    # ----------------------------------------------------------- inspect

    def inspect(self) -> str:
        """Menschlich lesbarer Status der Linse."""
        profile = self.data["profile"]
        user = self.data.get("user", "?")
        n = self.data.get("sample_count", 0)

        if n == 0:
            return (
                f"User:                 {user}\n"
                f"Status:               leer – noch keine Samples\n"
                f"Schema-Version:       {self.data.get('schema_version')}\n"
                f"Profil-Dimension:     {self.data.get('profile_dim')}\n"
                f"Pfad:                 {self.path}\n"
            )

        style = self.nano.classify(profile)
        d = self.nano.depth(profile)
        topics = self.nano.top_topics(profile, n=3) or ["–"]
        cognition = self.nano.top_cognitive(profile, n=3) or ["–"]
        conf = self.profile_confidence()
        last_upd = time.strftime("%Y-%m-%d %H:%M:%S",
                                 time.localtime(self.data.get("last_updated", 0)))
        created = time.strftime("%Y-%m-%d %H:%M:%S",
                                time.localtime(self.data.get("created_at", 0)))

        # Aktive Regeln
        rules = self.data.get("interaction_rules", {})
        active_rules = [k for k, v in rules.items() if v]
        rules_str = ", ".join(active_rules) if active_rules else "(keine aktiv)"

        # Charakteristische Merkmale: Aussagekraft × Confidence.
        # So tauchen "0 mit Confidence 0.5" NICHT als prägende Eigenschaften auf,
        # sondern echte Signaturen wie eine ausgeprägte Wortlänge.
        conf_list = self.data.get("confidence", [])
        all_labels = (list(STRUCTURE_LABELS) + list(TOPIC_LABELS)
                      + list(COGNITIVE_LABELS) + [f"reserve_{i}" for i in range(6)])
        scored = []
        for i, lbl in enumerate(all_labels):
            val = profile[i] if i < len(profile) else 0.0
            c = conf_list[i] if i < len(conf_list) else 0.0
            score = abs(val) * c
            scored.append((lbl, val, c, score))
        scored.sort(key=lambda x: x[3], reverse=True)
        # Nur Merkmale anzeigen, die nicht-trivial sind
        meaningful = [(lbl, v, c) for lbl, v, c, s in scored if s > 0.02][:4]
        if meaningful:
            top_conf = ", ".join(f"{lbl} (Wert {v:.2f}, Konf. {c:.2f})"
                                 for lbl, v, c in meaningful)
        else:
            top_conf = "(noch keine ausgeprägt)"

        return (
            f"User:                 {user}\n"
            f"Stil:                 {style}\n"
            f"Tiefe:                {d}/10\n"
            f"Themen-Schwerpunkte:  {', '.join(topics)}\n"
            f"Denkweise:            {', '.join(cognition)}\n"
            f"Profil-Sicherheit:    {conf*100:.0f} %\n"
            f"Prägende Merkmale:    {top_conf}\n"
            f"Samples:              {n}\n"
            f"Aktive Regeln:        {rules_str}\n"
            f"Schema-Version:       {self.data.get('schema_version')}\n"
            f"Profil-Dimension:     {self.data.get('profile_dim')}\n"
            f"Erstellt:             {created}\n"
            f"Zuletzt aktualisiert: {last_upd}\n"
            f"Pfad:                 {self.path}\n"
        )

    # ----------------------------------------------------------- rules

    def set_rule(self, key: str, value: bool) -> None:
        """Setzt eine Interaktionsregel."""
        if key not in DEFAULT_INTERACTION_RULES and key not in RULE_TEXT:
            raise KeyError(f"Unbekannte Interaktionsregel: {key}")
        self.data["interaction_rules"][key] = bool(value)
        self._save()

    def reset(self, keep_rules: bool = True) -> None:
        """Setzt das Profil zurück, behält optional die Regeln."""
        rules = dict(self.data.get("interaction_rules", {})) if keep_rules else dict(DEFAULT_INTERACTION_RULES)
        user = self.data.get("user", "User")
        created = self.data.get("created_at", time.time())
        self.data = self._create_new(user)
        self.data["interaction_rules"] = rules
        self.data["created_at"] = created
        self._save()


# ---------------------------------------------------------------------------
# Selbsttest
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "Jakob.lens")
        lens = LensCapsule(p, user_name="Jakob")

        sample_texts = [
            "Warum trennen wir Training, Chat und WebUI? Weil jede Ebene eine "
            "andere Ursache und ein anderes Ziel hat. Architektur ist mehr als "
            "ein Patch – erst die Diagnose, dann der Vorschlag.",

            "Das System hat mehrere Ebenen: Daten, Modelle, Schnittstellen. "
            "Wenn wir die Wechselwirkungen nicht analysieren, finden wir den "
            "Fehler nicht. Welche Komponente verursacht das Problem?",

            "Ich plane eine Roadmap in drei Phasen. Phase 1: Diagnose. "
            "Phase 2: Architekturentscheidung. Phase 3: Umsetzung. "
            "Wir bauen, testen, deployen.",
        ]

        # Regeln setzen
        lens.set_rule("prefer_architecture_over_patching", True)
        lens.set_rule("separate_concerns_training_chat_webui", True)
        lens.set_rule("diagnose_before_propose", True)
        lens.set_rule("prefer_direct_technical_language", True)

        for t in sample_texts:
            report = lens.extract(t)
            print("EXTRACT:", report)

        print("\n--- INSPECT ---")
        print(lens.inspect())

        print("--- INJECT (normal) ---")
        print(lens.inject("normal"))

        print("\n--- INJECT (compact) ---")
        print(lens.inject("compact"))

        print("\n--- INJECT (strict) ---")
        print(lens.inject("strict"))
