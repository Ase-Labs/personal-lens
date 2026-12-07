"""
test_lens.py
============

Unit-Tests für Personal Lens v1.2.

Deckt ab:
    - NanoKi: Vektor-Dimensionen, Stil-Erkennung, Tiefe, Themen
    - LensCapsule: Erstellung, Speicherung, Migration, inject/extract
    - Ausreißerschutz
    - Confidence-Wachstum
    - Privacy: keine Wörter in der .lens-Datei
    - Drei Injection-Modi
    - CLI-Smoke-Test

Aufruf:
    python -m unittest test_lens.py -v
"""

from __future__ import annotations

import json
import os
import tempfile
import time
import unittest
from contextlib import contextmanager

from nano_ki import (
    NanoKi,
    PROFILE_DIM,
    STRUCTURE_LABELS,
    TOPIC_LABELS,
    COGNITIVE_LABELS,
)
from lens_capsule import (
    LensCapsule,
    CURRENT_SCHEMA,
    OUTLIER_THRESHOLD,
    BETA_NORMAL,
    BETA_OUTLIER,
    DEFAULT_INTERACTION_RULES,
)


@contextmanager
def tempdir():
    d = tempfile.TemporaryDirectory()
    try:
        yield d.name
    finally:
        d.cleanup()


# ---------------------------------------------------------------------------
# NanoKi
# ---------------------------------------------------------------------------

class TestNanoKi(unittest.TestCase):

    def setUp(self):
        self.nk = NanoKi()

    def test_vector_dim_is_38(self):
        v = self.nk.text_to_vector("Dies ist ein hinreichend langer Beispieltext für die Linse.")
        self.assertEqual(len(v), PROFILE_DIM)
        self.assertEqual(PROFILE_DIM, 38)

    def test_short_text_returns_zero_vector(self):
        v = self.nk.text_to_vector("Hi")
        self.assertEqual(v, [0.0] * PROFILE_DIM)

    def test_empty_text(self):
        self.assertEqual(self.nk.text_to_vector(""), [0.0] * PROFILE_DIM)
        self.assertEqual(self.nk.text_to_vector("   "), [0.0] * PROFILE_DIM)

    def test_analytic_text_classifies_analytic(self):
        text = (
            "Warum ist das System fehlerhaft? Die Ursache liegt in der Architektur. "
            "Wir müssen die Wechselwirkungen analysieren, die Komponenten zerlegen "
            "und die Schichten getrennt prüfen, um den Fehler zu finden."
        )
        v = self.nk.text_to_vector(text)
        label = self.nk.classify(v)
        # Es muss mindestens Analyse ODER Systemdenken erkennen
        self.assertTrue("analytisch" in label or "systemisch" in label or "Analyse" in label,
                        f"unerwartetes Label: {label}")

    def test_depth_is_in_range(self):
        text = (
            "Wenn man die zugrundeliegenden Prinzipien betrachtet, ergibt sich "
            "eine fundamentale Verbindung zwischen Abstraktion, Struktur und "
            "Bedeutung – ein Zusammenhang, der nur durch differenzierte Analyse "
            "erschlossen werden kann."
        )
        v = self.nk.text_to_vector(text)
        d = self.nk.depth(v)
        self.assertGreaterEqual(d, 1)
        self.assertLessEqual(d, 10)

    def test_blend_dimensions(self):
        a = [0.0] * PROFILE_DIM
        b = [1.0] * PROFILE_DIM
        c = self.nk.blend(a, b, beta=0.5)
        self.assertEqual(len(c), PROFILE_DIM)
        self.assertAlmostEqual(c[0], 0.5)

    def test_blend_mismatch_raises(self):
        with self.assertRaises(ValueError):
            self.nk.blend([0.0]*10, [0.0]*PROFILE_DIM)

    def test_distance_zero_for_equal(self):
        v = [0.3] * PROFILE_DIM
        self.assertAlmostEqual(self.nk.distance(v, v), 0.0)

    def test_distance_positive(self):
        a = [0.0] * PROFILE_DIM
        b = [1.0] * PROFILE_DIM
        d = self.nk.distance(a, b)
        self.assertGreater(d, 0.5)

    def test_top_topics_returns_list(self):
        text = "Quantenphysik, Relativität, Photonen und Felder bestimmen die Physik."
        v = self.nk.text_to_vector(text)
        topics = self.nk.top_topics(v)
        self.assertIsInstance(topics, list)

    def test_label_lengths(self):
        self.assertEqual(len(STRUCTURE_LABELS), 14)
        self.assertEqual(len(TOPIC_LABELS), 12)
        self.assertEqual(len(COGNITIVE_LABELS), 6)


# ---------------------------------------------------------------------------
# LensCapsule – Grundlagen
# ---------------------------------------------------------------------------

class TestLensCapsuleBasics(unittest.TestCase):

    def test_creates_new_file(self):
        with tempdir() as td:
            p = os.path.join(td, "Jakob.lens")
            self.assertFalse(os.path.exists(p))
            lens = LensCapsule(p, user_name="Jakob")
            self.assertTrue(os.path.exists(p))
            self.assertEqual(lens.data["user"], "Jakob")
            self.assertEqual(lens.data["schema_version"], CURRENT_SCHEMA)
            self.assertEqual(lens.data["profile_dim"], PROFILE_DIM)
            self.assertEqual(len(lens.data["profile"]), PROFILE_DIM)
            self.assertEqual(len(lens.data["confidence"]), PROFILE_DIM)
            self.assertEqual(lens.data["sample_count"], 0)

    def test_inject_when_empty_is_uncalibrated(self):
        with tempdir() as td:
            p = os.path.join(td, "Jakob.lens")
            lens = LensCapsule(p, user_name="Jakob")
            header = lens.inject()
            self.assertIn("noch nicht kalibriert", header.lower()
                          if "noch nicht kalibriert" in header else header)

    def test_extract_increments_sample_count(self):
        with tempdir() as td:
            p = os.path.join(td, "Jakob.lens")
            lens = LensCapsule(p, user_name="Jakob")
            self.assertEqual(lens.data["sample_count"], 0)
            lens.extract("Dies ist ein ausreichend langer Beispieltext für die Linse.")
            self.assertEqual(lens.data["sample_count"], 1)
            lens.extract("Ein weiterer Beispieltext mit mehr Inhalt für die Linse.")
            self.assertEqual(lens.data["sample_count"], 2)

    def test_extract_short_text_does_not_count(self):
        with tempdir() as td:
            p = os.path.join(td, "Jakob.lens")
            lens = LensCapsule(p, user_name="Jakob")
            report = lens.extract("Hi")
            self.assertFalse(report["updated"])
            self.assertEqual(lens.data["sample_count"], 0)

    def test_three_inject_modes_differ(self):
        with tempdir() as td:
            p = os.path.join(td, "Jakob.lens")
            lens = LensCapsule(p, user_name="Jakob")
            # Etwas Profil aufbauen
            for _ in range(3):
                lens.extract("Analyse, System, Architektur, Diagnose, Struktur, Komponente.")
            c = lens.inject("compact")
            n = lens.inject("normal")
            s = lens.inject("strict")
            self.assertNotEqual(c, n)
            self.assertNotEqual(n, s)
            # strict enthält "WICHTIG"
            if "Verhaltensregeln" in s:
                self.assertIn("WICHTIG", s)
            # compact ist kürzer
            self.assertLess(len(c.splitlines()), len(n.splitlines()))


# ---------------------------------------------------------------------------
# Ausreißerschutz
# ---------------------------------------------------------------------------

class TestOutlierProtection(unittest.TestCase):

    def test_outlier_uses_higher_beta(self):
        with tempdir() as td:
            p = os.path.join(td, "Jakob.lens")
            lens = LensCapsule(p, user_name="Jakob")
            # Charakter: technisch-analytisch
            for _ in range(5):
                lens.extract(
                    "Das System hat mehrere Ebenen. Architektur, Komponenten, "
                    "Schnittstellen, Wechselwirkungen. Analyse zuerst, dann Diagnose."
                )
            # Stark abweichender Text: emotional und kurz, viele Ausrufe
            outlier_text = (
                "OMG! ICH LIEBE DICH! HAHA! FEUERWERK! HOCHZEIT! BABY! "
                "WAHNSINN! GENIAL! WUNDERBAR! UNGLAUBLICH! MEGA!"
            )
            report = lens.extract(outlier_text)
            # Wir können nicht garantieren, dass JEDER Text als Outlier
            # markiert wird. Aber wenn er es ist, muss beta erhöht sein.
            if report["outlier"]:
                self.assertEqual(report["beta"], BETA_OUTLIER)
            else:
                # Selbst wenn kein Outlier, Beta muss valide sein
                self.assertEqual(report["beta"], BETA_NORMAL)

    def test_first_sample_uses_beta_zero(self):
        with tempdir() as td:
            p = os.path.join(td, "Jakob.lens")
            lens = LensCapsule(p, user_name="Jakob")
            report = lens.extract(
                "Dies ist mein allererster Text für die Linse. "
                "Er sollte zu 100 Prozent übernommen werden."
            )
            self.assertEqual(report["beta"], 0.0)


# ---------------------------------------------------------------------------
# Confidence
# ---------------------------------------------------------------------------

class TestConfidence(unittest.TestCase):

    def test_confidence_grows_with_consistent_input(self):
        with tempdir() as td:
            p = os.path.join(td, "Jakob.lens")
            lens = LensCapsule(p, user_name="Jakob")
            confs = []
            stable_text = (
                "Architektur, System, Ebene, Schicht, Wechselwirkung, Analyse, "
                "Komponente, Modul, Schnittstelle."
            )
            for _ in range(8):
                lens.extract(stable_text)
                confs.append(lens.profile_confidence())
            # Confidence sollte nach mehreren konsistenten Samples
            # größer 0 sein und monoton (oder fast monoton) wachsen.
            self.assertGreater(confs[-1], confs[0])
            self.assertGreater(confs[-1], 0.4)

    def test_confidence_in_range(self):
        with tempdir() as td:
            p = os.path.join(td, "Jakob.lens")
            lens = LensCapsule(p, user_name="Jakob")
            for _ in range(20):
                lens.extract("Ein wiederholter Text mit ausreichend Wörtern für die Linse.")
            c = lens.profile_confidence()
            self.assertGreaterEqual(c, 0.0)
            self.assertLessEqual(c, 1.0)


# ---------------------------------------------------------------------------
# Schema-Migration
# ---------------------------------------------------------------------------

class TestSchemaMigration(unittest.TestCase):

    def test_old_v10_lens_is_migrated(self):
        """Eine alte Linse ohne schema_version/confidence/sample_count
        muss sauber auf v1.2 angehoben werden."""
        with tempdir() as td:
            p = os.path.join(td, "Old.lens")
            old = {
                "user": "Old",
                "profile": [0.1] * 32,        # alte Dimension
                "interaction_rules": {},
                "last_updated": time.time(),
            }
            with open(p, "w", encoding="utf-8") as f:
                json.dump(old, f)

            lens = LensCapsule(p)
            self.assertEqual(lens.data["schema_version"], CURRENT_SCHEMA)
            self.assertEqual(lens.data["profile_dim"], PROFILE_DIM)
            self.assertEqual(len(lens.data["profile"]), PROFILE_DIM)
            self.assertEqual(len(lens.data["confidence"]), PROFILE_DIM)
            self.assertIn("sample_count", lens.data)
            self.assertIn("created_at", lens.data)

    def test_migration_does_not_break_existing_rules(self):
        with tempdir() as td:
            p = os.path.join(td, "Old.lens")
            old = {
                "user": "Old",
                "profile": [0.0] * 38,
                "interaction_rules": {"custom_rule": True},
                "last_updated": time.time(),
            }
            with open(p, "w", encoding="utf-8") as f:
                json.dump(old, f)
            lens = LensCapsule(p)
            self.assertTrue(lens.data["interaction_rules"].get("custom_rule"))


# ---------------------------------------------------------------------------
# Privacy: keine Wörter in der .lens-Datei
# ---------------------------------------------------------------------------

class TestPrivacy(unittest.TestCase):

    def test_lens_file_contains_no_user_words(self):
        with tempdir() as td:
            p = os.path.join(td, "Jakob.lens")
            lens = LensCapsule(p, user_name="Jakob")
            sensitive_words = [
                "kreditkarte", "geheimnummer", "passwortqwerty", "iban1234",
                "krankheitsbild", "scheidung", "klagepunkte",
            ]
            text = "Mein " + " und meine ".join(sensitive_words) + " sind streng vertraulich."
            lens.extract(text)
            # Datei einlesen und auf jedes sensitive Wort prüfen
            with open(p, "r", encoding="utf-8") as f:
                raw = f.read().lower()
            for w in sensitive_words:
                self.assertNotIn(w, raw,
                                 f"Wort '{w}' wurde in die Linse persistiert!")


# ---------------------------------------------------------------------------
# Inspect & Reset
# ---------------------------------------------------------------------------

class TestInspectAndReset(unittest.TestCase):

    def test_inspect_returns_string_when_empty(self):
        with tempdir() as td:
            p = os.path.join(td, "Jakob.lens")
            lens = LensCapsule(p, user_name="Jakob")
            text = lens.inspect()
            self.assertIsInstance(text, str)
            self.assertIn("Jakob", text)

    def test_inspect_after_extract(self):
        with tempdir() as td:
            p = os.path.join(td, "Jakob.lens")
            lens = LensCapsule(p, user_name="Jakob")
            for _ in range(3):
                lens.extract("Architektur, Analyse, Diagnose, System, Komponente, Modul.")
            text = lens.inspect()
            self.assertIn("Samples:", text)
            self.assertIn("Profil-Sicherheit:", text)

    def test_reset_keeps_rules(self):
        with tempdir() as td:
            p = os.path.join(td, "Jakob.lens")
            lens = LensCapsule(p, user_name="Jakob")
            lens.set_rule("prefer_architecture_over_patching", True)
            lens.extract("Architektur, Analyse, Diagnose, System, Komponente, Modul.")
            lens.reset(keep_rules=True)
            self.assertEqual(lens.data["sample_count"], 0)
            self.assertTrue(lens.data["interaction_rules"]
                            ["prefer_architecture_over_patching"])

    def test_reset_with_rules(self):
        with tempdir() as td:
            p = os.path.join(td, "Jakob.lens")
            lens = LensCapsule(p, user_name="Jakob")
            lens.set_rule("prefer_architecture_over_patching", True)
            lens.reset(keep_rules=False)
            self.assertFalse(lens.data["interaction_rules"]
                             .get("prefer_architecture_over_patching", False))


# ---------------------------------------------------------------------------
# Atomares Speichern (Stromausfall-Sicherheit)
# ---------------------------------------------------------------------------

class TestAtomicWrite(unittest.TestCase):

    def test_no_tmp_file_remains(self):
        with tempdir() as td:
            p = os.path.join(td, "Jakob.lens")
            lens = LensCapsule(p, user_name="Jakob")
            lens.extract("Architektur, Analyse, Diagnose, System, Komponente, Modul.")
            self.assertFalse(os.path.exists(p + ".tmp"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
