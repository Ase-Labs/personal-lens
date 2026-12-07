"""
nano_ki.py
==========

Personal Lens – Nano-KI für statistische Merkmalsextraktion.

Diese Klasse extrahiert einen 38-dimensionalen Merkmalsvektor aus Text:

    [14 Struktur] + [12 Themen] + [6 Kognition] + [6 Reserve] = 38 floats

Sie verwendet ausschließlich die Python-Standardbibliothek (re, math).
Es gibt keine neuronalen Netze, keine externen Modelle, keine Embeddings
und keine Internetzugriffe. Inspiriert von Computational Stylometry und
kognitiver Stilanalyse.

Designprinzipien
----------------
1. Die *Datei* speichert keine Wörter und keine Texte. Wortlisten leben
   ausschließlich im Programmcode (dieser Datei) und werden nie persistiert.
2. Alle Merkmale werden in den Wertebereich [-1, 1] bzw. [0, 1] gebracht,
   damit gleitende Mittelwerte und Abstandsberechnungen stabil bleiben.
3. Sehr kurze Texte (<5 Wörter) liefern einen Null-Vektor zurück, um
   das Profil nicht durch Rauschen zu vergiften.

Copyright © 2026 AHMET Ase. Kommerzielle Nutzung nicht erlaubt.
"""

from __future__ import annotations

import math
import re
from typing import Dict, List, Tuple

# ---------------------------------------------------------------------------
# Vektor-Layout
# ---------------------------------------------------------------------------

PROFILE_DIM = 38

# Indizes der Untervektoren – nach außen hin garantiert stabil.
IDX_STRUCTURE = (0, 14)    # 14 Merkmale: Index 0..13
IDX_TOPICS    = (14, 26)   # 12 Merkmale: Index 14..25
IDX_COGNITION = (26, 32)   # 6 Merkmale:  Index 26..31
IDX_RESERVE   = (32, 38)   # 6 Reserve:   Index 32..37


# ---------------------------------------------------------------------------
# Struktur-Merkmale (Reihenfolge muss STABIL bleiben für Profilkompatibilität)
# ---------------------------------------------------------------------------

STRUCTURE_LABELS: Tuple[str, ...] = (
    "word_count",          # 0  Worthäufigkeit (tanh-skaliert)
    "avg_word_length",     # 1  Ø-Wortlänge
    "avg_sentence_length", # 2  Ø-Satzlänge
    "question_ratio",      # 3  Frageanteil
    "exclamation_ratio",   # 4  Ausrufeanteil
    "modal_ratio",         # 5  Modalverben
    "first_person_ratio",  # 6  Ich-Anteil
    "second_person_ratio", # 7  Du/Sie-Anteil
    "conjunction_ratio",   # 8  Konjunktionen / Hypotaxe
    "negation_ratio",      # 9  Negationen
    "abstract_ratio",      # 10 Abstrakta-Anteil
    "number_ratio",        # 11 Zahlenanteil
    "lexical_diversity",   # 12 Type-Token-Ratio
    "uppercase_ratio",     # 13 Reserve-Struktur: Großschreib-Anteil
)
assert len(STRUCTURE_LABELS) == 14

# Wortlisten für Struktur-Klassifikation (deutsch + englisch).
MODAL_WORDS = {
    "können","kann","könnte","möchte","möchten","sollte","sollten","müsste",
    "müssen","muss","dürfte","mag","würde","würden","kann","mögen","wollen",
    "would","could","should","might","may","must","can",
}
FIRST_PERSON = {"ich","mir","mich","mein","meine","meiner","meines","wir","uns","unser","i","me","my","mine","we","us","our"}
SECOND_PERSON = {"du","dich","dir","dein","deine","sie","ihnen","ihr","euch","you","your","yours"}
CONJUNCTIONS = {
    "weil","denn","obwohl","obgleich","während","sodass","damit","falls","wenn",
    "und","aber","oder","sondern","jedoch","trotzdem","dennoch","deshalb","daher",
    "because","although","while","whereas","therefore","however","but","and","or","so",
}
NEGATIONS = {"nicht","kein","keine","keinen","keiner","keines","nie","niemals","nichts","ohne","not","no","never","none","without"}

# Abstrakta erkennen wir heuristisch über typische deutsche Endungen.
ABSTRACT_SUFFIXES = ("heit","keit","ung","tum","schaft","tion","sion","ität","ismus","ismus","mus")
ABSTRACT_SUFFIXES_EN = ("tion","sion","ment","ity","ness","ence","ance","ism","ship")


# ---------------------------------------------------------------------------
# Themen-Wortlisten (12 universelle Felder)
# ---------------------------------------------------------------------------

TOPIC_LABELS: Tuple[str, ...] = (
    "Physik","Mathematik","Informatik","Philosophie","Emotion","Alltag",
    "Wissenschaft","Technik","Kunst","Gesellschaft","Wirtschaft","Spiritualität",
)
assert len(TOPIC_LABELS) == 12

TOPIC_KEYWORDS: Dict[str, set] = {
    "Physik": {
        "physik","quanten","relativität","kraft","energie","teilchen","feld","photon","gravitation",
        "physics","quantum","relativity","force","energy","particle","photon","gravity",
    },
    "Mathematik": {
        "mathematik","gleichung","beweis","funktion","integral","ableitung","vektor","matrix",
        "math","mathematics","equation","proof","function","integral","derivative","vector","matrix","theorem",
    },
    "Informatik": {
        "code","algorithmus","funktion","variable","klasse","python","javascript","datenbank","server",
        "client","api","bug","commit","repo","compiler","algorithm","class","module","function",
    },
    "Philosophie": {
        "philosophie","ethik","moral","sinn","bewusstsein","wahrheit","existenz","metaphysik",
        "philosophy","ethics","morality","meaning","consciousness","truth","existence",
    },
    "Emotion": {
        "fühle","gefühl","emotion","traurig","glücklich","wütend","angst","liebe","hass","freude",
        "feel","feeling","emotion","sad","happy","angry","fear","love","hate","joy",
    },
    "Alltag": {
        "kaffee","essen","schlafen","arbeiten","schule","wochenende","familie","freunde",
        "coffee","food","sleep","work","school","weekend","family","friends","home",
    },
    "Wissenschaft": {
        "studie","experiment","hypothese","theorie","forschung","biologie","chemie","medizin",
        "study","experiment","hypothesis","theory","research","biology","chemistry","medicine",
    },
    "Technik": {
        "maschine","motor","strom","schaltung","gerät","hardware","sensor","roboter","ingenieur",
        "machine","engine","circuit","device","hardware","sensor","robot","engineer",
    },
    "Kunst": {
        "kunst","musik","film","roman","gedicht","malerei","ästhetik","komposition","stil",
        "art","music","movie","novel","poem","painting","aesthetic","composition","style",
    },
    "Gesellschaft": {
        "politik","gesellschaft","kultur","staat","demokratie","gerechtigkeit","gemeinschaft",
        "politics","society","culture","state","democracy","justice","community",
    },
    "Wirtschaft": {
        "geld","markt","investition","bank","aktie","gewinn","umsatz","kunde","unternehmen",
        "money","market","investment","bank","stock","profit","revenue","customer","company",
    },
    "Spiritualität": {
        "gott","seele","gebet","meditation","glaube","spiritualität","karma","zen",
        "god","soul","prayer","meditation","faith","spirituality","karma","zen",
    },
}


# ---------------------------------------------------------------------------
# Kognitive Marker (6 Denkoperationen)
# ---------------------------------------------------------------------------

COGNITIVE_LABELS: Tuple[str, ...] = (
    "Analyse","Kritik","Systemdenken","Planung","Umsetzung","Abstraktion",
)
assert len(COGNITIVE_LABELS) == 6

COGNITIVE_KEYWORDS: Dict[str, set] = {
    "Analyse": {
        "warum","wieso","weshalb","ursache","grund","analyse","struktur","zerlegen","untersuchen",
        "why","cause","reason","analysis","analyze","structure","break","examine",
    },
    "Kritik": {
        "fehler","falsch","problem","widerspruch","unstimmigkeit","schwach","mangel","bug","fehlerhaft",
        "error","wrong","problem","contradiction","inconsistent","weakness","issue","flaw","bug",
    },
    "Systemdenken": {
        "system","ebene","schicht","wechselwirkung","architektur","komponente","modul","gesamtbild",
        "system","layer","level","interaction","architecture","component","module","big picture",
    },
    "Planung": {
        "phase","roadmap","schritt","ziel","strategie","plan","etappe","meilenstein","ablauf",
        "phase","roadmap","step","goal","strategy","plan","milestone","schedule",
    },
    "Umsetzung": {
        "bauen","implementieren","umsetzen","starten","testen","ausführen","deployen","schreiben",
        "build","implement","deploy","run","test","execute","write","launch","ship",
    },
    "Abstraktion": {
        "prinzip","konzept","modell","theorie","allgemein","grundsatz","muster","abstrakt",
        "principle","concept","model","theory","general","pattern","abstract","framework",
    },
}


# ---------------------------------------------------------------------------
# Stil-Klassifikator (Regelbasiert, transparent)
# ---------------------------------------------------------------------------

# Jede Regel: (Label, Bedingung als Lambda über profile-Liste).
# Bedingungen prüfen Merkmals-Schwellen.
def _structure(p: List[float], name: str) -> float:
    return p[STRUCTURE_LABELS.index(name)]

def _cognition(p: List[float], name: str) -> float:
    base = IDX_COGNITION[0]
    return p[base + COGNITIVE_LABELS.index(name)]


# ---------------------------------------------------------------------------
# Hilfsfunktionen
# ---------------------------------------------------------------------------

_WORD_RE = re.compile(r"[A-Za-zÄÖÜäöüß]+", re.UNICODE)
_SENT_RE = re.compile(r"[.!?]+")

def _tokenize_words(text: str) -> List[str]:
    """Reine Wort-Tokenisierung (keine Zahlen, keine Satzzeichen)."""
    return [m.group(0).lower() for m in _WORD_RE.finditer(text)]


def _sentence_count(text: str) -> int:
    """Anzahl Satzendezeichen, mindestens 1."""
    n = len([m for m in _SENT_RE.finditer(text) if m.group(0)])
    return max(n, 1)


def _safe_div(a: float, b: float, default: float = 0.0) -> float:
    return a / b if b > 0 else default


# ---------------------------------------------------------------------------
# NanoKi
# ---------------------------------------------------------------------------

class NanoKi:
    """Statistische Merkmalsextraktion für die Personal Lens.

    Eine NanoKi-Instanz hat keinen Zustand – sie ist ein Werkzeug.
    Alle Methoden sind seiteneffektfrei.
    """

    # ---------------------------------------------------------- text_to_vector

    def text_to_vector(self, text: str) -> List[float]:
        """Wandelt einen Text in einen 38-D-Merkmalsvektor um.

        Bei zu wenig Text (<5 Wörter) wird ein Null-Vektor zurückgegeben,
        damit Rauschen das Profil nicht verfälschen kann.
        """
        if not text or not text.strip():
            return [0.0] * PROFILE_DIM

        # Tokenisierung
        words_raw = _tokenize_words(text)
        word_count = len(words_raw)

        if word_count < 5:
            return [0.0] * PROFILE_DIM

        # Sonderzeichen & Sätze
        char_count = max(len(text), 1)
        sentence_count = _sentence_count(text)
        question_count = text.count("?")
        exclamation_count = text.count("!")
        number_count = sum(1 for c in text if c.isdigit())
        upper_count = sum(1 for c in text if c.isupper())

        # 1) Struktur-Merkmale
        structure = [0.0] * 14

        # word_count: tanh-skaliert auf [-1, 1], Skala 0..200 Wörter
        structure[0] = math.tanh(word_count / 200.0)
        # avg word length: tanh skaliert, Skala 0..12
        avg_wlen = sum(len(w) for w in words_raw) / word_count
        structure[1] = math.tanh(avg_wlen / 12.0)
        # avg sentence length: Skala 0..40 Wörter pro Satz
        avg_slen = word_count / sentence_count
        structure[2] = math.tanh(avg_slen / 40.0)
        # frage / ausruf
        structure[3] = _safe_div(question_count, sentence_count)
        structure[4] = _safe_div(exclamation_count, sentence_count)
        # modal, ich, du, conj, neg
        words_set_list = words_raw  # echte Vorkommen für Anteile
        structure[5] = _safe_div(sum(1 for w in words_set_list if w in MODAL_WORDS), word_count)
        structure[6] = _safe_div(sum(1 for w in words_set_list if w in FIRST_PERSON), word_count)
        structure[7] = _safe_div(sum(1 for w in words_set_list if w in SECOND_PERSON), word_count)
        structure[8] = _safe_div(sum(1 for w in words_set_list if w in CONJUNCTIONS), word_count)
        structure[9] = _safe_div(sum(1 for w in words_set_list if w in NEGATIONS), word_count)
        # Abstrakta-Anteil
        abstract_n = sum(
            1 for w in words_set_list
            if w.endswith(ABSTRACT_SUFFIXES) or w.endswith(ABSTRACT_SUFFIXES_EN)
        )
        structure[10] = _safe_div(abstract_n, word_count)
        # Zahlen-Anteil (Zeichenbasis, normiert auf Wortzahl/10 ~ Skalierung)
        structure[11] = math.tanh(number_count / max(char_count * 0.05, 1.0))
        # Lexikalische Vielfalt (TTR), bei sehr kurzen Texten gestaucht
        structure[12] = _safe_div(len(set(words_set_list)), word_count)
        # Großschreib-Anteil (kann auf Hervorhebung deuten)
        structure[13] = _safe_div(upper_count, char_count)

        # 2) Themen-Merkmale (12)
        topics = [0.0] * 12
        for i, label in enumerate(TOPIC_LABELS):
            kws = TOPIC_KEYWORDS[label]
            hits = sum(1 for w in words_set_list if w in kws)
            topics[i] = _safe_div(hits, word_count) * 10.0  # *10 für besseren Wertebereich
            if topics[i] > 1.0:
                topics[i] = 1.0

        # 3) Kognitions-Merkmale (6)
        cognition = [0.0] * 6
        for i, label in enumerate(COGNITIVE_LABELS):
            kws = COGNITIVE_KEYWORDS[label]
            hits = sum(1 for w in words_set_list if w in kws)
            cognition[i] = _safe_div(hits, word_count) * 15.0  # etwas stärkere Skalierung
            if cognition[i] > 1.0:
                cognition[i] = 1.0

        # 4) Reserve (alle 0.0 – für künftige Erweiterungen)
        reserve = [0.0] * 6

        return structure + topics + cognition + reserve

    # ---------------------------------------------------------- blend

    @staticmethod
    def blend(old: List[float], new: List[float], beta: float = 0.92) -> List[float]:
        """Gleitender Mittelwert: result = beta * old + (1-beta) * new.

        beta nahe 1.0 = sehr träge (Profil ändert sich langsam)
        beta nahe 0.0 = sehr schnell (Profil folgt jedem Text)

        Standard 0.92 bedeutet: ein neuer Text trägt 8% zum Profil bei.
        """
        if len(old) != len(new):
            raise ValueError(f"blend: Dimensionen ungleich ({len(old)} vs {len(new)})")
        return [beta * o + (1.0 - beta) * n for o, n in zip(old, new)]

    # ---------------------------------------------------------- distance

    @staticmethod
    def distance(v1: List[float], v2: List[float]) -> float:
        """Normalisierter euklidischer Abstand auf etwa [0, 1].

        Da alle Merkmale in [-1, 1] bzw. [0, 1] liegen und nur Subvektoren
        mit unterschiedlicher Skala enthalten sind, normieren wir grob
        durch Division durch sqrt(dim). Werte > ~0.6 deuten auf einen
        deutlichen Ausreißer hin.
        """
        if len(v1) != len(v2):
            raise ValueError(f"distance: Dimensionen ungleich ({len(v1)} vs {len(v2)})")
        s = sum((a - b) ** 2 for a, b in zip(v1, v2))
        return math.sqrt(s) / math.sqrt(len(v1))

    # ---------------------------------------------------------- classify

    def classify(self, profile: List[float]) -> str:
        """Liefert ein gut lesbares Stil-Label.

        Kombiniert dominante kognitive Marker mit Struktur-Signalen.
        """
        # Dominante Kognition (Top 2)
        cog_top = self.top_cognitive(profile, n=2)

        # Strukturelle Modifikatoren
        if not cog_top:
            base = "neutral"
        elif "Analyse" in cog_top and "Systemdenken" in cog_top:
            base = "analytisch-systemisch"
        elif "Kritik" in cog_top and "Analyse" in cog_top:
            base = "kritisch-analytisch"
        elif "Planung" in cog_top and "Umsetzung" in cog_top:
            base = "planend-pragmatisch"
        elif "Abstraktion" in cog_top:
            base = "abstrakt-konzeptionell"
        elif "Umsetzung" in cog_top:
            base = "pragmatisch-umsetzungsorientiert"
        elif "Kritik" in cog_top:
            base = "kritisch"
        elif "Analyse" in cog_top:
            base = "analytisch"
        elif "Systemdenken" in cog_top:
            base = "systemisch"
        else:
            base = "-".join(c.lower() for c in cog_top)

        # Tonus über Frage- und Modalwortanteil
        q_ratio = _structure(profile, "question_ratio")
        modal = _structure(profile, "modal_ratio")
        if q_ratio > 0.45:
            base += " (explorativ)"
        elif modal > 0.08:
            base += " (differenzierend)"

        return base

    # ---------------------------------------------------------- depth

    def depth(self, profile: List[float]) -> int:
        """Tiefe 1..10 aus Struktur+Kognition.

        Hohe Tiefe = lange Sätze, viele Abstrakta, viel Analyse/Abstraktion.
        """
        score = 0.0
        score += _structure(profile, "avg_sentence_length") * 2.5    # max ~2.5
        score += _structure(profile, "avg_word_length") * 1.5        # max ~1.5
        score += _structure(profile, "abstract_ratio") * 8.0         # max ~ 1-2
        score += _structure(profile, "conjunction_ratio") * 5.0      # max ~ 1
        score += _cognition(profile, "Analyse") * 2.0
        score += _cognition(profile, "Abstraktion") * 2.0
        score += _cognition(profile, "Systemdenken") * 1.5

        # In den Bereich [1, 10] mappen
        depth = int(round(1 + min(score, 9.0)))
        return max(1, min(10, depth))

    # ---------------------------------------------------------- top_topics

    def top_topics(self, profile: List[float], n: int = 3,
                   min_score: float = 0.02) -> List[str]:
        """Liefert die n stärksten Themenfelder."""
        start, end = IDX_TOPICS
        scored = list(zip(TOPIC_LABELS, profile[start:end]))
        scored.sort(key=lambda x: x[1], reverse=True)
        return [label for label, s in scored[:n] if s >= min_score]

    # ---------------------------------------------------------- top_cognitive

    def top_cognitive(self, profile: List[float], n: int = 3,
                      min_score: float = 0.015) -> List[str]:
        """Liefert die n stärksten kognitiven Marker."""
        start, end = IDX_COGNITION
        scored = list(zip(COGNITIVE_LABELS, profile[start:end]))
        scored.sort(key=lambda x: x[1], reverse=True)
        return [label for label, s in scored[:n] if s >= min_score]


# ---------------------------------------------------------------------------
# Selbsttest
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    nk = NanoKi()
    sample = (
        "Warum trennen wir Training, Chat und WebUI? Weil jede Ebene eine "
        "andere Ursache und ein anderes Ziel hat. Ich denke in Architekturen, "
        "nicht in Patches. Erst die Diagnose, dann der Vorschlag."
    )
    v = nk.text_to_vector(sample)
    print(f"Profil-Dim:        {len(v)}")
    print(f"Stil:              {nk.classify(v)}")
    print(f"Tiefe:             {nk.depth(v)}/10")
    print(f"Themen:            {', '.join(nk.top_topics(v)) or '–'}")
    print(f"Denkweise:         {', '.join(nk.top_cognitive(v)) or '–'}")
