"""
app.py
======

Beispiel-Chat-Anwendung, die Personal Lens vor jeden LLM-Aufruf schaltet.

Diese Datei zeigt das saubere Integrationsmuster:

    USER-INPUT
        │
        ▼
    lens.inject(mode="normal")   ── erzeugt Personalisierungs-Header
        │
        ▼
    final_prompt = lens_header + "\n\n" + system_prompt + "\n\nUser: " + user_msg
        │
        ▼
    LLM (Maestro / Ollama / OpenAI / Claude API / …)
        │
        ▼
    Antwort an User ausgeben
        │
        ▼
    lens.extract(user_msg)   ── aktualisiert das Profil nur aus User-Text

Wichtige Designprinzipien
-------------------------
1. Die KI-Antwort wird NIE für `extract` verwendet – sonst lernt sich
   die Linse selbst statt den Menschen.
2. Die Linse ist ein **Layer vor dem Modell**, kein Bestandteil davon.
3. Die Backend-Wahl ist austauschbar. Standard ist Maestro (Windows-
   Named-Pipe), als Fallback gibt es einen einfachen Echo-Backend für
   Offline-Tests.

Aufruf
------
    python app.py --user Jakob
    python app.py --user Jakob --gguf "D:\\models\\llama-3-70b-q4.gguf"
    python app.py --user Jakob --backend echo            # Offline-Test
    python app.py --user Jakob --mode strict

Copyright © 2026 AHMET Ase. Kommerzielle Nutzung nicht erlaubt.
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Optional

from lens_capsule import LensCapsule


# ---------------------------------------------------------------------------
# Backend-Abstraktion
# ---------------------------------------------------------------------------

class ChatBackend:
    """Abstrakte Schnittstelle für jedes LLM-Backend."""

    def generate(self, prompt: str, n_tokens: int = 256) -> str:
        raise NotImplementedError

    def close(self) -> None:
        pass


class EchoBackend(ChatBackend):
    """Sehr einfacher Test-Backend ohne LLM.

    Liefert den Lens-Header und einen festen Antworttext zurück. Damit
    kann man die Linse auch ohne installiertes Maestro/Ollama prüfen.
    """

    def generate(self, prompt: str, n_tokens: int = 256) -> str:
        return (
            "[EchoBackend] – kein echtes LLM angeschlossen.\n"
            "Empfangener Prompt (gekürzt):\n"
            + "\n".join("  " + ln for ln in prompt.splitlines()[:12])
            + ("\n  …" if len(prompt.splitlines()) > 12 else "")
        )


class MaestroBackend(ChatBackend):
    """Backend für den Maestro Unified Daemon (Windows, Named Pipe).

    Erfordert ``maestro_unified_client.py`` im PYTHONPATH und einen
    laufenden Daemon. Falls der Daemon nicht erreichbar oder die GPU
    nicht initialisiert ist, fällt der Konstruktor auf eine klare
    Fehlermeldung zurück.
    """

    def __init__(self, gguf_path: str):
        try:
            from maestro_unified_client import MaestroUnifiedClient  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "MaestroBackend benötigt maestro_unified_client.py im PYTHONPATH"
            ) from exc

        self._cli = MaestroUnifiedClient()
        if not self._cli.ping():
            raise RuntimeError(
                "Maestro Daemon nicht erreichbar. "
                "Starte zuerst START_MAESTRO_DAEMON.bat."
            )
        self._session_id = self._cli.gpu_open_session(gguf_path)

    def generate(self, prompt: str, n_tokens: int = 256) -> str:
        result = self._cli.gpu_generate(self._session_id, prompt, n_tokens=n_tokens)
        # gpu_generate gibt ein dict zurück; das Textfeld kann je nach
        # Worker-Version variieren. Wir akzeptieren mehrere übliche Namen.
        for key in ("text", "output", "completion", "response"):
            if key in result:
                return str(result[key])
        return str(result)

    def close(self) -> None:
        try:
            self._cli.gpu_close_session(self._session_id)
        except Exception:
            pass


# ---------------------------------------------------------------------------
# System-Prompt + Lens-Komposition
# ---------------------------------------------------------------------------

DEFAULT_SYSTEM_PROMPT = (
    "Du bist ein hilfsbereiter, präziser Assistent. Antworte sachlich, "
    "ehrlich und auf den Punkt. Wenn du etwas nicht sicher weißt, sage es."
)


def build_prompt(lens_header: str, system_prompt: str,
                 history: list, user_msg: str) -> str:
    """Setzt den finalen LLM-Prompt zusammen.

    Reihenfolge: System → Linse → Historie → aktuelle Nachricht.
    Die Linse steht direkt nach dem System-Prompt, damit sie als
    Verhaltens-Vorgabe wirkt, nicht als Inhalt der Konversation.
    """
    parts = [system_prompt.strip(), "", lens_header.strip(), ""]
    for role, content in history[-6:]:  # letzte 6 Turns als Kontext
        parts.append(f"{role}: {content}")
    parts.append(f"User: {user_msg}")
    parts.append("Assistant:")
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Chat-Schleife
# ---------------------------------------------------------------------------

def chat_loop(lens: LensCapsule, backend: ChatBackend,
              mode: str, n_tokens: int) -> None:
    print(f"\n>>> Personal Lens aktiv für {lens.data.get('user', '?')} "
          f"(Modus: {mode}). Tippe '/inspect' für Profilanzeige, "
          f"'/quit' zum Beenden.\n")

    history: list = []

    while True:
        try:
            user_msg = input("Du: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not user_msg:
            continue

        if user_msg in {"/quit", "/exit"}:
            break
        if user_msg == "/inspect":
            print("\n" + lens.inspect())
            continue
        if user_msg == "/reset":
            lens.reset(keep_rules=True)
            print(">>> Profil zurückgesetzt (Regeln beibehalten).")
            continue

        lens_header = lens.inject(mode=mode)
        prompt = build_prompt(lens_header, DEFAULT_SYSTEM_PROMPT, history, user_msg)

        try:
            answer = backend.generate(prompt, n_tokens=n_tokens)
        except Exception as exc:
            print(f"[Backend-Fehler] {exc}")
            continue

        print(f"\nAssistant: {answer}\n")

        # WICHTIG: Nur die User-Nachricht fließt ins Profil.
        report = lens.extract(user_msg)
        if report.get("outlier"):
            print(f"[Linse] Hinweis: dieser Text wich vom Profil ab "
                  f"(beta={report['beta']}). Schwach eingemischt.")

        history.append(("User", user_msg))
        history.append(("Assistant", answer))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="Personal Lens – Chat-App")
    ap.add_argument("--user", default="Jakob",
                    help="Anzeigename und Dateibasis (default: Jakob)")
    ap.add_argument("--lens-dir", default=".",
                    help="Ordner, in dem die .lens-Datei liegt (default: .)")
    ap.add_argument("--mode", default="normal",
                    choices=["compact", "normal", "strict"],
                    help="Injektionsmodus (default: normal)")
    ap.add_argument("--backend", default="auto",
                    choices=["auto", "maestro", "echo"],
                    help="LLM-Backend (auto = Maestro wenn verfügbar, sonst Echo)")
    ap.add_argument("--gguf", default=os.environ.get("MAESTRO_GGUF", ""),
                    help="Pfad zum GGUF-Modell (für Maestro-Backend)")
    ap.add_argument("--n-tokens", type=int, default=256,
                    help="Maximaler Tokens pro Antwort (default: 256)")
    args = ap.parse_args()

    lens_path = os.path.join(args.lens_dir, f"{args.user}.lens")
    lens = LensCapsule(lens_path, user_name=args.user)

    backend: Optional[ChatBackend] = None
    if args.backend in ("auto", "maestro"):
        if args.gguf:
            try:
                backend = MaestroBackend(args.gguf)
                print(f"[Backend] Maestro aktiv, Modell: {args.gguf}")
            except Exception as exc:
                if args.backend == "maestro":
                    print(f"[Backend] Maestro fehlgeschlagen: {exc}")
                    sys.exit(1)
                print(f"[Backend] Maestro nicht verfügbar ({exc}). "
                      f"Falle auf Echo zurück.")
                backend = EchoBackend()
        else:
            if args.backend == "maestro":
                print("[Backend] --gguf fehlt für Maestro-Modus.")
                sys.exit(1)
            print("[Backend] Kein --gguf angegeben – verwende Echo-Backend.")
            backend = EchoBackend()
    else:
        backend = EchoBackend()

    try:
        chat_loop(lens, backend, args.mode, args.n_tokens)
    finally:
        backend.close()

    print(">>> Linse gespeichert nach", lens_path)


if __name__ == "__main__":
    main()
