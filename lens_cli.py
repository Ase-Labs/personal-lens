"""
lens_cli.py
===========

Kommandozeilen-Werkzeug für Personal Lens.

Befehle
-------
    python lens_cli.py create   <pfad.lens> [--user NAME]
    python lens_cli.py inspect  <pfad.lens>
    python lens_cli.py reset    <pfad.lens> [--also-rules]
    python lens_cli.py rules    <pfad.lens>
    python lens_cli.py set-rule <pfad.lens> <regel> <on|off>
    python lens_cli.py migrate  <pfad.lens>
    python lens_cli.py extract  <pfad.lens> "<text>"
    python lens_cli.py inject   <pfad.lens> [--mode compact|normal|strict]

Copyright © 2026 AHMET Ase. Kommerzielle Nutzung nicht erlaubt.
"""

from __future__ import annotations

import argparse
import os
import sys

from lens_capsule import LensCapsule, DEFAULT_INTERACTION_RULES, RULE_TEXT


def cmd_create(args):
    if os.path.exists(args.path):
        print(f"Datei existiert bereits: {args.path}")
        sys.exit(1)
    user = args.user or os.path.splitext(os.path.basename(args.path))[0]
    lens = LensCapsule(args.path, user_name=user)
    print(f"Linse angelegt: {args.path}")
    print(lens.inspect())


def cmd_inspect(args):
    if not os.path.exists(args.path):
        print(f"Datei nicht gefunden: {args.path}")
        sys.exit(1)
    lens = LensCapsule(args.path)
    print(lens.inspect())


def cmd_reset(args):
    if not os.path.exists(args.path):
        print(f"Datei nicht gefunden: {args.path}")
        sys.exit(1)
    lens = LensCapsule(args.path)
    lens.reset(keep_rules=not args.also_rules)
    print(f"Profil zurückgesetzt"
          + (" (inkl. Regeln)" if args.also_rules else " (Regeln behalten)"))
    print(lens.inspect())


def cmd_rules(args):
    if not os.path.exists(args.path):
        print(f"Datei nicht gefunden: {args.path}")
        sys.exit(1)
    lens = LensCapsule(args.path)
    rules = lens.data.get("interaction_rules", {})
    print(f"Interaktionsregeln für {lens.data.get('user', '?')}:\n")
    all_keys = set(rules.keys()) | set(DEFAULT_INTERACTION_RULES.keys()) | set(RULE_TEXT.keys())
    for k in sorted(all_keys):
        state = rules.get(k, False)
        sym = "✅" if state else "⬜"
        desc = RULE_TEXT.get(k, "")
        print(f"  {sym} {k}")
        if desc:
            print(f"      {desc}")


def cmd_set_rule(args):
    if not os.path.exists(args.path):
        print(f"Datei nicht gefunden: {args.path}")
        sys.exit(1)
    lens = LensCapsule(args.path)
    value = args.value.lower() in ("on", "true", "1", "yes")
    try:
        lens.set_rule(args.rule, value)
    except KeyError as exc:
        print(f"Unbekannte Regel: {args.rule}")
        print("Bekannte Regeln:")
        for k in RULE_TEXT:
            print("  -", k)
        sys.exit(1)
    print(f"{args.rule} = {'ON' if value else 'OFF'}")


def cmd_migrate(args):
    if not os.path.exists(args.path):
        print(f"Datei nicht gefunden: {args.path}")
        sys.exit(1)
    # Der Konstruktor migriert automatisch
    lens = LensCapsule(args.path)
    print(f"Migration auf Schema {lens.data.get('schema_version')} abgeschlossen.")
    print(lens.inspect())


def cmd_extract(args):
    if not os.path.exists(args.path):
        print(f"Datei nicht gefunden: {args.path}")
        sys.exit(1)
    lens = LensCapsule(args.path)
    report = lens.extract(args.text)
    print("Update-Report:", report)
    print()
    print(lens.inspect())


def cmd_inject(args):
    if not os.path.exists(args.path):
        print(f"Datei nicht gefunden: {args.path}")
        sys.exit(1)
    lens = LensCapsule(args.path)
    print(lens.inject(mode=args.mode))


def main():
    ap = argparse.ArgumentParser(prog="lens_cli")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("create"); p.add_argument("path"); p.add_argument("--user", default=None); p.set_defaults(func=cmd_create)
    p = sub.add_parser("inspect"); p.add_argument("path"); p.set_defaults(func=cmd_inspect)
    p = sub.add_parser("reset"); p.add_argument("path"); p.add_argument("--also-rules", action="store_true"); p.set_defaults(func=cmd_reset)
    p = sub.add_parser("rules"); p.add_argument("path"); p.set_defaults(func=cmd_rules)
    p = sub.add_parser("set-rule"); p.add_argument("path"); p.add_argument("rule"); p.add_argument("value"); p.set_defaults(func=cmd_set_rule)
    p = sub.add_parser("migrate"); p.add_argument("path"); p.set_defaults(func=cmd_migrate)
    p = sub.add_parser("extract"); p.add_argument("path"); p.add_argument("text"); p.set_defaults(func=cmd_extract)
    p = sub.add_parser("inject"); p.add_argument("path"); p.add_argument("--mode", default="normal", choices=["compact","normal","strict"]); p.set_defaults(func=cmd_inject)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
