#!/usr/bin/env python3
"""Génère un lot P9 déterministe et idempotent sur les 14 derniers jours."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from p9_analytics import database_path, generate_synthetic_events


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ajouter des événements synthétiques P9 sans modifier la collecte réelle."
    )
    parser.add_argument("--days", type=int, default=14, help="Nombre de jours, 1 à 30 (défaut : 14).")
    parser.add_argument("--seed", type=int, default=7, help="Graine déterministe (défaut : 7).")
    parser.add_argument("--batch-id", help="Identifiant stable du lot ; un même lot n'est jamais dupliqué.")
    parser.add_argument("--db", type=Path, help="Base SQLite cible ; défaut : chemin local de l'application.")
    return parser.parse_args()


def main() -> int:
    arguments = parse_args()
    target = arguments.db or database_path()
    batch, inserted, generated = generate_synthetic_events(
        target,
        days=arguments.days,
        seed=arguments.seed,
        batch_id=arguments.batch_id,
    )
    print(f"Base : {target}")
    print(f"Lot : {batch}")
    print(f"Événements générés : {generated}")
    print(f"Événements ajoutés : {inserted}")
    if inserted == 0:
        print("Le lot existait déjà ; aucune duplication n'a été créée.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
