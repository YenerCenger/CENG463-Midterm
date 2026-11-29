"""Project-wide constants: one seed and one set of paths for every question."""

from pathlib import Path

SEED = 463

ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / "data" / "raw"
SPLITS = ROOT / "splits"
TABLES = ROOT / "tables"
FIGURES = ROOT / "figures"

BANK_CSV = DATA_RAW / "bank-additional-full.csv"
AMES_TXT = DATA_RAW / "AmesHousing.txt"
