"""Download both datasets from their original publishers and verify them by SHA-256.

Usage: uv run python scripts/download_data.py
"""

import hashlib
import io
import sys
import urllib.request
import zipfile

from takehome.config import AMES_TXT, BANK_CSV, DATA_RAW

BANK_URL = "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip"
BANK_SHA256 = "e0bf5f5de5b846e2f18e9d90606637267d46dfa260e0f17bb12e605db5efbeb4"
BANK_MEMBER = "bank-additional/bank-additional-full.csv"  # inside the nested bank-additional.zip

AMES_URL = "https://jse.amstat.org/v19n3/decock/AmesHousing.txt"
AMES_SHA256 = "6cfe6cb525ba437de428653a1040e2aed7d696640bf75203786a6d7a0e67cfcc"


def fetch(url: str, expected_sha256: str) -> bytes:
    with urllib.request.urlopen(url, timeout=120) as response:
        payload = response.read()
    digest = hashlib.sha256(payload).hexdigest()
    if digest != expected_sha256:
        sys.exit(f"Checksum mismatch for {url}\n  expected {expected_sha256}\n  got      {digest}")
    return payload


def main() -> None:
    DATA_RAW.mkdir(parents=True, exist_ok=True)

    if not BANK_CSV.exists():
        outer = zipfile.ZipFile(io.BytesIO(fetch(BANK_URL, BANK_SHA256)))
        inner = zipfile.ZipFile(io.BytesIO(outer.read("bank-additional.zip")))
        BANK_CSV.write_bytes(inner.read(BANK_MEMBER))
    print(f"ok  {BANK_CSV.relative_to(DATA_RAW.parents[1])}")

    if not AMES_TXT.exists():
        AMES_TXT.write_bytes(fetch(AMES_URL, AMES_SHA256))
    print(f"ok  {AMES_TXT.relative_to(DATA_RAW.parents[1])}")


if __name__ == "__main__":
    main()
