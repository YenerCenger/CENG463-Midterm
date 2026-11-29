"""Replace machine-specific absolute paths in executed notebook outputs (e.g. in library warnings).

Usage: uv run python scripts/clean_notebook_paths.py notebooks/*.ipynb
"""

import re
import sys
from pathlib import Path

from takehome.config import ROOT

for name in sys.argv[1:]:
    path = Path(name)
    text = path.read_text()
    cleaned = text.replace(str(ROOT), "<project>").replace(str(Path.home()), "~")
    cleaned = re.sub(r"/var/folders/[^\s\"]*?/ipykernel_\d+/", "<tmp>/", cleaned)
    if cleaned != text:
        path.write_text(cleaned)
        print("cleaned", path)
