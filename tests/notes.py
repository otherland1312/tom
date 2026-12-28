"""The text of a release, from CHANGELOG.md. Usage: python3 tests/notes.py v2.1.0"""
import re
import sys
from pathlib import Path

tag = sys.argv[1].lstrip("v")
text = (Path(__file__).resolve().parents[1] / "CHANGELOG.md").read_text()
for part in re.split(r"(?m)^## ", text)[1:]:
    head, _, body = part.partition("\n")
    if head.split(",")[0].strip() == tag:
        print(body.strip())
        break
else:
    sys.exit(f"CHANGELOG.md has nothing about {tag}")
