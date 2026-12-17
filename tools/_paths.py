"""Import this first in every tool: it lets the tools import main.py and detector.py from src/."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent      # project folder (clips/, results/, models)
sys.path.insert(0, str(ROOT / "src"))
