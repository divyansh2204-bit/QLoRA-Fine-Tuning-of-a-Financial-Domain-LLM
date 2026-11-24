"""Make `src/` importable when evaluation scripts run from a checkout or the unzipped Colab bundle."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
