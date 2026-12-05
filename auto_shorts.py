"""Root CLI shim; reads auto_shorts settings from config.yaml."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent / "src"))

from yt_trends.auto_shorts import main


if __name__ == "__main__":
    raise SystemExit(main())
