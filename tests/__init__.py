"""Support package-based discovery as well as individual unittest modules."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import isolated_app_data  # noqa: F401
