"""Select a disposable portable profile before importing application modules."""
import atexit
import logging
import os
from pathlib import Path
import sys
import tempfile

_profile = tempfile.TemporaryDirectory(prefix="videocaptioner-tests-", ignore_cleanup_errors=True)
os.environ["VIDEOCAPTIONER_DATA_ROOT"] = _profile.name
_local_appdata = Path(_profile.name) / "localappdata"
_roaming_appdata = Path(_profile.name) / "appdata"
_local_appdata.mkdir(parents=True, exist_ok=True)
_roaming_appdata.mkdir(parents=True, exist_ok=True)
os.environ["LOCALAPPDATA"] = str(_local_appdata)
os.environ["APPDATA"] = str(_roaming_appdata)
# Release the log file before TemporaryDirectory's Windows cleanup.
atexit.register(logging.shutdown)

_repo = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_repo))
# Optional installed phonetic libraries are read-only dependencies.
_phonetic_libs = _repo / "AppData" / "gap-review-runtime"
if _phonetic_libs.is_dir():
    sys.path.append(str(_phonetic_libs))
