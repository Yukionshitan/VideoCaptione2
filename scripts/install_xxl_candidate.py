"""Stage the official complete XXL archive without overwriting the active engine."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SOURCE = "https://github.com/Purfview/whisper-standalone-win/releases/download/Faster-Whisper-XXL/Faster-Whisper-XXL_r245.4_windows.7z"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, default=ROOT / "_staging/downloads/Faster-Whisper-XXL_r245.4_windows.7z")
    args = parser.parse_args()
    archive = args.archive.resolve()
    staging = (ROOT / "_staging/xxl-r245.4").resolve()
    unpacked = staging / "Faster-Whisper-XXL"
    destination = (ROOT / "resource/bin/Faster-Whisper-XXL-r245.4").resolve()
    for path in (staging, unpacked, destination):
        if not path.is_relative_to(ROOT):
            raise ValueError("Candidate path must remain inside the workspace")
    if destination.exists():
        raise FileExistsError(f"Candidate already exists: {destination}")
    if archive.stat().st_size != 1424256246:
        raise RuntimeError("Archive length does not match the official release asset")
    tool = str(ROOT / "resource/bin/7z.exe")
    subprocess.run([tool, "t", str(archive), "-bsp0"], check=True)
    subprocess.run([tool, "x", str(archive), f"-o{staging}", "-aos", "-bsp0", "-bso0"], check=True)
    executable = unpacked / "faster-whisper-xxl.exe"
    if not executable.is_file() or not (unpacked / "_xxl_data/ctranslate2/ctranslate2.dll").is_file():
        raise RuntimeError("Archive does not contain the expected complete engine")
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    help_result = subprocess.run([str(executable), "--help"], capture_output=True,
                                 encoding="utf-8", errors="replace", timeout=60, creationflags=flags)
    help_result.check_returncode()
    for option in ("--batched", "--batch_size", "--ff_vocal_extract", "--vad_threshold"):
        if option not in help_result.stdout:
            raise RuntimeError(f"Missing required engine option: {option}")
    version = subprocess.run([str(executable), "--version"], capture_output=True,
                             encoding="utf-8", errors="replace", timeout=60, creationflags=flags)
    version.check_returncode()
    with archive.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    (unpacked / "engine.json").write_text(json.dumps({
        "release": "r245.4", "source": SOURCE, "archive_bytes": archive.stat().st_size,
        "archive_sha256": digest, "faster_whisper_version_output": version.stdout.strip(),
        "validation": "archive_crc_and_cli_passed; GPU validation is in benchmarks",
    }, indent=2), encoding="utf-8")
    # Only this isolated, resolved directory is moved; the active engine is untouched.
    unpacked.rename(destination)
    print(json.dumps({"candidate": str(destination), "version": version.stdout.strip()}), flush=True)


if __name__ == "__main__":
    main()
