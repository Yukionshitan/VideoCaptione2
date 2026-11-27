"""Download complete CT2 models into staging, then publish them locally."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import requests


ROOT = Path(__file__).resolve().parents[1]
REPOS = {
    "large-v3": "Systran/faster-whisper-large-v3",
    "large-v3-turbo": "mobiuslabsgmbh/faster-whisper-large-v3-turbo",
}


def prepare(name):
    repo = REPOS[name]
    response = requests.get(f"https://huggingface.co/api/models/{repo}?blobs=true", timeout=60)
    response.raise_for_status()
    metadata = response.json()
    revision = metadata["sha"]
    selected = [item for item in metadata["siblings"] if (
        item["rfilename"] in ("config.json", "model.bin", "tokenizer.json", "preprocessor_config.json")
        or item["rfilename"] in ("vocabulary.json", "vocabulary.txt")
    )]
    if not {"model.bin", "config.json", "tokenizer.json"}.issubset({i["rfilename"] for i in selected}):
        raise RuntimeError(f"Incomplete model repository: {repo}")
    staging = ROOT / "_staging" / "models" / f"faster-whisper-{name}"
    destination = ROOT / "AppData" / "models" / staging.name
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite installed model: {destination}")
    staging.mkdir(parents=True, exist_ok=True)
    for item in selected:
        filename = item["rfilename"]
        target = staging / filename
        expected = item.get("size", item.get("lfs", {}).get("size"))
        if not target.exists() or target.stat().st_size != expected:
            print(json.dumps({"model": name, "file": filename, "bytes": expected}), flush=True)
            url = f"https://huggingface.co/{repo}/resolve/{revision}/{filename}"
            for attempt in range(4):
                offset = target.stat().st_size if target.exists() else 0
                try:
                    with requests.get(url, headers={"Range": f"bytes={offset}-"} if offset else {},
                                      stream=True, timeout=(25, 120)) as download:
                        download.raise_for_status()
                        mode = "ab" if offset and download.status_code == 206 else "wb"
                        if mode == "ab" and not download.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
                            raise RuntimeError("Server returned an invalid resume range")
                        with target.open(mode) as stream:
                            progress = offset if mode == "ab" else 0
                            last_notice = progress
                            for chunk in download.iter_content(1024 * 1024):
                                if chunk:
                                    stream.write(chunk)
                                    progress += len(chunk)
                                    if progress - last_notice >= 128 * 1024 * 1024:
                                        print(json.dumps({"model": name, "downloaded_bytes": progress}), flush=True)
                                        last_notice = progress
                    break
                except requests.RequestException:
                    if attempt == 3:
                        raise
                    time.sleep(2)
        if expected is not None and target.stat().st_size != expected:
            raise RuntimeError(f"Incomplete download: {target}")
        checksum = item.get("lfs", {}).get("sha256")
        if checksum:
            with target.open("rb") as stream:
                actual = hashlib.file_digest(stream, "sha256").hexdigest()
            if actual != checksum:
                raise RuntimeError(f"Model checksum mismatch: {target}")
    (staging / "model-source.json").write_text(json.dumps({
        "repository": repo, "revision": revision, "files": selected,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    staging.rename(destination)
    print(json.dumps({"model": name, "status": "installed", "path": str(destination)}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", choices=list(REPOS), default=list(REPOS))
    args = parser.parse_args()
    for model in args.models:
        prepare(model)
