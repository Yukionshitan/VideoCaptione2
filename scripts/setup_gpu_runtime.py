"""Bootstrap a portable, relocatable GPU worker Python runtime inside the app folder.

Everything (standalone Python, PyTorch cu128, Qwen3-ASR, audio-separator, caches,
and temp build files) stays inside the VideoCaptioner directory with zero writes
to C:\\Users\\... or system site-packages.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import urllib.request


ROOT = Path(__file__).resolve().parents[1]
RUNTIME_GPU_DIR = ROOT / "runtime-gpu"
APPDATA_DIR = ROOT / "AppData"
CACHE_ROOT = APPDATA_DIR / "cache" / "gpu-runtime-setup"
DOWNLOAD_DIR = CACHE_ROOT / "downloads"
PIP_CACHE_DIR = CACHE_ROOT / "pip-cache"
TMP_DIR = CACHE_ROOT / "tmp"
MODELS_DIR = APPDATA_DIR / "models"
STAGING_MODELS_DIR = ROOT / "_staging" / "models"

TORCH_INDEX_URL = "https://download.pytorch.org/whl/cu128"
TORCH_PACKAGES = [
    "torch==2.9.1",
    "torchvision==0.24.1",
]
WORKER_PACKAGES = [
    "qwen-asr==0.0.6",
    "audio-separator==0.49.1",
    "onnxruntime==1.23.2",
    "pykakasi==2.3.0",
    "ctranslate2==4.9.1",
    "faster-whisper==1.2.1",
]
NATIVE_CHECK_PACKAGES = [
    ("nagisa", "0.2.11"),
    ("dyNET38", "2.2"),
    ("diffq-fixed", "0.2.4"),
    ("samplerate", "0.1.0"),
    ("onnxruntime", "1.23.2"),
    ("ctranslate2", "4.9.1"),
]

USER_AGENT = "VideoCaptioner-GPU-Setup/1.0"


def _http_json(url: str, timeout: int = 30) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _portable_env() -> dict[str, str]:
    for d in (CACHE_ROOT, DOWNLOAD_DIR, PIP_CACHE_DIR, TMP_DIR):
        d.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PYTHONNOUSERSITE"] = "1"
    env["PYTHONUTF8"] = "1"
    env["PIP_CACHE_DIR"] = str(PIP_CACHE_DIR)
    env["PIP_DISABLE_PIP_VERSION_CHECK"] = "1"
    env["TMP"] = str(TMP_DIR)
    env["TEMP"] = str(TMP_DIR)
    env["HF_HOME"] = str(APPDATA_DIR / "cache" / "huggingface")
    env["HUGGINGFACE_HUB_CACHE"] = str(APPDATA_DIR / "cache" / "huggingface" / "hub")
    env["TORCH_HOME"] = str(APPDATA_DIR / "cache" / "torch")
    env["XDG_CACHE_HOME"] = str(APPDATA_DIR / "cache")
    # Prevent pip from inheriting system/user config files on C:
    env["PIP_CONFIG_FILE"] = os.devnull
    return env


def cmd_check(_args: argparse.Namespace) -> int:
    DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)
    wheel_report: dict[str, dict[str, list[str]]] = {}
    for pkg, ver in NATIVE_CHECK_PACKAGES:
        data = _http_json(f"https://pypi.org/pypi/{pkg}/{ver}/json")
        urls = data.get("urls", [])
        py310 = [u["filename"] for u in urls if "win_amd64" in u["filename"] and "cp310" in u["filename"]]
        py311 = [u["filename"] for u in urls if "win_amd64" in u["filename"] and "cp311" in u["filename"]]
        any_whl = [
            u["filename"]
            for u in urls
            if u["filename"].endswith(".whl") and ("none-any" in u["filename"] or "abi3" in u["filename"])
        ]
        sdist = [u["filename"] for u in urls if u.get("packagetype") == "sdist"]
        wheel_report[f"{pkg}=={ver}"] = {
            "cp311_win64": py311,
            "cp310_win64": py310,
            "pure_or_abi3": any_whl,
            "sdist": sdist,
        }

    release = _http_json(
        "https://api.github.com/repos/astral-sh/python-build-standalone/releases/latest"
    )
    tag = release.get("tag_name", "")
    assets: dict[str, dict[str, object]] = {}
    for asset in release.get("assets", []):
        name = asset.get("name", "")
        if "x86_64-pc-windows-msvc-install_only_stripped.tar.gz" not in name:
            continue
        if name.endswith(".sha256"):
            continue
        for minor in ("3.11", "3.10"):
            if name.startswith(f"cpython-{minor}."):
                assets[minor] = {
                    "name": name,
                    "url": asset["browser_download_url"],
                    "size": asset.get("size", 0),
                }

    # Pick 3.11 if all native packages have cp311 wheels (or pure/abi3), else 3.10 if all have cp310.
    def _all_wheels(tag_key: str) -> bool:
        for info in wheel_report.values():
            if not (info[tag_key] or info["pure_or_abi3"]):
                return False
        return True

    cp311_ok = _all_wheels("cp311_win64")
    cp310_ok = _all_wheels("cp310_win64")
    recommended = "3.11" if (cp311_ok and "3.11" in assets) else ("3.10" if (cp310_ok and "3.10" in assets) else "3.11")

    plan = {
        "release_tag": tag,
        "recommended_minor": recommended,
        "cp311_all_wheels": cp311_ok,
        "cp310_all_wheels": cp310_ok,
        "python_assets": assets,
        "wheels": wheel_report,
    }
    plan_path = DOWNLOAD_DIR / "plan.json"
    plan_path.write_text(json.dumps(plan, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(plan, indent=2, ensure_ascii=False))
    return 0


def cmd_download_python(args: argparse.Namespace) -> int:
    plan_path = DOWNLOAD_DIR / "plan.json"
    if not plan_path.is_file():
        raise FileNotFoundError(f"Run 'check' first; missing {plan_path}")
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    minor = args.py_minor or plan["recommended_minor"]
    asset = plan["python_assets"].get(minor)
    if not asset:
        raise RuntimeError(f"No python-build-standalone asset found for {minor}")

    target = DOWNLOAD_DIR / asset["name"]
    expected_size = int(asset.get("size") or 0)
    if target.is_file() and expected_size and target.stat().st_size == expected_size:
        print(f"Already downloaded: {target} ({expected_size} bytes)")
        return 0

    tmp_target = target.with_suffix(target.suffix + ".part")
    req = urllib.request.Request(asset["url"], headers={"User-Agent": USER_AGENT})
    print(f"Downloading {asset['url']} -> {target} ...", flush=True)
    with urllib.request.urlopen(req, timeout=120) as resp, tmp_target.open("wb") as out:
        downloaded = 0
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
            downloaded += len(chunk)
    if expected_size and downloaded != expected_size:
        raise RuntimeError(f"Size mismatch: expected {expected_size}, got {downloaded}")
    tmp_target.replace(target)
    print(f"Downloaded {target} ({downloaded} bytes)", flush=True)
    return 0


def cmd_extract_python(args: argparse.Namespace) -> int:
    plan_path = DOWNLOAD_DIR / "plan.json"
    if not plan_path.is_file():
        raise FileNotFoundError(f"Missing {plan_path}")
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    minor = args.py_minor or plan["recommended_minor"]
    asset = plan["python_assets"][minor]
    archive = DOWNLOAD_DIR / asset["name"]
    if not archive.is_file():
        raise FileNotFoundError(f"Missing archive {archive}; run 'download-python' first")

    if RUNTIME_GPU_DIR.exists():
        if not args.force:
            raise FileExistsError(
                f"{RUNTIME_GPU_DIR} already exists (pass --force to recreate)"
            )
        shutil.rmtree(RUNTIME_GPU_DIR)

    extract_tmp = CACHE_ROOT / "extract-tmp"
    if extract_tmp.exists():
        shutil.rmtree(extract_tmp)
    extract_tmp.mkdir(parents=True, exist_ok=True)

    print(f"Extracting {archive.name} ...", flush=True)
    with tarfile.open(archive, "r:gz") as tf:
        tf.extractall(extract_tmp)

    inner = extract_tmp / "python"
    if not (inner / "python.exe").is_file():
        raise RuntimeError(f"Unexpected archive layout in {extract_tmp}")

    shutil.move(str(inner), str(RUNTIME_GPU_DIR))
    shutil.rmtree(extract_tmp, ignore_errors=True)

    py_exe = RUNTIME_GPU_DIR / "python.exe"
    env = _portable_env()
    out = subprocess.check_output(
        [str(py_exe), "-c", "import sys; print(sys.version); print(sys.executable); print(sys.path)"],
        env=env,
        text=True,
    )
    print(out)
    return 0


def cmd_install_deps(args: argparse.Namespace) -> int:
    py_exe = RUNTIME_GPU_DIR / "python.exe"
    if not py_exe.is_file():
        raise FileNotFoundError(f"Missing {py_exe}; run 'extract-python' first")

    env = _portable_env()
    print(f"Using PIP_CACHE_DIR={env['PIP_CACHE_DIR']}", flush=True)
    print(f"Using TMP={env['TMP']}", flush=True)

    if not args.skip_torch:
        cmd_torch = [
            str(py_exe),
            "-m",
            "pip",
            "install",
            "--no-user",
            *TORCH_PACKAGES,
            "--index-url",
            TORCH_INDEX_URL,
        ]
        print("Running:", " ".join(cmd_torch), flush=True)
        subprocess.run(cmd_torch, env=env, check=True)

    if not args.skip_worker_pkgs:
        cmd_worker = [
            str(py_exe),
            "-m",
            "pip",
            "install",
            "--no-user",
            *WORKER_PACKAGES,
        ]
        print("Running:", " ".join(cmd_worker), flush=True)
        subprocess.run(cmd_worker, env=env, check=True)

    return 0


def cmd_write_manifest(_args: argparse.Namespace) -> int:
    py_exe = RUNTIME_GPU_DIR / "python.exe"
    if not py_exe.is_file():
        raise FileNotFoundError(f"Missing {py_exe}")
    env = _portable_env()
    probe = (
        "import json, sys, importlib.metadata as md, torch; "
        "pkgs = ['torch','torchvision','qwen-asr','transformers','accelerate',"
        "'audio-separator','onnxruntime','pykakasi','numpy','librosa','soundfile']; "
        "vers = {p: md.version(p) for p in pkgs}; "
        "info = {'python': sys.version.split()[0], 'relocatable': True, "
        "'cuda_available': bool(torch.cuda.is_available()), "
        "'torch_cuda': torch.version.cuda, "
        "'device_name': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, "
        "'packages': vers}; "
        "print(json.dumps(info, indent=2, ensure_ascii=False))"
    )
    out = subprocess.check_output([str(py_exe), "-s", "-c", probe], env=env, text=True)
    manifest_path = RUNTIME_GPU_DIR / "runtime_manifest.json"
    manifest_path.write_text(out, encoding="utf-8")
    print(f"Wrote {manifest_path}:")
    print(out)
    return 0


def _dir_size_mb(path: Path) -> float:
    total = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    return round(total / (1024 * 1024), 1)


def cmd_migrate_models(args: argparse.Namespace) -> int:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    report: dict[str, object] = {}

    # 1. Qwen3-ASR-1.7B
    qwen_src = STAGING_MODELS_DIR / "Qwen3-ASR-1.7B"
    qwen_dst = MODELS_DIR / "Qwen3-ASR-1.7B"
    if qwen_dst.is_dir() and (qwen_dst / "model.safetensors.index.json").is_file():
        report["qwen3_asr_1_7b"] = {"status": "already_present", "path": str(qwen_dst), "size_mb": _dir_size_mb(qwen_dst)}
    elif qwen_src.is_dir():
        if args.copy:
            shutil.copytree(qwen_src, qwen_dst, ignore=shutil.ignore_patterns(".cache"))
        else:
            cache_junk = qwen_src / ".cache"
            if cache_junk.is_dir():
                shutil.rmtree(cache_junk, ignore_errors=True)
            shutil.move(str(qwen_src), str(qwen_dst))
        report["qwen3_asr_1_7b"] = {"status": "migrated", "path": str(qwen_dst), "size_mb": _dir_size_mb(qwen_dst)}
    else:
        report["qwen3_asr_1_7b"] = {"status": "missing_source", "expected_src": str(qwen_src)}

    # 2. BS-RoFormer ep_368
    sep_src_dir = STAGING_MODELS_DIR / "sep" / "audio_sep"
    sep_dst_dir = MODELS_DIR / "vocal-separator"
    sep_dst_dir.mkdir(parents=True, exist_ok=True)
    sep_files = [
        "model_bs_roformer_ep_368_sdr_12.9628.ckpt",
        "model_bs_roformer_ep_368_sdr_12.9628.yaml",
        "download_checks.json",
    ]
    sep_status = {}
    for fname in sep_files:
        src = sep_src_dir / fname
        dst = sep_dst_dir / fname
        if dst.is_file() and dst.stat().st_size > 0:
            sep_status[fname] = {"status": "already_present", "bytes": dst.stat().st_size}
        elif src.is_file():
            if args.copy:
                shutil.copy2(src, dst)
            else:
                shutil.move(str(src), str(dst))
            sep_status[fname] = {"status": "migrated", "bytes": dst.stat().st_size}
        else:
            sep_status[fname] = {"status": "missing_source", "expected_src": str(src)}
    report["bs_roformer_ep_368"] = {"dir": str(sep_dst_dir), "files": sep_status}

    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


def cmd_smoke_test(args: argparse.Namespace) -> int:
    py_exe = RUNTIME_GPU_DIR / "python.exe"
    if not py_exe.is_file():
        raise FileNotFoundError(f"Missing {py_exe}")

    sample_wav = Path(args.wav) if args.wav else (
        ROOT / "benchmarks" / "eval-phase-a" / "audition" / "106m_0m42-1m05_raw.wav"
    )
    if not sample_wav.is_file():
        raise FileNotFoundError(f"Sample WAV not found: {sample_wav}")

    sep_model_dir = MODELS_DIR / "vocal-separator"
    qwen_model_dir = MODELS_DIR / "Qwen3-ASR-1.7B"
    out_dir = CACHE_ROOT / "smoke-test-out"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    env = _portable_env()
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    env["PATH"] = str(ROOT / "resource" / "bin") + os.pathsep + env.get("PATH", "")

    smoke_code = r'''
import gc, json, os, sys, time
from pathlib import Path
import torch
from audio_separator.separator import Separator
from qwen_asr import Qwen3ASRModel
from pykakasi import kakasi

sample_wav = Path(sys.argv[1])
sep_model_dir = Path(sys.argv[2])
qwen_model_dir = Path(sys.argv[3])
out_dir = Path(sys.argv[4])

t0 = time.perf_counter()
sep = Separator(
    model_file_dir=str(sep_model_dir),
    output_dir=str(out_dir),
    output_format="WAV",
    output_single_stem="Vocals",
    use_autocast=True,
)
sep.load_model(model_filename="model_bs_roformer_ep_368_sdr_12.9628.ckpt")
outputs = sep.separate(str(sample_wav))
t_sep = time.perf_counter() - t0
vocal_path = Path(outputs[0])
if not vocal_path.is_absolute():
    vocal_path = out_dir / vocal_path
del sep
gc.collect()
torch.cuda.empty_cache()

t1 = time.perf_counter()
model = Qwen3ASRModel.from_pretrained(
    str(qwen_model_dir),
    dtype=torch.bfloat16,
    device_map="cuda:0",
    max_inference_batch_size=4,
    max_new_tokens=256,
)
res = model.transcribe(audio=str(vocal_path), language="Japanese")
t_asr = time.perf_counter() - t1
text = (res[0].text or "").strip() if res else ""
lang = (res[0].language or "").strip() if res else ""
kana = "".join(p["hira"] for p in kakasi().convert(text))
vram_peak_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
del model
gc.collect()
torch.cuda.empty_cache()

print(json.dumps({
    "ok": True,
    "python": sys.executable,
    "cuda_device": torch.cuda.get_device_name(0),
    "sep_seconds": round(t_sep, 2),
    "vocal_wav": str(vocal_path),
    "vocal_bytes": vocal_path.stat().st_size,
    "asr_seconds": round(t_asr, 2),
    "language": lang,
    "text": text,
    "kana": kana,
    "vram_peak_mb": vram_peak_mb,
}, ensure_ascii=False, indent=2))
'''
    proc = subprocess.run(
        [
            str(py_exe),
            "-s",
            "-X",
            "utf8",
            "-c",
            smoke_code,
            str(sample_wav),
            str(sep_model_dir),
            str(qwen_model_dir),
            str(out_dir),
        ],
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if proc.returncode != 0:
        print("STDOUT:\n", proc.stdout)
        print("STDERR:\n", proc.stderr, file=sys.stderr)
        return proc.returncode
    print(proc.stdout)
    shutil.rmtree(out_dir, ignore_errors=True)
    return 0


def cmd_clean_cache(_args: argparse.Namespace) -> int:
    if CACHE_ROOT.exists():
        size_mb = _dir_size_mb(CACHE_ROOT)
        shutil.rmtree(CACHE_ROOT, ignore_errors=True)
        print(f"Removed {CACHE_ROOT} ({size_mb} MB)")
    else:
        print(f"Already clean: {CACHE_ROOT}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("check", help="Check PyPI wheels and latest python-build-standalone release")

    p_dl = sub.add_parser("download-python", help="Download standalone Python archive to AppData/cache")
    p_dl.add_argument("--py-minor", default="", help="Override Python minor version (3.11 or 3.10)")

    p_ext = sub.add_parser("extract-python", help="Extract standalone Python into runtime-gpu/")
    p_ext.add_argument("--py-minor", default="", help="Override Python minor version (3.11 or 3.10)")
    p_ext.add_argument("--force", action="store_true", help="Overwrite existing runtime-gpu/")

    p_inst = sub.add_parser("install-deps", help="Install PyTorch cu128 + Qwen-ASR + audio-separator")
    p_inst.add_argument("--skip-torch", action="store_true")
    p_inst.add_argument("--skip-worker-pkgs", action="store_true")

    sub.add_parser("write-manifest", help="Probe runtime-gpu offline and write runtime_manifest.json")

    p_mig = sub.add_parser("migrate-models", help="Move Qwen3-ASR-1.7B and BS-RoFormer ep_368 into AppData/models/")
    p_mig.add_argument("--copy", action="store_true", help="Copy instead of moving from _staging/models/")

    p_smoke = sub.add_parser("smoke-test", help="Run offline GPU BS-RoFormer + Qwen3-ASR-1.7B smoke test")
    p_smoke.add_argument("--wav", default="", help="Optional WAV clip path")

    sub.add_parser("clean-cache", help="Remove temporary pip/download setup cache under AppData/cache")

    args = parser.parse_args()
    handlers = {
        "check": cmd_check,
        "download-python": cmd_download_python,
        "extract-python": cmd_extract_python,
        "install-deps": cmd_install_deps,
        "write-manifest": cmd_write_manifest,
        "migrate-models": cmd_migrate_models,
        "smoke-test": cmd_smoke_test,
        "clean-cache": cmd_clean_cache,
    }
    return handlers[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
