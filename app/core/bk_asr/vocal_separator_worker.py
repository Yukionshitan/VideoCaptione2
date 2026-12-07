"""Offline BS-RoFormer entry point executed by the independent GPU Python."""

import ctypes
import json
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

MODEL_FILENAME = "model_bs_roformer_ep_368_sdr_12.9628.ckpt"
MODEL_CONFIG = "model_bs_roformer_ep_368_sdr_12.9628.yaml"
MDXC_OVERLAP = 2
CHUNK_DURATION_SECONDS = 600
_CUDA_DEVICE_SCHEDULE_BLOCKING_SYNC = 0x04


def enable_cuda_blocking_sync() -> int | None:
    """Use blocking CUDA host sync before context init to avoid single-core spin-wait."""
    torch_lib = Path(sys.executable).resolve().parent / "Lib" / "site-packages" / "torch" / "lib"
    if not torch_lib.is_dir():
        return None
    for dll in sorted(torch_lib.glob("cudart64_*.dll")):
        try:
            cudart = ctypes.CDLL(str(dll))
            return int(cudart.cudaSetDeviceFlags(_CUDA_DEVICE_SCHEDULE_BLOCKING_SYNC))
        except (OSError, AttributeError):
            continue
    return None


def configure_worker_torch_threads(torch_module, *, default_threads: int = 2) -> None:
    """Limit PyTorch CPU pools in GPU workers to prevent OpenMP multi-core spin-wait."""
    raw = os.environ.get("OMP_NUM_THREADS")
    try:
        threads = max(1, int(raw)) if raw else default_threads
    except ValueError:
        threads = default_threads
    torch_module.set_num_threads(threads)
    try:
        torch_module.set_num_interop_threads(1)
    except RuntimeError:
        pass


def ensure_offline_index(model_dir: Path) -> None:
    index = model_dir / "download_checks.json"
    if index.is_file():
        return
    catalog = dict.fromkeys((
        "vr_download_list", "mdx_download_list", "mdx_download_vip_list",
        "demucs_download_list", "mdx23c_download_list", "mdx23c_download_vip_list",
    ), {})
    catalog["roformer_download_list"] = {"VideoCaptioner BS-RoFormer": {MODEL_FILENAME: MODEL_CONFIG}}
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=model_dir, delete=False) as staged:
        temp_path = Path(staged.name)
        try:
            json.dump(catalog, staged)
        except BaseException:
            staged.close()
            temp_path.unlink(missing_ok=True)
            raise
    try:
        temp_path.replace(index)
    finally:
        temp_path.unlink(missing_ok=True)


def separate(model_dir: Path, original: Path, destination: Path) -> None:
    enable_cuda_blocking_sync()
    import torch
    configure_worker_torch_threads(torch)
    from audio_separator.separator import Separator

    class OfflineSeparator(Separator):
        def download_file_if_not_exists(self, url, output_path, verify_checksum=False):
            if not Path(output_path).is_file():
                raise FileNotFoundError(output_path)

        def download_file_from_first_available(self, urls, output_path):
            self.download_file_if_not_exists(None, output_path)

    if not torch.cuda.is_available():
        raise RuntimeError("BS-RoFormer requires CUDA")
    for name in (MODEL_FILENAME, MODEL_CONFIG):
        if not (model_dir / name).is_file():
            raise FileNotFoundError(model_dir / name)
    ensure_offline_index(model_dir)
    separator = OfflineSeparator(
        model_file_dir=str(model_dir), output_dir=str(destination.parent),
        output_format="WAV", output_single_stem="Vocals", use_autocast=True,
        use_soundfile=True,
        chunk_duration=CHUNK_DURATION_SECONDS,
        mdxc_params={
            "segment_size": 256,
            "override_model_segment_size": False,
            "batch_size": None,
            "overlap": MDXC_OVERLAP,
            "pitch_shift": 0,
        },
    )
    separator.load_model(model_filename=MODEL_FILENAME)
    separator.separate(str(original), custom_output_names={"Vocals": destination.stem})
    if not destination.is_file():
        raise RuntimeError(f"BS-RoFormer produced no vocal track: {destination.name}")


if __name__ == "__main__":
    separate(*(Path(arg) for arg in sys.argv[1:]))
