import os
import re
import shutil
import subprocess
import tempfile
from collections import deque
from itertools import count
from pathlib import Path
from typing import Dict, Literal, Optional

from ..entities import SupportedAudioFormats, VIDEO_CODECS
from ..utils.logger import setup_logger
from ..utils.ass_auto_wrap import auto_wrap_ass_file
from .cancellation import check_cancelled, run_process, start_process

logger = setup_logger("video_utils")

AUDIO_ONLY_SUFFIXES = frozenset(f".{fmt.value.lower()}" for fmt in SupportedAudioFormats)
_MEDIA_VIDEO_STREAM_CACHE: Dict[tuple[str, int, int], bool] = {}


def _media_cache_key(file_path: str) -> Optional[tuple[str, int, int]]:
    try:
        p = Path(file_path)
        st = p.stat()
        if not p.is_file():
            return None
        return (os.path.normcase(str(p.resolve())), int(st.st_size), int(st.st_mtime_ns))
    except OSError:
        return None


def register_media_has_video_stream(file_path: Optional[str], has_video: bool) -> None:
    """Cache probed video-stream presence for a media file so audio-only MP4/MKV containers route to SRT."""
    if not file_path:
        return
    key = _media_cache_key(str(file_path))
    if key is not None:
        _MEDIA_VIDEO_STREAM_CACHE[key] = bool(has_video)


def is_audio_only_media(file_path: Optional[str], *, probe: bool = True) -> bool:
    """Return True when the input is an audio-only extension or a container probed to have audio without video."""
    if not file_path:
        return False
    path = Path(str(file_path))
    if path.suffix.lower() in AUDIO_ONLY_SUFFIXES:
        return True
    key = _media_cache_key(str(path))
    if key is None:
        return False
    cached = _MEDIA_VIDEO_STREAM_CACHE.get(key)
    if cached is not None:
        return not cached
    # Real media containers with headers are >= 256 bytes; skip probing tiny placeholder files.
    if probe and key[1] >= 256:
        info = get_video_info(str(path))
        if info is not None:
            cached = _MEDIA_VIDEO_STREAM_CACHE.get(key)
            if cached is not None:
                return not cached
    return False


def video2audio(input_file: str, output: str = "", *, preserve_source_audio=False) -> bool:
    """使用ffmpeg将视频转换为音频"""
    from app.core.bk_asr.gpu_runtime import worker_env

    # 创建output目录
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output = str(output)
    cmd = [
        "ffmpeg",
        "-i",
        input_file,
        "-map",
        "0:a:0",
        *([] if preserve_source_audio else ["-ac", "1", "-ar", "16000"]),
        "-af",
        "aresample=async=1",  # 处理音频同步问题
        "-y",
        output,
    ]
    logger.info(f"转换为音频执行命令: {' '.join(cmd)}")

    try:
        result = run_process(
            cmd,
            capture_output=True,
            check=True,
            env=worker_env(),
            encoding="utf-8",
            errors="replace",
            creationflags=(
                subprocess.CREATE_NO_WINDOW
                if hasattr(subprocess, "CREATE_NO_WINDOW")
                else 0
            ),
        )
        if result.returncode == 0 and Path(output).is_file():
            return True
        else:
            logger.error("音频转换失败")
            return False
    except Exception as e:
        check_cancelled()
        logger.exception(f"音频转换出错: {str(e)}")
        return False


def check_cuda_available() -> bool:
    """检查CUDA是否可用"""
    logger.info("检查CUDA是否可用")
    try:
        # 首先检查ffmpeg是否支持cuda
        result = subprocess.run(
            ["ffmpeg", "-hwaccels"],
            capture_output=True,
            text=True,
            creationflags=(
                subprocess.CREATE_NO_WINDOW
                if hasattr(subprocess, "CREATE_NO_WINDOW")
                else 0
            ),
        )
        if "cuda" not in result.stdout.lower():
            logger.info("CUDA不在支持的硬件加速器列表中")
            return False

        # 进一步检查CUDA设备信息
        result = subprocess.run(
            ["ffmpeg", "-hide_banner", "-init_hw_device", "cuda"],
            capture_output=True,
            text=True,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )

        # 如果stderr中包含"Cannot load cuda" 或 "Failed to load"等错误信息，说明CUDA不可用
        if any(
            error in result.stderr.lower()
            for error in ["cannot load cuda", "failed to load", "error"]
        ):
            logger.info("CUDA设备初始化失败")
            return False

        logger.info("CUDA可用")
        return True

    except Exception as e:
        logger.exception(f"检查CUDA出错: {str(e)}")
        return False


def available_video_output(path: Path) -> Path:
    if not path.exists():
        return path
    for version in count(2):
        candidate = path.with_name(f"{path.stem} ({version}){path.suffix}")
        if not candidate.exists():
            return candidate


def _publish_video(staged: Path, requested: Path, overwrite: bool) -> Path:
    if overwrite:
        staged.replace(requested)
        return requested
    while True:
        path = available_video_output(requested)
        check_cancelled()
        try:
            # Windows rename refuses to clobber. On POSIX a hard link provides
            # the same atomic no-clobber publish within the output filesystem.
            if os.name == "nt":
                staged.rename(path)
            else:
                os.link(staged, path)
        except FileExistsError:
            continue
        return path


def _nvenc_available(encoder: str, width: int, height: int) -> bool:
    try:
        result = run_process(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin",
             "-f", "lavfi", "-i", f"color=s={width}x{height}:r=10", "-frames:v", "1",
             "-c:v", encoder, "-f", "null", "-"],
            timeout=8, capture_output=True,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        return result.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def _scale_subtitle_styles(script: str, factor: float) -> str:
    pixel_fields = (2, 13, 16, 17, 19, 20, 21)
    lines = script.splitlines(keepends=True)
    for index, line in enumerate(lines):
        if not line.startswith("Style:"):
            continue
        fields = line.rstrip("\r\n").split(",")
        if len(fields) != 23:
            continue
        try:
            for field in pixel_fields:
                scaled = float(fields[field]) * factor
                fields[field] = str(round(scaled)) if field >= 19 else f"{scaled:.3f}".rstrip("0").rstrip(".")
        except ValueError:
            continue
        lines[index] = ",".join(fields) + line[len(line.rstrip("\r\n")):]
    return "".join(lines)


def _prepare_hard_subtitle(source: Path, folder: Path, width: int, height: int) -> Path:
    from app.common.config import cfg
    from app.core.bk_asr.asr_data import ASRData
    from .get_subtitle_style import get_subtitle_style

    temp = folder / "subtitle.ass"
    portrait = height > width
    style_scale = height / (852 if portrait else 720)
    if source.suffix.lower() in (".srt", ".vtt"):
        # Keep imported cue order and use both styles when our SRT layout is known.
        data = ASRData.from_subtitle_file(str(source), srt_fallback_layout="仅原文")
        if not data.segments and source.read_bytes().strip():
            raise ValueError("字幕文件中没有有效字幕")
        style = get_subtitle_style(cfg.subtitle_style_name.value)
        layout = data.file_layout if data.file_layout in ("原文在上", "译文在上") else "仅原文"
        script = data.to_ass(style, layout=layout, video_width=width, video_height=height)
    else:
        temp = folder / f"subtitle{source.suffix.lower()}"
        if source.suffix.lower() != ".ass":
            shutil.copy2(source, temp)
            return temp
        script = source.read_text(encoding="utf-8-sig")
        if "; Script generated by VideoCaptioner" not in script:
            # Preserve the canvas, positions and overrides of externally authored ASS.
            shutil.copy2(source, temp)
            return temp
    temp.write_text(_scale_subtitle_styles(script, style_scale), encoding="utf-8")
    auto_wrap_ass_file(str(temp), video_width=width, video_height=height)
    return temp


def add_subtitles(
    input_file: str,
    subtitle_file: str,
    output: str,
    quality: Literal[
        "ultrafast",
        "superfast",
        "veryfast",
        "faster",
        "fast",
        "medium",
        "slow",
        "slower",
        "veryslow",
    ] = "medium",
    vcodec: str = "hevc_nvenc",
    soft_subtitle: bool = False,
    progress_callback: callable = None,
    video_bitrate_mbps: int = 0,
    *, overwrite: bool = True,
) -> str:
    input_path = Path(input_file).resolve()
    subtitle_path = Path(subtitle_file).resolve()
    output_path = Path(output).resolve()
    if not input_path.is_file():
        raise FileNotFoundError(f"输入文件不存在: {input_path}")
    if is_audio_only_media(str(input_path)):
        raise ValueError("输入文件为纯音频（无视频画面），无法进行视频字幕合成，请直接使用生成的字幕文件")
    if not subtitle_path.is_file():
        raise FileNotFoundError(f"字幕文件不存在: {subtitle_path}")
    if input_path == output_path:
        raise ValueError("输出视频不能覆盖输入视频")
    if video_bitrate_mbps < 0:
        raise ValueError("视频码率不能小于 0")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    output_suffix = output_path.suffix.lower()
    if output_suffix == ".webm":
        soft_subtitle = False
        vcodec = "libvpx-vp9"

    # A simple relative filter filename avoids Windows drive-letter, quote and
    # Unicode path escaping. Each job owns its subtitle copy until FFmpeg exits.
    with tempfile.TemporaryDirectory(prefix="videocaptioner-synthesis-") as folder, \
            tempfile.TemporaryDirectory(prefix=".videocaptioner-", dir=output_path.parent) as output_folder:
        # Publish only a successful export. A failed retry must not truncate an
        # existing video or leave a partial file that looks like a finished one.
        staged_output = Path(output_folder) / output_path.name
        if soft_subtitle:
            temp_subtitle = Path(folder) / f"subtitle{subtitle_path.suffix.lower()}"
            shutil.copy2(subtitle_path, temp_subtitle)
        else:
            info = get_video_info(str(input_path)) or {}
            width, height = info.get("width") or 1280, info.get("height") or 720
            if info.get("rotation", 0) % 180 == 90:
                width, height = height, width
            temp_subtitle = _prepare_hard_subtitle(subtitle_path, Path(folder), width, height)
            for encoders in VIDEO_CODECS.values():
                if encoders.get("nvenc") == vcodec and vcodec.endswith("_nvenc"):
                    if not _nvenc_available(vcodec, width, height):
                        vcodec = encoders["cpu"]
                        message = "硬件编码不可用，已切换至 CPU 编码"
                        logger.info(message)
                        if progress_callback:
                            progress_callback(0, message)
                    break

        cmd = ["ffmpeg", "-hide_banner", "-nostdin", "-y"]
        if soft_subtitle:
            subtitle_codec = "copy" if output_suffix == ".mkv" else "mov_text"
            cmd.extend([
                "-i", str(input_path), "-i", str(temp_subtitle),
                "-map", "0:v:0", "-map", "0:a?", "-map", "1:s:0",
                "-c:v", "copy", "-c:a", "copy", "-c:s", subtitle_codec,
                "-disposition:s:0", "default",
            ])
        else:
            nvenc = vcodec.endswith("_nvenc")
            subtitle_filter = "ass" if temp_subtitle.suffix in (".ass", ".ssa") else "subtitles"
            audio_codec = "libopus" if output_suffix == ".webm" else "copy"
            cmd.extend([
                "-i", str(input_path), "-map", "0:v:0", "-map", "0:a?", "-sn",
                "-c:a", audio_codec, "-c:v", vcodec,
                "-vf", f"{subtitle_filter}=filename={temp_subtitle.name}",
            ])
            if nvenc:
                preset = {
                    "ultrafast": "p1", "superfast": "p2", "veryfast": "p3",
                    "faster": "p4", "fast": "p4", "medium": "p5",
                    "slow": "p6", "slower": "p7", "veryslow": "p7",
                }[quality]
                cmd.extend([
                    "-preset", preset, "-tune", "hq",
                    "-spatial-aq", "1", "-rc-lookahead", "20",
                ])
                if video_bitrate_mbps:
                    cmd.extend([
                        "-rc", "cbr", "-b:v", f"{video_bitrate_mbps}M",
                        "-maxrate", f"{video_bitrate_mbps}M",
                        "-bufsize", f"{video_bitrate_mbps * 2}M",
                    ])
                else:
                    cmd.extend(["-rc", "vbr", "-cq", "26", "-b:v", "0"])
            else:
                if vcodec in ("libaom-av1", "libvpx-vp9"):
                    cpu_used = {
                        "ultrafast": 6, "superfast": 6, "veryfast": 5,
                        "faster": 5, "fast": 4, "medium": 4,
                        "slow": 3, "slower": 2, "veryslow": 1,
                    }[quality]
                    if vcodec == "libaom-av1":
                        cpu_used += 2
                    cmd.extend(["-cpu-used", str(cpu_used), "-row-mt", "1"])
                    if not video_bitrate_mbps:
                        cmd.extend(["-crf", "32", "-b:v", "0"])
                else:
                    cmd.extend(["-preset", quality])
                if video_bitrate_mbps:
                    cmd.extend([
                        "-b:v", f"{video_bitrate_mbps}M",
                        "-maxrate", f"{video_bitrate_mbps}M",
                        "-bufsize", f"{video_bitrate_mbps * 2}M",
                    ])
            if vcodec in ("h264_nvenc", "libx264"):
                cmd.extend(["-pix_fmt", "yuv420p"])
            if vcodec in ("hevc_nvenc", "libx265") and output_suffix in (".mp4", ".m4v", ".mov"):
                cmd.extend(["-tag:v", "hvc1"])
        cmd.append(str(staged_output))
        mode = "软字幕" if soft_subtitle else "硬字幕烧录"
        logger.info("%s执行命令: %s", mode, subprocess.list2cmdline(cmd))

        process = None
        tail = deque(maxlen=80)
        total_duration = None
        last_progress = -1
        timestamp = r"(\d+):(\d{2}):(\d{2}(?:\.\d+)?)"
        try:
            process = start_process(
                cmd, cwd=folder, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                text=True, encoding="utf-8", errors="replace",
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            )
            with process.stderr:
                for line in process.stderr:
                    check_cancelled()
                    tail.append(line.rstrip())
                    if total_duration is None:
                        duration_match = re.search(r"Duration: " + timestamp, line)
                        if duration_match:
                            h, m, s = map(float, duration_match.groups())
                            total_duration = h * 3600 + m * 60 + s
                    time_match = re.search(r"time=" + timestamp, line)
                    if progress_callback and total_duration and time_match:
                        h, m, s = map(float, time_match.groups())
                        current_time = h * 3600 + m * 60 + s
                        progress = max(0, min(round(current_time / total_duration * 100), 99))
                        if progress != last_progress:
                            progress_callback(progress, "正在合成")
                            last_progress = progress
            return_code = process.wait()
            check_cancelled()
            if return_code != 0:
                details = "\n".join(tail)[-4000:]
                lowered = details.lower()
                if "matches no streams" in lowered or "does not contain any stream" in lowered:
                    raise ValueError(
                        "输入媒体不包含视频画面（纯音频），无法进行视频字幕合成，请直接使用生成的字幕文件"
                    )
                raise RuntimeError(f"FFmpeg 视频合成失败（退出码 {return_code}）\n{details}")
            if not staged_output.is_file() or staged_output.stat().st_size == 0:
                raise RuntimeError("FFmpeg 未生成有效的视频文件")
            try:
                check_cancelled()
                output_path = _publish_video(staged_output, output_path, overwrite)
            except OSError as error:
                raise RuntimeError(f"无法保存合成视频，请关闭正在占用输出文件的播放器后重试: {output_path}") from error
            if progress_callback:
                progress_callback(100, "合成完成")
            logger.info("视频合成完成: %s", output_path)
            return str(output_path)
        except Exception:
            if process is not None and process.poll() is None:
                process.kill()
                process.wait()
            raise


def get_video_info(file_path: str) -> Optional[Dict]:
    """获取视频信息"""
    try:
        cmd = ["ffmpeg", "-i", file_path]

        # logger.info(f"获取视频信息执行命令: {' '.join(cmd)}")
        result = run_process(
            cmd,
            timeout=10,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=(
                subprocess.CREATE_NO_WINDOW
                if hasattr(subprocess, "CREATE_NO_WINDOW")
                else 0
            ),
        )
        info = result.stderr

        video_info_dict = {
            "file_name": Path(file_path).stem,
            "file_path": file_path,
            "duration_seconds": 0,
            "bitrate_kbps": 0,
            "video_codec": "",
            "width": 0,
            "height": 0,
            "fps": 0,
            "audio_codec": "",
            "audio_sampling_rate": 0,
            "thumbnail_path": "",
        }

        if rotation_match := re.search(r"displaymatrix: rotation of (-?\d+(?:\.\d+)?)", info):
            video_info_dict["rotation"] = round(float(rotation_match.group(1)))

        # 提取时长
        if duration_match := re.search(r"Duration: (\d+):(\d+):(\d+\.\d+)", info):
            hours, minutes, seconds = map(float, duration_match.groups())
            video_info_dict["duration_seconds"] = hours * 3600 + minutes * 60 + seconds

        # 提取比特率
        if bitrate_match := re.search(r"bitrate: (\d+) kb/s", info):
            video_info_dict["bitrate_kbps"] = int(bitrate_match.group(1))

        # 提取音频流信息
        audio_stream_match = re.search(
            r"Stream #.*?Audio: (\w+)(?:\s*\([^)]*\))?(?:.*?(\d+)\s*Hz)?",
            info,
        )
        if audio_stream_match:
            video_info_dict["audio_codec"] = audio_stream_match.group(1)
            if audio_stream_match.group(2):
                video_info_dict["audio_sampling_rate"] = int(audio_stream_match.group(2))

        # 提取视频流信息
        if video_stream_match := re.search(
            r"Stream #.*?Video: (\w+)(?:\s*\([^)]*\))?.* (\d+)x(\d+).*?(?:(\d+(?:\.\d+)?)\s*(?:fps|tb[rn]))",
            info,
            re.DOTALL,
        ):
            video_info_dict.update(
                {
                    "video_codec": video_stream_match.group(1),
                    "width": int(video_stream_match.group(2)),
                    "height": int(video_stream_match.group(3)),
                    "fps": float(video_stream_match.group(4)),
                }
            )
            register_media_has_video_stream(file_path, True)
        else:
            logger.warning("未找到视频流信息")
            if audio_stream_match:
                register_media_has_video_stream(file_path, False)

        return video_info_dict
    except (OSError, subprocess.TimeoutExpired, ValueError) as e:
        logger.exception(f"获取视频信息时出错: {str(e)}")
        return None
