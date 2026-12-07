import json
import os
import re
import subprocess
import sys
from collections import deque
from pathlib import Path

import requests
import yt_dlp
from PyQt5.QtCore import pyqtSignal

from app.config import APPDATA_PATH, ROOT_PATH
from app.core.utils.cancellation import check_cancelled, start_process
from app.thread.cancellable_thread import CancellableThread, cancellable_run
from app.core.utils.logger import setup_logger

logger = setup_logger("video_download_thread")


class VideoDownloadThread(CancellableThread):
    """视频下载线程类"""

    finished = pyqtSignal(
        str
    )  # 兼容旧监听器的完成信号(视频路径)
    download_finished = pyqtSignal(str, str)  # 原子完成信号(视频路径, 本次下载的字幕路径)
    progress = pyqtSignal(int, str)  # 发送下载进度的信号
    error = pyqtSignal(str)  # 发送错误信息的信号

    def __init__(self, url: str, work_dir: str):
        super().__init__()
        self.url = url
        self.work_dir = work_dir
        self.downloaded_subtitle_path = None

    @cancellable_run
    def run(self):
        base = ROOT_PATH.parent
        bundled = base / "runtime" / "python.exe"
        interpreter = str(bundled) if bundled.is_file() else sys.executable
        launcher = (
            "import os,sys; sys.path.insert(0,os.getcwd()); "
            "from app.thread.video_download_thread import download_worker; download_worker()"
        )
        env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
        process = start_process(
            [interpreter, "-B", "-c", launcher], cwd=base, env=env,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace",
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        messages = deque(maxlen=20)
        result = None
        try:
            with process.stdin:
                json.dump({"url": self.url, "work_dir": str(self.work_dir)}, process.stdin)
            with process.stdout:
                for line in process.stdout:
                    check_cancelled()
                    if not line.startswith("VIDEOCAPTIONER_DOWNLOAD "):
                        messages.append(line.strip())
                        continue
                    event, payload = json.loads(line.partition(" ")[2])
                    if event == "progress":
                        self.progress.emit(*payload)
                    elif event == "finished":
                        result = payload
                    elif event == "error":
                        messages.append(payload)
            exit_code = process.wait()
            check_cancelled()
        except (OSError, ValueError):
            check_cancelled()
            raise
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
        if exit_code != 0 or not result or not result[0]:
            detail = messages[-1] if messages else "没有找到下载完成的视频文件"
            raise RuntimeError(detail)
        video, subtitle = result
        self.downloaded_subtitle_path = subtitle or None
        self.download_finished.emit(video, subtitle)
        self.finished.emit(video)

    def progress_hook(self, d):
        """下载进度回调函数"""
        if d.get("status") == "downloading":
            total = d.get("total_bytes") or d.get("total_bytes_estimate")
            done = d.get("downloaded_bytes") or 0
            percent = min(99, round(100 * done / total)) if total else 0
            speed = d.get("speed")
            status = f"正在下载 · {speed / 1024:.0f} KiB/s" if speed else "正在下载"
            self.progress.emit(percent, status)
        elif d.get("status") == "finished":
            self.progress.emit(99, "正在整理下载文件")

    def sanitize_filename(self, name: str, replacement: str = "_") -> str:
        """清理文件名中不允许的字符"""
        # 定义不允许的字符
        forbidden_chars = r'<>:"/\\|?*'

        # 替换不允许的字符
        sanitized = re.sub(f"[{re.escape(forbidden_chars)}]", replacement, name)

        # 移除控制字符
        sanitized = re.sub(r"[\0-\31]", "", sanitized)

        # 去除文件名末尾的空格和点
        sanitized = sanitized.rstrip(" .")

        # 限制文件名长度
        max_length = 255
        if len(sanitized) > max_length:
            base, ext = os.path.splitext(sanitized)
            base_max_length = max_length - len(ext)
            sanitized = base[:base_max_length] + ext

        # 处理Windows保留名称
        windows_reserved_names = {
            "CON",
            "PRN",
            "AUX",
            "NUL",
            "COM1",
            "COM2",
            "COM3",
            "COM4",
            "COM5",
            "COM6",
            "COM7",
            "COM8",
            "COM9",
            "LPT1",
            "LPT2",
            "LPT3",
            "LPT4",
            "LPT5",
            "LPT6",
            "LPT7",
            "LPT8",
            "LPT9",
        }
        name_without_ext = os.path.splitext(sanitized)[0].upper()
        if name_without_ext in windows_reserved_names:
            sanitized = f"{sanitized}_"

        # 如果文件名为空，返回默认名称
        if not sanitized:
            sanitized = "default_filename"

        return sanitized

    def download(self, need_subtitle: bool = True, need_thumbnail: bool = False):
        """下载视频"""
        logger.info("开始下载视频: %s", self.url)

        # 初始化 ydl 选项
        initial_ydl_opts = {
            "outtmpl": {
                "default": "%(title)s.%(ext)s",
                "subtitle": "【下载字幕】.%(ext)s",
                "thumbnail": "thumbnail",
            },
            "format": "bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best",  # 优先下载mp4格式
            "progress_hooks": [self.progress_hook],  # 下载进度钩子
            "quiet": True,  # 禁用日志输出
            "no_warnings": True,  # 禁用警告信息
            "noprogress": True,
            "socket_timeout": 15,
            "ffmpeg_location": str(ROOT_PATH.parent / "resource" / "bin"),
            "writeautomaticsub": need_subtitle,  # 下载自动生成的字幕
            "writethumbnail": need_thumbnail,  # 下载缩略图
            "thumbnail_format": "jpg",  # 指定缩略图的格式
        }

        # 检查 cookies 文件
        cookiefile_path = APPDATA_PATH / "cookies.txt"
        if cookiefile_path.exists():
            logger.info(f"使用cookiefile: {cookiefile_path}")
            initial_ydl_opts["cookiefile"] = str(cookiefile_path)

        with yt_dlp.YoutubeDL(initial_ydl_opts) as ydl:
            # 提取视频信息（不下载）
            info_dict = ydl.extract_info(self.url, download=False)

            # 设置动态下载文件夹为视频标题 + 视频ID（避免同名视频互覆）
            video_title = self.sanitize_filename(info_dict.get("title", "MyVideo"))
            video_id = self.sanitize_filename(str(info_dict.get("id") or "")) if info_dict.get("id") else ""
            folder_name = f"{video_title}-{video_id}" if video_id else video_title
            video_work_dir = Path(self.work_dir) / self.sanitize_filename(folder_name)
            subtitle_language = info_dict.get("language", None)
            if subtitle_language:
                subtitle_language = subtitle_language.lower().split("-")[0]

            try:
                subtitle_download_link = None
                for l in info_dict["automatic_captions"]:
                    if l.startswith(subtitle_language):
                        subtitle_download_link = info_dict["automatic_captions"][l][-1][
                            "url"
                        ]
                        break
            except Exception:
                subtitle_download_link = None

            # 设置 yt-dlp 下载选项
            ydl_opts = {
                "paths": {
                    "home": str(video_work_dir),
                    "subtitle": str(video_work_dir / "subtitle"),
                    "thumbnail": str(video_work_dir),
                },
            }
            # 更新 yt-dlp 的配置
            ydl.params.update(ydl_opts)

            # 使用 process_info 进行下载
            ydl.process_info(info_dict)

            # 获取视频文件路径
            video_file_path = Path(ydl.prepare_filename(info_dict))
            if video_file_path.exists():
                video_file_path = str(video_file_path)
            else:
                video_file_path = None

            # 获取字幕文件路径
            subtitle_file_path = None
            for file in video_work_dir.glob("**/【下载字幕】*"):
                file_path = str(file)
                if subtitle_language and subtitle_language not in file_path:
                    logger.info(
                        "字幕语言错误，重新下载字幕: %s", subtitle_download_link
                    )
                    os.remove(file_path)
                    if subtitle_download_link:
                        response = requests.get(subtitle_download_link, timeout=(10, 20))
                        response.raise_for_status()
                        file_path = (
                            video_work_dir
                            / "subtitle"
                            / f"【下载字幕】{subtitle_language}.vtt"
                        )
                        if res := response.text:
                            with open(file_path, "w", encoding="utf-8") as f:
                                f.write(res)
                            subtitle_file_path = str(file_path)
                else:
                    subtitle_file_path = file_path
                break

            # 获取缩略图文件路径
            thumbnail_file_path = None
            for file in video_work_dir.glob("**/thumbnail*"):
                thumbnail_file_path = str(file)
                break

            logger.info(f"视频下载完成: {video_file_path}")
            logger.info(f"字幕文件路径: {subtitle_file_path}")
            return video_file_path, subtitle_file_path, thumbnail_file_path, info_dict


def download_worker():
    def send(event, payload):
        print("VIDEOCAPTIONER_DOWNLOAD " + json.dumps([event, payload], ensure_ascii=False), flush=True)

    request = json.load(sys.stdin)
    downloader = VideoDownloadThread(request["url"], request["work_dir"])
    downloader.progress.connect(lambda value, status: send("progress", [value, status]))
    try:
        video, subtitle, _, _ = downloader.download()
        send("finished", [str(video or ""), str(subtitle or "")])
    except Exception as error:
        send("error", str(error))
        sys.exit(1)
