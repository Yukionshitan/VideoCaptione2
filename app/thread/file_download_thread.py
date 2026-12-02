import hashlib
import os
import platform
import shutil
import subprocess

from PyQt5.QtCore import Qt, QThread, pyqtSignal

from app.config import CACHE_PATH
from app.core.utils.cancellation import register_task_process
from app.core.utils.logger import setup_logger

logger = setup_logger("download_thread")


def _verify_file_digest(path, expected_sha: str) -> bool:
    expected = str(expected_sha or "").strip().lower()
    if not expected:
        return True
    algo = "sha256" if len(expected) == 64 else ("sha1" if len(expected) == 40 else "")
    if not algo:
        raise ValueError(f"Unsupported checksum length: {len(expected)}")
    h = hashlib.new(algo)
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().lower() == expected


def _build_aria2c_command(url: str, temp_dir, filename: str) -> list[str]:
    cmd = [
        'aria2c',
        '--show-console-readout=false',
        '--summary-interval=1',
        '-x2',
        '-s2',
        '--connect-timeout=10',  # 连接超时时间10秒
        '--timeout=10',          # 数据传输超时时间10秒
        '--max-tries=2',         # 最大重试次数2次
        '--retry-wait=1',        # 重试等待时间1秒
        '--continue=true',       # 开启断点续传
        '--auto-file-renaming=false',
        '--allow-overwrite=true',
    ]
    try:
        import certifi

        ca_bundle = certifi.where()
        if ca_bundle and os.path.isfile(ca_bundle):
            cmd.append(f'--ca-certificate={ca_bundle}')
    except Exception:
        pass
    cmd.extend([f'--dir={temp_dir}', f'--out={filename}', url])
    return cmd


class FileDownloadThread(QThread):
    progress = pyqtSignal(float, str)
    finished = pyqtSignal()
    error = pyqtSignal(str)
    
    def __init__(self, url, save_path, *, expected_sha: str = ""):
        super().__init__()
        self.url = url
        self.save_path = save_path
        self.expected_sha = str(expected_sha or "").strip()
        self.process = None

    def run(self):
        try:
            # 创建缓存下载目录
            temp_dir = CACHE_PATH / "aria2c_download_cache"
            temp_dir.mkdir(parents=True, exist_ok=True)
            temp_file = temp_dir / os.path.basename(self.save_path)
            
            # 检查是否存在未完成的下载文件
            if temp_file.exists():
                logger.info(f"发现未完成的下载文件: {temp_file}")
            self.progress.emit(0, self.tr("正在连接..."))
            cmd = _build_aria2c_command(self.url, temp_dir, temp_file.name)
            
            # 根据操作系统设置不同的 subprocess 参数
            subprocess_args = {
                'stdout': subprocess.PIPE,
                'stderr': subprocess.PIPE,
                'universal_newlines': True,
                'encoding': 'utf-8'
            }
            
            # 仅在 Windows 系统上添加 CREATE_NO_WINDOW 标志
            if platform.system() == 'Windows':
                subprocess_args['creationflags'] = subprocess.CREATE_NO_WINDOW
            
            logger.info("运行下载命令: %s", " ".join(cmd))
            
            self.process = subprocess.Popen(
                cmd,
                **subprocess_args
            )
            register_task_process(self.process)
            
            while True:
                if self.process.poll() is not None:
                    break
                    
                line = self.process.stdout.readline()
                
                if '[#' in line and ']' in line:
                    try:
                        # 解析类似 "[#40ca1b 2.4MiB/74MiB(3%) CN:2 DL:3.9MiB ETA:18s]" 的格式
                        progress_part = line.split('(')[1].split(')')[0]
                        percent = float(progress_part.strip('%'))
                        
                        # 提取下载速度和剩余时间
                        speed = "0"
                        eta = ""
                        if "DL:" in line:
                            speed = line.split("DL:")[1].split()[0]
                        if "ETA:" in line:
                            eta = line.split("ETA:")[1].split(']')[0]
                        status_msg = f"{self.tr('速度')}: {speed}/s, {self.tr('剩余时间')}: {eta}"
                        self.progress.emit(percent, status_msg)
                    except Exception as e:
                        pass
                        
            if self.process.returncode == 0:
                if self.expected_sha and not _verify_file_digest(temp_file, self.expected_sha):
                    try:
                        temp_file.unlink(missing_ok=True)
                    except OSError:
                        pass
                    msg = self.tr("下载文件校验失败，已清理损坏文件，请重试")
                    logger.error("下载文件 SHA 校验不匹配: %s (expected=%s)", temp_file, self.expected_sha)
                    self.error.emit(msg)
                    return
                # 下载完成后移动文件到目标位置
                os.makedirs(os.path.dirname(self.save_path), exist_ok=True)
                shutil.move(str(temp_file), self.save_path)
                self.finished.emit()
            else:
                error = self.process.stderr.read()
                logger.error("下载失败: %s", error)
                self.error.emit(f"{self.tr('下载失败')}: {error}")
                
        except Exception as e:
            logger.error("下载异常: %s", str(e))
            self.error.emit(str(e))
            
    def stop(self):
        if self.process:
            self.process.terminate()
            try:
                self.process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.process.kill()
