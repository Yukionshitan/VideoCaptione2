import os
from typing import Optional

from app.core.utils.openai_compat import OpenAI

from ..utils.logger import setup_logger
from .asr_data import ASRData, ASRDataSeg, TIMING_ORIGIN_REAL_WORD, TIMING_ORIGIN_UNKNOWN
from .asr_evidence import ASREvidenceTrack, build_from_segments
from .base import BaseASR

logger = setup_logger("whisper_api")


class WhisperAPI(BaseASR):
    def __init__(
        self,
        audio_path: str,
        whisper_model: str,
        need_word_time_stamp: bool = False,
        language: str = "zh",
        prompt: str = "",
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        use_cache: bool = False,
    ):
        """
        初始化 Whisper API

        Args:
            audio_path: 音频文件路径
            model: 模型名称
            language: 语言代码,默认中文
            prompt: 提示词
            base_url: API基础URL,可选
            api_key: API密钥,可选
            use_cache: 是否使用缓存
        """
        super().__init__(audio_path, use_cache)

        # 优先使用传入的参数,否则使用环境变量
        self.base_url = base_url
        self.api_key = api_key

        if not self.base_url or not self.api_key:
            raise ValueError("必须设置 OPENAI_BASE_URL 和 OPENAI_API_KEY")

        self.model = whisper_model
        self.language = language
        self.prompt = prompt
        if self.language == "zh" and not self.prompt:
            self.prompt = "你好，我们需要使用简体中文，以下是普通话的句子。"
        self.need_word_time_stamp = need_word_time_stamp

        logger.info(
            f"初始化 WhisperAPI: model={whisper_model}, language={language}, prompt={self.prompt}"
        )
        self.client = OpenAI(base_url=self.base_url, api_key=self.api_key, timeout=120, max_retries=0)

    def _run(self, callback=None) -> dict:
        """执行语音识别"""
        return self._submit()

    def _make_segments(self, resp_data: dict) -> list[ASRDataSeg]:
        """从响应数据构建语音片段"""
        segments = []
        for seg in resp_data["segments"]:
            segments.append(
                ASRDataSeg(
                    text=seg["text"].strip(),
                    start_time=int(float(seg["start"]) * 1000),
                    end_time=int(float(seg["end"]) * 1000),
                )
            )
        return segments

    def _get_key(self) -> str:
        """获取缓存键值"""
        return (
            f"{self.crc32_hex}-{self.base_url}-{self.model}-{self.language}-"
            f"{int(bool(self.need_word_time_stamp))}-{self.prompt}"
        )

    def _build_evidence_track(self, resp_data: dict, segments: list[ASRDataSeg]) -> ASREvidenceTrack:
        raw_words = []
        if isinstance(resp_data, dict):
            for item in resp_data.get("words") or ():
                if isinstance(item, dict) and "start" in item and "end" in item:
                    raw_words.append(
                        {
                            "text": str(item.get("word") or "").strip(),
                            "start_ms": round(float(item["start"]) * 1000),
                            "end_ms": round(float(item["end"]) * 1000),
                        }
                    )
        return build_from_segments(
            segments=segments,
            raw_words_input=raw_words,
            timing_origin=TIMING_ORIGIN_REAL_WORD if raw_words else TIMING_ORIGIN_UNKNOWN,
            audio_sha256=self.audio_sha256,
            audio_crc32=self.crc32_hex,
            config_hash=self._config_hash(),
            cache_key=self._get_key(),
            asr_engine=self.__class__.__name__,
            model_name=str(self.model),
            language=str(self.language or ""),
        )

    def _submit(self) -> dict:
        """提交音频进行识别"""
        try:
            args = {}
            if self.need_word_time_stamp and "groq" not in self.base_url:
                args["timestamp_granularities"] = ["word", "segment"]
            lang = self.language if self.language and self.language != "auto" else None
            logger.info("开始识别音频...")
            completion = self.client.audio.transcriptions.create(
                model=self.model,
                temperature=0,
                response_format="verbose_json",
                file=("audio.mp3", self.file_binary, "audio/mp3"),
                prompt=self.prompt,
                language=lang,
                **args,
            )
            logger.info("音频识别完成")
            return completion.to_dict()
        except Exception as e:
            logger.exception(f"音频识别失败: {str(e)}")
            raise e
