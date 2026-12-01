# coding:utf-8
from enum import Enum
import json
from pathlib import Path

from PyQt5.QtCore import QLocale
from PyQt5.QtGui import QColor
from qfluentwidgets import (
    qconfig,
    QConfig,
    ConfigItem,
    OptionsConfigItem,
    BoolValidator,
    OptionsValidator,
    RangeConfigItem,
    RangeValidator,
    Theme,
    FolderValidator,
    ConfigSerializer,
    EnumSerializer,
)

from app.config import MODEL_PATH, WORK_PATH, SETTINGS_PATH
from app.core.bk_asr.hallucination_settings import HallucinationConfig
from app.core.utils.atomic_io import atomic_write_json
from app.core.utils.logger import setup_logger
from ..core.entities import (
    LLMServiceEnum,
    SplitTypeEnum,
    TargetLanguageEnum,
    TranscribeModelEnum,
    TranscribeLanguageEnum,
    TranslatorServiceEnum,
    WhisperModelEnum,
    FasterWhisperModelEnum,
    VadMethodEnum,
    SEGMENTATION_BACKEND_LEGACY,
    SEGMENTATION_BACKENDS,
    VIDEO_BITRATES_MBPS,
    VIDEO_CODECS,
    VIDEO_ENCODERS,
)


class Language(Enum):
    """软件语言"""

    CHINESE_SIMPLIFIED = QLocale(QLocale.Chinese, QLocale.China)
    CHINESE_TRADITIONAL = QLocale(QLocale.Chinese, QLocale.HongKong)
    ENGLISH = QLocale(QLocale.English)
    AUTO = QLocale()


class SubtitleLayoutEnum(Enum):
    """字幕布局"""

    TRANSLATE_ON_TOP = "译文在上"
    ORIGINAL_ON_TOP = "原文在上"
    ONLY_ORIGINAL = "仅原文"
    ONLY_TRANSLATE = "仅译文"


class LanguageSerializer(ConfigSerializer):
    """Language serializer"""

    def serialize(self, language):
        return language.value.name() if language != Language.AUTO else "Auto"

    def deserialize(self, value: str):
        return Language(QLocale(value)) if value != "Auto" else Language.AUTO


class Config(QConfig):
    """应用配置"""

    # LLM配置
    llm_service = OptionsConfigItem(
        "LLM",
        "LLMService",
        LLMServiceEnum.PUBLIC,
        OptionsValidator(LLMServiceEnum),
        EnumSerializer(LLMServiceEnum),
    )

    openai_model = ConfigItem("LLM", "OpenAI_Model", "gpt-4o-mini")
    openai_api_key = ConfigItem("LLM", "OpenAI_API_Key", "")
    openai_api_base = ConfigItem("LLM", "OpenAI_API_Base", "https://api.openai.com/v1")

    silicon_cloud_model = ConfigItem("LLM", "SiliconCloud_Model", "gpt-4o-mini")
    silicon_cloud_api_key = ConfigItem("LLM", "SiliconCloud_API_Key", "")
    silicon_cloud_api_base = ConfigItem(
        "LLM", "SiliconCloud_API_Base", "https://api.siliconflow.cn/v1"
    )

    deepseek_model = ConfigItem("LLM", "DeepSeek_Model", "deepseek-chat")
    deepseek_api_key = ConfigItem("LLM", "DeepSeek_API_Key", "")
    deepseek_api_base = ConfigItem(
        "LLM", "DeepSeek_API_Base", "https://api.deepseek.com/v1"
    )

    ollama_model = ConfigItem("LLM", "Ollama_Model", "llama2")
    ollama_api_key = ConfigItem("LLM", "Ollama_API_Key", "ollama")
    ollama_api_base = ConfigItem("LLM", "Ollama_API_Base", "http://localhost:11434/v1")

    lm_studio_model = ConfigItem("LLM", "LmStudio_Model", "qwen2.5:7b")
    lm_studio_api_key = ConfigItem("LLM", "LmStudio_API_Key", "lmstudio")
    lm_studio_api_base = ConfigItem(
        "LLM", "LmStudio_API_Base", "http://localhost:1234/v1"
    )

    gemini_model = ConfigItem("LLM", "Gemini_Model", "gemini-pro")
    gemini_api_key = ConfigItem("LLM", "Gemini_API_Key", "")
    gemini_api_base = ConfigItem(
        "LLM",
        "Gemini_API_Base",
        "https://generativelanguage.googleapis.com/v1beta/openai/",
    )

    chatglm_model = ConfigItem("LLM", "ChatGLM_Model", "glm-4")
    chatglm_api_key = ConfigItem("LLM", "ChatGLM_API_Key", "")
    chatglm_api_base = ConfigItem(
        "LLM", "ChatGLM_API_Base", "https://open.bigmodel.cn/api/paas/v4"
    )

    # 公益模型
    public_model = ConfigItem("LLM", "Public_Model", "gpt-4o-mini")
    public_api_key = ConfigItem(
        "LLM", "Public_API_Key", "please-do-not-use-for-personal-purposes"
    )
    public_api_base = ConfigItem("LLM", "Public_API_Base", "https://ddg.bkfeng.top/v1")

    # ------------------- 翻译配置 -------------------
    translator_service = OptionsConfigItem(
        "Translate",
        "TranslatorServiceEnum",
        TranslatorServiceEnum.BING,
        OptionsValidator(TranslatorServiceEnum),
        EnumSerializer(TranslatorServiceEnum),
    )
    need_reflect_translate = ConfigItem(
        "Translate", "NeedReflectTranslate", False, BoolValidator()
    )
    deeplx_endpoint = ConfigItem("Translate", "DeeplxEndpoint", "")
    batch_size = RangeConfigItem("Translate", "BatchSize", 10, RangeValidator(5, 30))
    thread_num = RangeConfigItem("Translate", "ThreadNum", 10, RangeValidator(1, 100))
    use_translation_cache = ConfigItem(
        "Translate", "UseTranslationCache", True, BoolValidator()
    )

    # ------------------- 转录配置 -------------------
    transcribe_model = OptionsConfigItem(
        "Transcribe",
        "TranscribeModel",
        TranscribeModelEnum.FASTER_WHISPER,
        OptionsValidator(TranscribeModelEnum),
        EnumSerializer(TranscribeModelEnum),
    )
    use_asr_cache = ConfigItem("Transcribe", "UseASRCache", True, BoolValidator())
    transcribe_language = OptionsConfigItem(
        "Transcribe",
        "TranscribeLanguage",
        TranscribeLanguageEnum.ENGLISH,
        OptionsValidator(TranscribeLanguageEnum),
        EnumSerializer(TranscribeLanguageEnum),
    )

    # ------------------- Whisper Cpp 配置 -------------------
    whisper_model = OptionsConfigItem(
        "Whisper",
        "WhisperModel",
        WhisperModelEnum.TINY,
        OptionsValidator(WhisperModelEnum),
        EnumSerializer(WhisperModelEnum),
    )

    # ------------------- Faster Whisper 配置 -------------------
    faster_whisper_program = ConfigItem(
        "FasterWhisper",
        "Program",
        "faster-whisper-xxl.exe",
    )
    faster_whisper_model = OptionsConfigItem(
        "FasterWhisper",
        "Model",
        (FasterWhisperModelEnum.LARGE_V3_TURBO
         if (MODEL_PATH / "faster-whisper-large-v3-turbo" / "model.bin").is_file()
         else FasterWhisperModelEnum.TINY),
        OptionsValidator(FasterWhisperModelEnum),
        EnumSerializer(FasterWhisperModelEnum),
    )
    faster_whisper_model_dir = ConfigItem("FasterWhisper", "ModelDir", "")
    faster_whisper_device = OptionsConfigItem(
        "FasterWhisper", "Device", "cuda", OptionsValidator(["cuda", "cpu"])
    )
    faster_whisper_preset = OptionsConfigItem(
        "FasterWhisper", "Preset", "自定义",
        OptionsValidator(["自定义", "兼容", "快速候选", "均衡候选", "精度候选", "轻声对白"]),
    )
    faster_whisper_batched = ConfigItem("FasterWhisper", "Batched", True, BoolValidator())
    faster_whisper_batch_size = OptionsConfigItem(
        "FasterWhisper", "BatchSize", 4, OptionsValidator([1, 2, 4, 8, 16, 32])
    )
    faster_whisper_auto_reduce_batch = ConfigItem(
        "FasterWhisper", "AutoReduceBatch", True, BoolValidator()
    )
    # VAD 参数
    faster_whisper_vad_filter = ConfigItem(
        "FasterWhisper", "VadFilter", True, BoolValidator()
    )
    faster_whisper_vad_threshold = RangeConfigItem(
        "FasterWhisper", "VadThreshold", 0.4, RangeValidator(0, 1)
    )
    faster_whisper_vad_method = OptionsConfigItem(
        "FasterWhisper",
        "VadMethod",
        VadMethodEnum.SILERO_V4,
        OptionsValidator(VadMethodEnum),
        EnumSerializer(VadMethodEnum),
    )
    # 人声提取
    faster_whisper_ff_mdx_kim2 = ConfigItem(
        "FasterWhisper", "FfMdxKim2", False, BoolValidator()
    )
    faster_whisper_ff_speechnorm = ConfigItem(
        "FasterWhisper", "FfSpeechnorm", False, BoolValidator()
    )
    faster_whisper_preserve_source_audio = ConfigItem(
        "FasterWhisper", "PreserveSourceAudio", True, BoolValidator()
    )
    # 文本处理参数
    faster_whisper_one_word = ConfigItem(
        "FasterWhisper", "OneWord", True, BoolValidator()
    )
    # 提示词
    faster_whisper_prompt = ConfigItem("FasterWhisper", "Prompt", "")

    # 识别结果检查，与模型/性能预设独立。
    hallucination_strength = OptionsConfigItem(
        "HallucinationFilter", "Strength", "保守", OptionsValidator(["保守", "均衡", "积极", "自定义"]))
    hallucination_enabled = ConfigItem("HallucinationFilter", "enabled", True, BoolValidator())
    hallucination_gap_seconds = RangeConfigItem("HallucinationFilter", "gap_seconds", 2.0, RangeValidator(0.1, 10))
    hallucination_long_gap_seconds = RangeConfigItem("HallucinationFilter", "long_gap_seconds", 3.0, RangeValidator(0.1, 30))
    hallucination_low_probability = RangeConfigItem("HallucinationFilter", "low_probability", 0.15, RangeValidator(0.01, 0.99))
    hallucination_weak_word_ratio = RangeConfigItem("HallucinationFilter", "weak_word_ratio", 0.5, RangeValidator(0.1, 1))
    hallucination_anomaly_threshold = RangeConfigItem("HallucinationFilter", "anomaly_threshold", 3.0, RangeValidator(0.5, 20))
    hallucination_known_only = ConfigItem("HallucinationFilter", "known_only", False, BoolValidator())
    hallucination_tail_relaxation = ConfigItem("HallucinationFilter", "tail_relaxation", False, BoolValidator())
    hallucination_tail_window_seconds = RangeConfigItem("HallucinationFilter", "tail_window_seconds", 60.0, RangeValidator(1, 300))
    hallucination_tail_gap_seconds = RangeConfigItem("HallucinationFilter", "tail_gap_seconds", 1.0, RangeValidator(0.1, 10))
    hallucination_supplementary_signals = ConfigItem("HallucinationFilter", "supplementary_signals", False, BoolValidator())
    hallucination_compression_ratio_threshold = RangeConfigItem("HallucinationFilter", "compression_ratio_threshold", 2.4, RangeValidator(1, 10))
    hallucination_repeat_min_count = RangeConfigItem("HallucinationFilter", "repeat_min_count", 3, RangeValidator(2, 10))
    hallucination_japanese_timing_boost = ConfigItem("HallucinationFilter", "japanese_timing_boost", False, BoolValidator())
    hallucination_japanese_long_word_seconds = RangeConfigItem("HallucinationFilter", "japanese_long_word_seconds", 6.0, RangeValidator(3, 15))
    hallucination_diagnostics = ConfigItem("HallucinationFilter", "diagnostics", False, BoolValidator())

    def hallucination_filter_values(self):
        return {name: self.get(getattr(self, f"hallucination_{name}"))
                for name in HallucinationConfig.__dataclass_fields__}

    # ------------------- Whisper API 配置 -------------------
    whisper_api_base = ConfigItem("WhisperAPI", "WhisperApiBase", "")
    whisper_api_key = ConfigItem("WhisperAPI", "WhisperApiKey", "")
    whisper_api_model = OptionsConfigItem("WhisperAPI", "WhisperApiModel", "")
    whisper_api_prompt = ConfigItem("WhisperAPI", "WhisperApiPrompt", "")

    # ------------------- 字幕配置 -------------------
    need_optimize = ConfigItem("Subtitle", "NeedOptimize", False, BoolValidator())
    skip_nonverbal_translation = ConfigItem("Subtitle", "SkipNonverbalTranslation", True, BoolValidator())
    need_translate = ConfigItem("Subtitle", "NeedTranslate", False, BoolValidator())
    need_split = ConfigItem("Subtitle", "NeedSplit", False, BoolValidator())
    segmentation_backend = OptionsConfigItem(
        "Subtitle",
        "SegmentationBackend",
        SEGMENTATION_BACKEND_LEGACY,
        OptionsValidator(list(SEGMENTATION_BACKENDS)),
    )
    split_type = OptionsConfigItem(
        "Subtitle",
        "SplitType",
        SplitTypeEnum.SENTENCE,
        OptionsValidator(SplitTypeEnum),
        EnumSerializer(SplitTypeEnum),
    )
    target_language = OptionsConfigItem(
        "Subtitle",
        "TargetLanguage",
        TargetLanguageEnum.CHINESE_SIMPLIFIED,
        OptionsValidator(TargetLanguageEnum),
        EnumSerializer(TargetLanguageEnum),
    )
    max_word_count_cjk = ConfigItem(
        "Subtitle", "MaxWordCountCJK", 25, RangeValidator(8, 100)
    )
    max_word_count_english = ConfigItem(
        "Subtitle", "MaxWordCountEnglish", 20, RangeValidator(8, 100)
    )
    needs_remove_punctuation = ConfigItem(
        "Subtitle", "NeedsRemovePunctuation", True, BoolValidator()
    )
    review_before_synthesis = ConfigItem(
        "Subtitle", "ReviewBeforeSynthesis", True, BoolValidator()
    )
    asr_review_mode = OptionsConfigItem(
        "Subtitle",
        "ASRReviewMode",
        "smart",
        OptionsValidator(["fast", "smart", "pro"]),
    )
    export_all_layouts = ConfigItem(
        "Subtitle", "ExportAllLayouts", False, BoolValidator()
    )
    custom_prompt_text = ConfigItem("Subtitle", "CustomPromptText", "")

    # ------------------- Agent 字幕裁判配置 -------------------
    agent_review_backend = OptionsConfigItem(
        "AgentReview",
        "Backend",
        "antigravity",
        OptionsValidator(["codex", "antigravity", "claude", "custom"]),
    )
    agent_review_custom_cmd = ConfigItem("AgentReview", "CustomCmd", "")
    agent_review_slice_audio = ConfigItem("AgentReview", "SliceAudio", True, BoolValidator())
    agent_review_boost_audio = ConfigItem("AgentReview", "BoostAudio", False, BoolValidator())
    agent_review_high_priority_only = ConfigItem("AgentReview", "HighPriorityOnly", True, BoolValidator())

    # ------------------- 字幕合成配置 -------------------
    soft_subtitle = ConfigItem("Video", "SoftSubtitle", False, BoolValidator())
    need_video = ConfigItem("Video", "NeedVideo", True, BoolValidator())
    video_bitrate_mbps = OptionsConfigItem(
        "Video", "BitrateMbps", 0, OptionsValidator(VIDEO_BITRATES_MBPS)
    )
    video_codec = OptionsConfigItem("Video", "Codec", "H.265", OptionsValidator(tuple(VIDEO_CODECS)))
    video_encoder = OptionsConfigItem("Video", "Encoder", "nvenc", OptionsValidator(VIDEO_ENCODERS))

    # ------------------- 字幕样式配置 -------------------
    subtitle_style_name = ConfigItem("SubtitleStyle", "StyleName", "default")
    subtitle_layout = ConfigItem("SubtitleStyle", "Layout", "译文在上")
    subtitle_preview_image = ConfigItem("SubtitleStyle", "PreviewImage", "")

    # ------------------- 保存配置 -------------------
    work_dir = ConfigItem("Save", "Work_Dir", WORK_PATH, FolderValidator())
    auto_save_on_exit = ConfigItem("Save", "AutoSaveOnExit", True, BoolValidator())

    # ------------------- 软件页面配置 -------------------
    micaEnabled = ConfigItem("MainWindow", "MicaEnabled", False, BoolValidator())
    dpiScale = OptionsConfigItem(
        "MainWindow",
        "DpiScale",
        "Auto",
        OptionsValidator([1, 1.25, 1.5, 1.75, 2, "Auto"]),
        restart=True,
    )
    language = OptionsConfigItem(
        "MainWindow",
        "Language",
        Language.AUTO,
        OptionsValidator(Language),
        LanguageSerializer(),
        restart=True,
    )

    # ------------------- 更新配置 -------------------
    checkUpdateAtStartUp = ConfigItem(
        "Update", "CheckUpdateAtStartUp", False, BoolValidator()
    )


_config_logger = setup_logger("config")


def _atomic_save_qconfig(self) -> None:
    """Atomically persist QConfig with a .bak copy so crashes cannot zero settings.json."""
    atomic_write_json(
        self._cfg.file,
        self._cfg.toDict(),
        indent=4,
        keep_backup=True,
        logger=_config_logger,
    )


def load_config_with_backup(
    settings_path: Path,
    config_obj: QConfig,
    *,
    use_global: bool = False,
) -> bool:
    """Load settings JSON, automatically falling back to .bak if the primary file is corrupted."""
    target = Path(settings_path)
    bak_path = Path(str(target) + ".bak")
    recovered = False
    primary_ok = False
    if target.is_file():
        try:
            parsed = json.loads(target.read_text(encoding="utf-8"))
            primary_ok = isinstance(parsed, dict)
        except (OSError, ValueError) as exc:
            _config_logger.warning("主配置文件 %s 损坏或不可读，尝试从备份恢复: %s", target, exc)
    if not primary_ok and bak_path.is_file():
        try:
            bak_data = json.loads(bak_path.read_text(encoding="utf-8"))
            if isinstance(bak_data, dict):
                atomic_write_json(target, bak_data, indent=4, keep_backup=False, logger=_config_logger)
                recovered = True
                _config_logger.warning("已从备份配置文件恢复设置: %s", bak_path)
        except (OSError, ValueError) as exc:
            _config_logger.warning("备份配置文件 %s 也不可读: %s", bak_path, exc)
    if use_global:
        qconfig.load(target, config_obj)
    else:
        config_obj.load(target)
    return recovered


QConfig.save = _atomic_save_qconfig

LEGACY_DEFAULT_THEME_COLOR = "#ff28f08b"
DEFAULT_THEME_COLOR = "#ff367e8a"

cfg = Config()
cfg.themeMode.value = Theme.DARK
cfg.themeColor.value = QColor(DEFAULT_THEME_COLOR)
load_config_with_backup(SETTINGS_PATH, cfg, use_global=True)
if cfg.themeColor.value.name(QColor.HexArgb).lower() == LEGACY_DEFAULT_THEME_COLOR:
    cfg.themeColor.value = QColor(DEFAULT_THEME_COLOR)
