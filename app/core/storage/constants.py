# app/core/storage/constants.py
from enum import Enum
from datetime import timedelta


class TranslatorType(Enum):
    GOOGLE = "google"
    LLM = "llm"
    DEEPLX = "deeplx"


class OperationType(Enum):
    TRANSLATION = "translation"
    LLM_CALL = "llm_call"


# 缓存配置
CACHE_CONFIG = {
    "asr_max_age": timedelta(days=90),
    "max_age": timedelta(days=30),  # 缓存最大保存时间
    "db_filename": "cache.db",
    "cleanup_threshold": 10000,  # 触发清理的记录数阈值
}
