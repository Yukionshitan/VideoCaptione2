from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtWidgets import QFileDialog, QWidget
from qfluentwidgets import (
    ComboBoxSettingCard,
    CustomColorSettingCard,
    ExpandLayout,
    FluentIcon as FIF,
    HyperlinkCard,
    InfoBar,
    PushSettingCard,
    RangeSettingCard,
    ScrollArea,
    SettingCard,
    SettingCardGroup,
    SwitchSettingCard,
    setTheme,
    setThemeColor,
)

from app.common.config import cfg
from app.common.signal_bus import signalBus
from app.components.EditComboBoxSettingCard import EditComboBoxSettingCard
from app.components.LineEditSettingCard import LineEditSettingCard
from app.components.page_style import CollapsibleGroupCard as _DynamicExpandGroupCard, PageHeader, apply_page_font
from app.config import APP_NAME, VERSION
from app.core.entities import LLMServiceEnum, TranslatorServiceEnum
from app.core.utils.test_opanai import get_openai_models, test_openai


class SettingInterface(ScrollArea):
    """设置界面：高频配置直达，低频参数收进 ExpandGroupSettingCard 折叠分组。"""

    def __init__(self, parent=None):
        super().__init__(parent=parent)
        self.setWindowTitle(self.tr("设置"))
        self.scrollWidget = QWidget()
        self.expandLayout = ExpandLayout(self.scrollWidget)
        self.page_header = PageHeader(self.tr("设置"), self.tr("配置语音识别、翻译服务与导出偏好"), self)
        self.settingLabel = self.page_header.title_label

        self.__initGroups()
        self.__initCards()
        self.__initWidget()
        self.__initLayout()
        self.__connectSignalToSlot()
        self._refresh_expand_summaries()
        apply_page_font(self)

    def __initGroups(self):
        """初始化所有设置组"""
        self.transcribeGroup = SettingCardGroup(self.tr("转录配置"), self.scrollWidget)
        self.llmGroup = SettingCardGroup(self.tr("LLM配置"), self.scrollWidget)
        self.translate_serviceGroup = SettingCardGroup(
            self.tr("翻译服务"), self.scrollWidget
        )
        self.translateGroup = SettingCardGroup(self.tr("翻译与优化"), self.scrollWidget)
        self.subtitleGroup = SettingCardGroup(
            self.tr("字幕合成配置"), self.scrollWidget
        )
        self.saveGroup = SettingCardGroup(self.tr("保存配置"), self.scrollWidget)
        self.personalGroup = SettingCardGroup(self.tr("个性化"), self.scrollWidget)
        self.aboutGroup = SettingCardGroup(self.tr("关于"), self.scrollWidget)

    def __initCards(self):
        """初始化所有配置卡片"""
        # 转录配置卡片
        self.transcribeModelCard = ComboBoxSettingCard(
            cfg.transcribe_model,
            FIF.MICROPHONE,
            self.tr("转录模型"),
            self.tr("语音转换文字要使用的语音识别模型"),
            texts=[model.value for model in cfg.transcribe_model.validator.options],
            parent=self.transcribeGroup,
        )
        self.useAsrCacheCard = SwitchSettingCard(
            FIF.HISTORY,
            self.tr("启用转录缓存"),
            self.tr("重复处理同一媒体文件时直接复用历史识别结果"),
            cfg.use_asr_cache,
            self.transcribeGroup,
        )
        self.asrReviewModeCard = ComboBoxSettingCard(
            cfg.asr_review_mode,
            FIF.ROBOT,
            self.tr("ASR 核查模式"),
            self.tr("语音转录完成后的自动核查策略（智能核查为推荐默认，无需人工逐句确认）"),
            texts=[
                self.tr("快速模式"),
                self.tr("智能核查（推荐）"),
                self.tr("专业核查"),
            ],
            parent=self.transcribeGroup,
        )

        # LLM配置卡片
        self.__createLLMServiceCards()

        # 翻译服务卡片（高频切换顶层展示，低频性能与端点参数折叠）
        self.__createTranslateServiceCards()

        # 翻译与优化配置卡片
        self.subtitleTranslateCard = SwitchSettingCard(
            FIF.LANGUAGE,
            self.tr("字幕翻译"),
            self.tr("字幕处理过程是否对生成的字幕进行翻译"),
            cfg.need_translate,
            self.translateGroup,
        )
        self.targetLanguageCard = ComboBoxSettingCard(
            cfg.target_language,
            FIF.GLOBE,
            self.tr("目标语言"),
            self.tr("选择翻译字幕的目标语言"),
            texts=[lang.value for lang in cfg.target_language.validator.options],
            parent=self.translateGroup,
        )
        self.subtitleOptimizeAdvancedCard = _DynamicExpandGroupCard(
            FIF.EDIT,
            self.tr("校对与后处理选项"),
            self.tr("单独字幕校正开关与末尾标点清理"),
            self.translateGroup,
        )
        self.subtitleCorrectCard = SwitchSettingCard(
            FIF.EDIT,
            self.tr("单独字幕校正"),
            self.tr("使用 LLM 翻译时已内置同音词与专名校对；单独校正适用于单语字幕和传统机器翻译"),
            cfg.need_optimize,
            self.subtitleOptimizeAdvancedCard,
        )
        self.removePunctuationCard = SwitchSettingCard(
            FIF.BROOM,
            self.tr("清理末尾标点"),
            self.tr("导出字幕时移除行尾多余逗号与句号"),
            cfg.needs_remove_punctuation,
            self.subtitleOptimizeAdvancedCard,
        )
        self.skipNonverbalCard = SwitchSettingCard(
            FIF.ALIGNMENT, self.tr("拟声词免译"),
            self.tr("跳过纯喘息、笑声和独立感叹套话。审校表保留原句，成品字幕隐藏这些行。"),
            cfg.skip_nonverbal_translation, self.subtitleOptimizeAdvancedCard,
        )
        self.subtitleOptimizeAdvancedCard.addGroupWidget(self.skipNonverbalCard)
        self.subtitleOptimizeAdvancedCard.addGroupWidget(self.subtitleCorrectCard)
        self.subtitleOptimizeAdvancedCard.addGroupWidget(self.removePunctuationCard)

        # 字幕合成配置卡片（高频样式 + 自动合成顶层展示，布局与软字幕收进折叠组）
        self.subtitleStyleCard = HyperlinkCard(
            "",
            self.tr("修改"),
            FIF.FONT,
            self.tr("字幕样式"),
            self.tr("选择字幕的样式（颜色、大小、字体等）"),
            self.subtitleGroup,
        )
        self.needVideoCard = SwitchSettingCard(
            FIF.VIDEO,
            self.tr("自动合成视频"),
            self.tr("硬字幕模式下，字幕处理完成后自动生成视频"),
            cfg.need_video,
            self.subtitleGroup,
        )
        self.reviewBeforeSynthesisCard = SwitchSettingCard(
            FIF.ACCEPT,
            self.tr("翻译后进入字幕审校"),
            self.tr("字幕翻译完成后自动进入「字幕审校」复核修改，确认后再进入视频合成"),
            cfg.review_before_synthesis,
            self.subtitleGroup,
        )
        self.subtitleAdvancedCard = _DynamicExpandGroupCard(
            FIF.SETTING,
            self.tr("更多合成与布局选项"),
            self.tr("双语排布、软字幕模式与额外排布导出"),
            self.subtitleGroup,
        )
        self.subtitleLayoutCard = HyperlinkCard(
            "",
            self.tr("修改"),
            FIF.LAYOUT,
            self.tr("字幕布局"),
            self.tr("选择字幕的布局（单语、双语）"),
            self.subtitleAdvancedCard,
        )
        self.softSubtitleCard = SwitchSettingCard(
            FIF.DOCUMENT,
            self.tr("软字幕"),
            self.tr("开启时使用独立字幕文件，关闭时可将字幕烧录到画面"),
            cfg.soft_subtitle,
            self.subtitleAdvancedCard,
        )
        self.exportAllLayoutsCard = SwitchSettingCard(
            FIF.FOLDER,
            self.tr("额外导出全部排布字幕"),
            self.tr("关闭时仅生成当前选定排布的主字幕；开启时额外输出 4 种排布的 SRT"),
            cfg.export_all_layouts,
            self.subtitleAdvancedCard,
        )
        self.subtitleAdvancedCard.addGroupWidget(self.subtitleLayoutCard)
        self.subtitleAdvancedCard.addGroupWidget(self.softSubtitleCard)
        self.subtitleAdvancedCard.addGroupWidget(self.exportAllLayoutsCard)

        # 保存配置卡片
        self.savePathCard = PushSettingCard(
            self.tr("工作文件夹"),
            FIF.SAVE,
            self.tr("工作目录路径"),
            cfg.get(cfg.work_dir),
            self.saveGroup,
        )
        self.autoSaveOnExitCard = SwitchSettingCard(
            FIF.SAVE,
            self.tr("退出时自动保存字幕"),
            self.tr("关闭窗口时自动保存未落盘的字幕修改；仅在任务运行中或发生保存冲突时弹窗确认"),
            cfg.auto_save_on_exit,
            self.saveGroup,
        )

        # 个性化配置卡片（主题与主色顶层展示，低频重启生效项折叠）
        self.themeCard = ComboBoxSettingCard(
            cfg.themeMode,
            FIF.BRUSH,
            self.tr("应用主题"),
            self.tr("切换深色、浅色或跟随系统外观"),
            texts=[self.tr("浅色"), self.tr("深色"), self.tr("使用系统设置")],
            parent=self.personalGroup,
        )
        self.themeColorCard = CustomColorSettingCard(
            cfg.themeColor,
            FIF.PALETTE,
            self.tr("主题颜色"),
            self.tr("更改应用程序的全局主色（默认采用低饱和青蓝）"),
            self.personalGroup,
        )
        self.displayAdvancedCard = _DynamicExpandGroupCard(
            FIF.ZOOM,
            self.tr("缩放与界面语言"),
            self.tr("高分屏缩放比例与界面显示语言（修改后重启生效）"),
            self.personalGroup,
        )
        self.zoomCard = ComboBoxSettingCard(
            cfg.dpiScale,
            FIF.ZOOM,
            self.tr("界面缩放"),
            self.tr("更改小部件和字体的显示比例"),
            texts=["100%", "125%", "150%", "175%", "200%", self.tr("使用系统设置")],
            parent=self.displayAdvancedCard,
        )
        self.languageCard = ComboBoxSettingCard(
            cfg.language,
            FIF.LANGUAGE,
            self.tr("语言"),
            self.tr("设置您偏好的界面语言"),
            texts=["简体中文", "繁體中文", "English", self.tr("使用系统设置")],
            parent=self.displayAdvancedCard,
        )
        self.displayAdvancedCard.addGroupWidget(self.zoomCard)
        self.displayAdvancedCard.addGroupWidget(self.languageCard)

        # 关于卡片
        self.aboutCard = SettingCard(
            FIF.INFO,
            self.tr("关于"),
            f"{APP_NAME} · {self.tr('版本')} {VERSION}",
            self.aboutGroup,
        )

        # 添加卡片到对应的组
        self.translateGroup.addSettingCard(self.subtitleTranslateCard)
        self.translateGroup.addSettingCard(self.targetLanguageCard)
        self.translateGroup.addSettingCard(self.subtitleOptimizeAdvancedCard)

        self.subtitleGroup.addSettingCard(self.subtitleStyleCard)
        self.subtitleGroup.addSettingCard(self.needVideoCard)
        self.subtitleGroup.addSettingCard(self.reviewBeforeSynthesisCard)
        self.subtitleGroup.addSettingCard(self.subtitleAdvancedCard)

        self.saveGroup.addSettingCard(self.savePathCard)
        self.saveGroup.addSettingCard(self.autoSaveOnExitCard)

        self.personalGroup.addSettingCard(self.themeCard)
        self.personalGroup.addSettingCard(self.themeColorCard)
        self.personalGroup.addSettingCard(self.displayAdvancedCard)

        self.aboutGroup.addSettingCard(self.aboutCard)

    def __createLLMServiceCards(self):
        """创建LLM服务相关的配置卡片"""
        self.llmServiceCard = ComboBoxSettingCard(
            cfg.llm_service,
            FIF.ROBOT,
            self.tr("LLM 服务"),
            self.tr("选择大语言模型服务，用于字幕断句、同音校对与翻译"),
            texts=[service.value for service in cfg.llm_service.validator.options],
            parent=self.llmGroup,
        )

        self.openaiOfficialApiCard = HyperlinkCard(
            "https://api.videocaptioner.cn/register?aff=UrLB",
            self.tr("访问"),
            FIF.DEVELOPER_TOOLS,
            self.tr("VideoCaptioner 官方API"),
            self.tr("集成多种大语言模型，支持高并发字幕优化、翻译"),
            self.llmGroup,
        )
        self.openaiOfficialApiCard.setVisible(False)

        service_configs = {
            LLMServiceEnum.OPENAI: {
                "prefix": "openai",
                "api_key_cfg": cfg.openai_api_key,
                "api_base_cfg": cfg.openai_api_base,
                "model_cfg": cfg.openai_model,
                "default_base": "https://api.openai.com/v1",
                "default_models": [
                    "gpt-4o-mini",
                    "gpt-4o",
                    "claude-3-5-sonnet-20241022",
                ],
            },
            LLMServiceEnum.SILICON_CLOUD: {
                "prefix": "silicon_cloud",
                "api_key_cfg": cfg.silicon_cloud_api_key,
                "api_base_cfg": cfg.silicon_cloud_api_base,
                "model_cfg": cfg.silicon_cloud_model,
                "default_base": "https://api.siliconflow.cn/v1",
                "default_models": ["deepseek-ai/DeepSeek-V3"],
            },
            LLMServiceEnum.DEEPSEEK: {
                "prefix": "deepseek",
                "api_key_cfg": cfg.deepseek_api_key,
                "api_base_cfg": cfg.deepseek_api_base,
                "model_cfg": cfg.deepseek_model,
                "default_base": "https://api.deepseek.com/v1",
                "default_models": ["deepseek-chat"],
            },
            LLMServiceEnum.OLLAMA: {
                "prefix": "ollama",
                "api_key_cfg": cfg.ollama_api_key,
                "api_base_cfg": cfg.ollama_api_base,
                "model_cfg": cfg.ollama_model,
                "default_base": "http://localhost:11434/v1",
                "default_models": ["qwen2.5:7b"],
            },
            LLMServiceEnum.LM_STUDIO: {
                "prefix": "LM Studio",
                "api_key_cfg": cfg.lm_studio_api_key,
                "api_base_cfg": cfg.lm_studio_api_base,
                "model_cfg": cfg.lm_studio_model,
                "default_base": "http://localhost:1234/v1",
                "default_models": ["qwen2.5:7b"],
            },
            LLMServiceEnum.GEMINI: {
                "prefix": "gemini",
                "api_key_cfg": cfg.gemini_api_key,
                "api_base_cfg": cfg.gemini_api_base,
                "model_cfg": cfg.gemini_model,
                "default_base": "https://generativelanguage.googleapis.com/v1beta/openai/",
                "default_models": ["gemini-2.0-flash-exp"],
            },
            LLMServiceEnum.CHATGLM: {
                "prefix": "chatglm",
                "api_key_cfg": cfg.chatglm_api_key,
                "api_base_cfg": cfg.chatglm_api_base,
                "model_cfg": cfg.chatglm_model,
                "default_base": "https://open.bigmodel.cn/api/paas/v4",
                "default_models": ["glm-4-flash"],
            },
            LLMServiceEnum.PUBLIC: {
                "prefix": "public",
                "api_key_cfg": cfg.public_api_key,
                "api_base_cfg": cfg.public_api_base,
                "model_cfg": cfg.public_model,
                "default_base": "https://api.public-model.com/v1",
                "default_models": ["public-model"],
            },
        }

        self.llm_service_configs = {}

        for service, config in service_configs.items():
            prefix = config["prefix"]
            if service == LLMServiceEnum.PUBLIC:
                self.llm_service_configs[service] = {
                    "cards": [],
                    "api_base": None,
                    "api_key": None,
                    "model": None,
                }
                continue

            api_key_card = LineEditSettingCard(
                config["api_key_cfg"],
                FIF.FINGERPRINT,
                self.tr("API Key"),
                self.tr(f"输入您的 {service.value} API Key"),
                "sk-" if service != LLMServiceEnum.OLLAMA else "",
                self.llmGroup,
            )
            setattr(self, f"{prefix}_api_key_card", api_key_card)

            api_base_card = LineEditSettingCard(
                config["api_base_cfg"],
                FIF.LINK,
                self.tr("Base URL"),
                self.tr(f"输入 {service.value} Base URL, 需要包含 /v1"),
                config["default_base"],
                self.llmGroup,
            )
            setattr(self, f"{prefix}_api_base_card", api_base_card)

            model_card = EditComboBoxSettingCard(
                config["model_cfg"],
                FIF.ROBOT,
                self.tr("模型"),
                self.tr(f"选择 {service.value} 模型"),
                config["default_models"],
                self.llmGroup,
            )
            setattr(self, f"{prefix}_model_card", model_card)

            cards = [api_key_card, api_base_card, model_card]
            self.llm_service_configs[service] = {
                "cards": cards,
                "api_base": api_base_card,
                "api_key": api_key_card,
                "model": model_card,
            }

        self.checkLLMConnectionCard = PushSettingCard(
            self.tr("检查连接"),
            FIF.LINK,
            self.tr("检查 LLM 连接"),
            self.tr("点击检查 API 连接是否正常，并获取模型列表"),
            self.llmGroup,
        )

        self.__onLLMServiceChanged(self.llmServiceCard.comboBox.currentText())

    def __createTranslateServiceCards(self):
        """创建翻译服务相关的配置卡片，低频参数收进 ExpandGroupSettingCard"""
        self.translatorServiceCard = ComboBoxSettingCard(
            cfg.translator_service,
            FIF.ROBOT,
            self.tr("翻译服务"),
            self.tr("选择翻译服务"),
            texts=[
                service.value for service in cfg.translator_service.validator.options
            ],
            parent=self.translate_serviceGroup,
        )

        self.translateAdvancedCard = _DynamicExpandGroupCard(
            FIF.SPEED_HIGH,
            self.tr("翻译高级参数"),
            self.tr("反思翻译、批处理大小、并发线程数与 DeepLx 端点"),
            self.translate_serviceGroup,
        )

        self.needReflectTranslateCard = SwitchSettingCard(
            FIF.EDIT,
            self.tr("需要反思翻译"),
            self.tr("启用反思翻译可以提高翻译质量，但耗费更多时间和token"),
            cfg.need_reflect_translate,
            self.translateAdvancedCard,
        )

        self.deeplxEndpointCard = LineEditSettingCard(
            cfg.deeplx_endpoint,
            FIF.LINK,
            self.tr("DeepLx 后端"),
            self.tr("输入 DeepLx 的后端地址(开启deeplx翻译时必填)"),
            "https://api.deeplx.org/translate",
            self.translateAdvancedCard,
        )

        self.batchSizeCard = RangeSettingCard(
            cfg.batch_size,
            FIF.ALIGNMENT,
            self.tr("批处理大小"),
            self.tr("每批处理字幕的数量，建议为 10 的倍数"),
            parent=self.translateAdvancedCard,
        )

        self.threadNumCard = RangeSettingCard(
            cfg.thread_num,
            FIF.SPEED_HIGH,
            self.tr("线程数"),
            self.tr(
                "请求并行处理的数量，模型服务商允许的情况下建议尽可能大，数值越大速度越快"
            ),
            parent=self.translateAdvancedCard,
        )

        self.useTranslationCacheCard = SwitchSettingCard(
            FIF.HISTORY,
            self.tr("启用翻译缓存"),
            self.tr("重复翻译相同字幕时复用历史结果；关闭后每次重新请求翻译接口"),
            cfg.use_translation_cache,
            self.translateAdvancedCard,
        )

        self.translateAdvancedCard.addGroupWidget(self.needReflectTranslateCard)
        self.translateAdvancedCard.addGroupWidget(self.deeplxEndpointCard)
        self.translateAdvancedCard.addGroupWidget(self.batchSizeCard)
        self.translateAdvancedCard.addGroupWidget(self.threadNumCard)
        self.translateAdvancedCard.addGroupWidget(self.useTranslationCacheCard)

        self.translate_serviceGroup.addSettingCard(self.translatorServiceCard)
        self.translate_serviceGroup.addSettingCard(self.translateAdvancedCard)

        self.__onTranslatorServiceChanged(
            self.translatorServiceCard.comboBox.currentText()
        )

    def __initWidget(self):
        self.resize(1000, 800)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setViewportMargins(0, 92, 0, 20)
        self.setWidget(self.scrollWidget)
        self.setWidgetResizable(True)
        self.setObjectName("settingInterface")

        self.scrollWidget.setObjectName("scrollWidget")
        self.settingLabel.setObjectName("settingLabel")

        self.__onTranslatorServiceChanged(
            self.translatorServiceCard.comboBox.currentText()
        )

        self.setStyleSheet(
            """
            SettingInterface, #scrollWidget {
                background-color: transparent;
            }
            QScrollArea {
                border: none;
                background-color: transparent;
            }
        """
        )

    def __initLayout(self):
        """初始化布局"""
        self.page_header.setGeometry(24, 16, self.width() - 48, 60)

        self.transcribeGroup.addSettingCard(self.transcribeModelCard)
        self.transcribeGroup.addSettingCard(self.useAsrCacheCard)
        self.transcribeGroup.addSettingCard(self.asrReviewModeCard)

        self.llmGroup.addSettingCard(self.llmServiceCard)
        self.llmGroup.addSettingCard(self.openaiOfficialApiCard)
        for config in self.llm_service_configs.values():
            for card in config["cards"]:
                self.llmGroup.addSettingCard(card)
        self.llmGroup.addSettingCard(self.checkLLMConnectionCard)

        self.expandLayout.setSpacing(20)
        self.expandLayout.setContentsMargins(24, 0, 24, 24)
        self.expandLayout.addWidget(self.transcribeGroup)
        self.expandLayout.addWidget(self.llmGroup)
        self.expandLayout.addWidget(self.translate_serviceGroup)
        self.expandLayout.addWidget(self.translateGroup)
        self.expandLayout.addWidget(self.subtitleGroup)
        self.expandLayout.addWidget(self.saveGroup)
        self.expandLayout.addWidget(self.personalGroup)
        self.expandLayout.addWidget(self.aboutGroup)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.page_header.setGeometry(24, 16, max(0, self.width() - 48), 60)

    def __connectSignalToSlot(self):
        """连接信号与槽"""
        cfg.appRestartSig.connect(self.__showRestartTooltip)

        self.llmServiceCard.comboBox.currentTextChanged.connect(
            self.__onLLMServiceChanged
        )
        self.translatorServiceCard.comboBox.currentTextChanged.connect(
            self.__onTranslatorServiceChanged
        )

        self.checkLLMConnectionCard.clicked.connect(self.checkLLMConnection)
        self.savePathCard.clicked.connect(self.__onsavePathCardClicked)

        self.subtitleStyleCard.linkButton.clicked.connect(
            lambda: self.window().switchTo(self.window().subtitleStyleInterface)
        )
        self.subtitleLayoutCard.linkButton.clicked.connect(
            lambda: self.window().switchTo(self.window().subtitleStyleInterface)
        )

        # 个性化（在 ComboBoxSettingCard 完成 qconfig.set 更新 qconfig.theme 后再刷新全局样式表）
        self.themeCard.comboBox.currentIndexChanged.connect(self.__onThemeChanged)
        self.themeColorCard.colorChanged.connect(setThemeColor)

        # 全局 signalBus
        self.transcribeModelCard.comboBox.currentTextChanged.connect(
            signalBus.transcription_model_changed
        )
        self.subtitleCorrectCard.checkedChanged.connect(
            signalBus.subtitle_optimization_changed
        )
        self.subtitleTranslateCard.checkedChanged.connect(
            signalBus.subtitle_translation_changed
        )
        self.targetLanguageCard.comboBox.currentTextChanged.connect(
            signalBus.target_language_changed
        )
        self.softSubtitleCard.checkedChanged.connect(signalBus.soft_subtitle_changed)
        self.needVideoCard.checkedChanged.connect(signalBus.need_video_changed)

        # Keep collapsed ExpandGroupSettingCard summaries up to date
        self._summary_cfg_items = (
            cfg.translator_service,
            cfg.need_reflect_translate,
            cfg.batch_size,
            cfg.thread_num,
            cfg.use_translation_cache,
            cfg.deeplx_endpoint,
            cfg.need_optimize,
            cfg.need_translate,
            cfg.skip_nonverbal_translation,
            cfg.needs_remove_punctuation,
            cfg.subtitle_layout,
            cfg.soft_subtitle,
            cfg.export_all_layouts,
            cfg.dpiScale,
            cfg.language,
        )
        for item in self._summary_cfg_items:
            item.valueChanged.connect(self._refresh_expand_summaries)

    def __onThemeChanged(self, _index: int):
        setTheme(cfg.get(cfg.themeMode))

    def closeEvent(self, event):
        for item in getattr(self, "_summary_cfg_items", ()):
            try:
                item.valueChanged.disconnect(self._refresh_expand_summaries)
            except (TypeError, RuntimeError):
                pass
        super().closeEvent(event)

    def _refresh_expand_summaries(self, *_):
        if hasattr(self, "translateAdvancedCard"):
            service = cfg.translator_service.value
            if service == TranslatorServiceEnum.OPENAI:
                reflect = self.tr("反思开") if cfg.need_reflect_translate.value else self.tr("反思关")
                self.translateAdvancedCard.setContent(
                    self.tr(f"批处理 {cfg.batch_size.value} 条 · 并发 {cfg.thread_num.value} 线程 · {reflect}")
                )
            elif service == TranslatorServiceEnum.DEEPLX:
                endpoint_state = self.tr("已配置端点") if cfg.deeplx_endpoint.value.strip() else self.tr("未配置端点")
                self.translateAdvancedCard.setContent(
                    self.tr(f"DeepLx {endpoint_state} · 并发 {cfg.thread_num.value} 线程")
                )
            else:
                self.translateAdvancedCard.setContent(
                    self.tr(f"并发 {cfg.thread_num.value} 线程")
                )

        if hasattr(self, "subtitleOptimizeAdvancedCard"):
            opt_txt = self.tr("单独校正开") if cfg.need_optimize.value else self.tr("单独校正关")
            punct_txt = self.tr("去末尾标点开") if cfg.needs_remove_punctuation.value else self.tr("保留标点")
            if cfg.need_translate.value and cfg.translator_service.value == TranslatorServiceEnum.OPENAI:
                opt_txt = self.tr("翻译时校正")
            skip_txt = self.tr("拟声词免译") if cfg.skip_nonverbal_translation.value else self.tr("翻译拟声词")
            self.subtitleOptimizeAdvancedCard.setContent(f"{opt_txt} · {punct_txt} · {skip_txt}")

        if hasattr(self, "subtitleAdvancedCard"):
            sub_mode = self.tr("软字幕封装") if cfg.soft_subtitle.value else self.tr("硬字幕烧录")
            extra_txt = self.tr(" · 导出全部排布") if cfg.export_all_layouts.value else ""
            self.subtitleAdvancedCard.setContent(
                self.tr(f"排布：{cfg.subtitle_layout.value} · {sub_mode}{extra_txt}")
            )

        if hasattr(self, "displayAdvancedCard"):
            scale_val = cfg.dpiScale.value
            scale_txt = self.tr("跟随系统") if scale_val == "Auto" else f"{int(float(scale_val) * 100)}%"
            self.displayAdvancedCard.setContent(
                self.tr(f"缩放：{scale_txt} · 语言：{self.languageCard.comboBox.currentText()}（重启生效）")
            )

    def __showRestartTooltip(self):
        """显示重启提示"""
        InfoBar.success(
            self.tr("更新成功"),
            self.tr("配置将在重启后生效"),
            duration=1500,
            parent=self,
        )

    def __onsavePathCardClicked(self):
        """处理保存路径卡片点击事件"""
        folder = QFileDialog.getExistingDirectory(self, self.tr("选择文件夹"), "./")
        if not folder or cfg.get(cfg.work_dir) == folder:
            return
        cfg.set(cfg.work_dir, folder)
        self.savePathCard.setContent(folder)

    def checkLLMConnection(self):
        """检查 LLM 连接"""
        current_service = LLMServiceEnum(self.llmServiceCard.comboBox.currentText())
        service_config = self.llm_service_configs.get(current_service)
        if not service_config:
            return

        if current_service == LLMServiceEnum.PUBLIC:
            api_base = cfg.public_api_base.value
            api_key = cfg.public_api_key.value
            model = cfg.public_model.value
        else:
            api_base = (
                service_config["api_base"].lineEdit.text()
                if service_config["api_base"]
                else ""
            )
            api_key = (
                service_config["api_key"].lineEdit.text()
                if service_config["api_key"]
                else ""
            )
            model = (
                service_config["model"].comboBox.currentText()
                if service_config["model"]
                else ""
            )

        api_base = (api_base or "").strip()
        if not api_base.startswith(("http://", "https://")):
            InfoBar.error(
                self.tr("错误"),
                self.tr("请输入正确的 API Base, 含有 /v1"),
                duration=3000,
                parent=self,
            )
            return

        self.checkLLMConnectionCard.button.setEnabled(False)
        self.checkLLMConnectionCard.button.setText(self.tr("正在检查..."))

        self.connection_thread = LLMConnectionThread(api_base, api_key, model)
        self.connection_thread.finished.connect(self.onConnectionCheckFinished)
        self.connection_thread.error.connect(self.onConnectionCheckError)
        self.connection_thread.start()

    def onConnectionCheckError(self, message):
        """处理连接检查错误事件"""
        self.checkLLMConnectionCard.button.setEnabled(True)
        self.checkLLMConnectionCard.button.setText(self.tr("检查连接"))
        InfoBar.error(self.tr("LLM 连接测试错误"), message, duration=3000, parent=self)

    def onConnectionCheckFinished(self, is_success, message, models):
        """处理连接检查完成事件"""
        self.checkLLMConnectionCard.button.setEnabled(True)
        self.checkLLMConnectionCard.button.setText(self.tr("检查连接"))

        current_service = LLMServiceEnum(self.llmServiceCard.comboBox.currentText())

        if models:
            service_config = self.llm_service_configs.get(current_service)
            if service_config and service_config["model"]:
                temp = service_config["model"].comboBox.currentText()
                service_config["model"].setItems(models)
                service_config["model"].comboBox.setCurrentText(temp)

            InfoBar.success(
                self.tr("获取模型列表成功:"),
                self.tr("一共") + str(len(models)) + self.tr("个模型"),
                duration=3000,
                parent=self,
            )
        if not is_success:
            InfoBar.error(
                self.tr("LLM 连接测试错误"), message, duration=3000, parent=self
            )
        else:
            InfoBar.success(
                self.tr("LLM 连接测试成功"), message, duration=3000, parent=self
            )

    def __onLLMServiceChanged(self, service):
        """处理LLM服务切换事件"""
        current_service = LLMServiceEnum(service)

        for config in self.llm_service_configs.values():
            for card in config["cards"]:
                card.setVisible(False)

        self.openaiOfficialApiCard.setVisible(False)

        if current_service in self.llm_service_configs:
            for card in self.llm_service_configs[current_service]["cards"]:
                card.setVisible(True)

            service_config = self.llm_service_configs[current_service]
            if current_service == LLMServiceEnum.OLLAMA and service_config["api_key"]:
                if not service_config["api_key"].lineEdit.text():
                    service_config["api_key"].lineEdit.setText("ollama")
            if (
                current_service == LLMServiceEnum.LM_STUDIO
                and service_config["api_key"]
            ):
                if not service_config["api_key"].lineEdit.text():
                    service_config["api_key"].lineEdit.setText("lm-studio")

            if current_service == LLMServiceEnum.OPENAI:
                self.openaiOfficialApiCard.setVisible(True)

        self.llmGroup.adjustSize()
        self.expandLayout.update()

    def __onTranslatorServiceChanged(self, service):
        is_openai = service in [TranslatorServiceEnum.OPENAI.value]
        is_deeplx = service in [TranslatorServiceEnum.DEEPLX.value]

        self.translateAdvancedCard.set_group_widget_visible(self.needReflectTranslateCard, is_openai)
        self.translateAdvancedCard.set_group_widget_visible(self.batchSizeCard, is_openai)
        self.translateAdvancedCard.set_group_widget_visible(self.deeplxEndpointCard, is_deeplx)
        self.translateAdvancedCard.set_group_widget_visible(self.threadNumCard, True)
        self.translateAdvancedCard.set_group_widget_visible(self.useTranslationCacheCard, True)

        self._refresh_expand_summaries()
        self.translate_serviceGroup.adjustSize()
        self.expandLayout.update()


class LLMConnectionThread(QThread):
    finished = pyqtSignal(bool, str, list)
    error = pyqtSignal(str)

    def __init__(self, api_base, api_key, model):
        super().__init__()
        self.api_base = api_base
        self.api_key = api_key
        self.model = model

    def run(self):
        """检查 LLM 连接并获取模型列表"""
        try:
            is_success, message = test_openai(self.api_base, self.api_key, self.model)
            models = get_openai_models(self.api_base, self.api_key)
            self.finished.emit(is_success, message, models)
        except Exception as e:
            self.error.emit(str(e))
