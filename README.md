# VideoCaptioner（本地深度优化版）

一款面向本地长视频（尤其针对日语及多语种影视/访谈场景）的桌面端字幕制作工具，覆盖 **语音转录 → AI 辅助 ASR 核查 → 大模型翻译 → 原声对比审校 → 视频/字幕导出** 全链路。

本仓库在原有桌面端框架基础上进行了大量算法增强、工作流重构、稳定性加固与失效接口清理。以下重点说明本版本的核心改动。

---

## 核心改动一览

### 1. 升级为 6 步工作流与 AI 辅助 `ASR 核查`

将原本的转录后直连翻译流程扩展为 6 步一体化工作流：

```text
1 创建任务 → 2 语音转录 → 3 ASR 核查 → 4 字幕翻译 → 5 字幕审校 → 6 视频合成
```

- **新增 `3 ASR 核查` 页面（`app/view/asr_review_interface.py`）**：面向不熟悉源语言的审校者，提供 **快速模式（`fast`）**、**智能核查（`smart`，默认）**、**专业核查（`pro`）** 三种档位，统一汇聚「疑似漏句」「识别分歧」「时间轴异常」三类风险。
- **诊断与正式译文硬隔离**：ASR 核查阶段生成的临时中文诊断文本仅保留在内存态 `ephemeral_asr_diagnostics`，绝不写入正式译文或翻译缓存。
- **共享工作区与单一试听控制器**：`3/4/5` 步页面共享同一 `SubtitleWorkspace` 与 `AuditionController`，切页无需重复解包和预加载音频，大幅降低内存与切页卡顿。
- **批量队列冲突防护**：批量处理与单任务审校互通，支持从批量任务直接跳入人工审校并确认回流合成，同时防止对同一媒体文件并发写入。

---

### 2. ASR 引擎升级、证据轨与防幻觉过滤（ASR Core v2）

- **Faster-Whisper 顺序解码**
  - 支持兼容、快速候选、精度候选和轻声对白预设。
  - GPU 转录优先使用满足条件的本地 CUDA 后端，必要时回退到 Faster-Whisper-XXL。缓存键包含引擎指纹、模型、VAD 和过滤器版本。
- **词级声学证据轨（`ASREvidenceTrack`，`app/core/bk_asr/asr_evidence.py`）**：
  - 按「不可变原始证据 → 派生验证证据 → 字幕投影」三层保存词级血缘与验证记录，并通过 `ASREvidenceCache` 随 ASR 缓存完整恢复。
  - 严格区分真实词级时间戳（`real_word_timestamp`）与估算/缺失时间戳，禁止把伪词级时间戳当成声学对齐证据。
- **证据驱动的防幻觉过滤（`whisper-evidence-v14`，`app/core/bk_asr/hallucination_filter.py`）**：
  - 综合文本模式、词级置信度、异常拉伸/塌陷时间与静音覆盖率，拦截常见片头片尾套话（含片尾致谢变体）与极端连续复读循环。
- **双模型漏句扫描与异构二次核验**：
  - 集成无上下文 Whisper 重跑与本地 **Qwen3-ASR** 统一运行器（`QwenLocalRunner`），支持协作式取消与音频窗口裁剪，结合 `GapReviewDialog` 集中复查 VAD 语音未覆盖区间与低置信片段。
- **日语分句与声学边界精修**：
  - 补充日语语言学断句优化（`japanese_segment_refiner.py`）、声学起止边界精修（`acoustic_alignment_refiner.py`）与可选的实验性全局 DP 分句后端（`dp_segmenter.py`）。

---

### 3. 重听推荐治理与相邻成簇提效

针对真实长片审校中「高风险推荐误入成品」与「逐行反复点听耗时」两大痛点，重点重写了局部重听与推荐策略：

- **多路局部重听与语境评估（`app/core/bk_asr/row_retranscriber.py`）**：
  - 对疑点行支持标准路径、轻声增强（`speechnorm`）、前后扩窗（±1s）裁词及 Whisper / Qwen 双模型交叉重听，并结合上下文自动给出中文参考译文与合理性评级。
- **语境后置重排与风险推荐自动撤回**：
  - 推荐结果与缓存恢复共用同一套排序策略：首选被判为 `unlikely`（疑幻觉）时，自动撤回默认勾选与参考译文复用。
  - 若存在语境评为 `good` 的非循环备选：单模型支持时仅置顶展示、默认不勾选；仅当 Whisper 与 Qwen 共同支持时才恢复默认勾选。无合适备选时明确标示「需试听」。
  - 撤回推荐后仍保留各模型排名最高的非循环原始读数，方便人工对比或手动采用。
- **扩窗裁词拦截与译文复用双闸门**：
  - 跨边界命中已知套话或循环复读的扩窗父段在裁词前直接拦下（含旧缓存回放重判）。
  - 重听弹窗与审校侧栏同时校验参考译文，拦截 `unlikely` 候选以及夹带日文假名的异常中文译文，防止未经确认的错误文本直接流入成品。
- **局部成簇试听与连续块合并重听（`app/core/bk_asr/relisten_groups.py`）**：
  - 相隔不超过 `400ms`、总时长不超过 `12s` 的相邻疑点自动按簇连续播放试听，减少重复点播与上下文割裂。
  - 批量重听分散行时，自动将相隔 ≤`400ms`、总长 ≤`15s` 的连续块合并生成整段候选；块内 `<300ms` 的碎行随整段识别，界面标示「需试听」且默认不勾选，同时保留逐行修改、采纳或删除的粒度。
- **离线重听质量统计（`scripts/report_relisten_quality.py`）**：
  - 区分默认采纳与人工单独确认，按真实时间窗估算试听段数，持续追踪每百行试听负担与风险行进入成品的数量。

---

### 4. 可控翻译引擎与项目状态机（Translation Core v2.2）

- **稳定身份与防错写保护**：引入实时 `segment_id` 索引、单行递增版本与 `AsyncWriteGuard` 并发写回校验；异步重译或复核结果绝不覆盖已冻结行（`frozen`）或人工已编辑行。
- **两层单条缓存与原子化持久化**：翻译进度与状态通过 `atomic_write_json`（附 `.bak` 备份）落盘，支持异常退出草稿保留、自动恢复与精确续跑。
- **多语种定稿保护（`basis_status`）**：在某一语言下修改原文后切换到其他语言时，不再静默清空历史定稿译文，而是保留原译文并标为 `source_changed` 提醒人工核对。
- **上下文质量约束**：支持分块上下文翻译、反思/L3 复核、角色-声优对照表与术语校验（`cast_validator.py`）、纯拟声词/语气词免译与多路限流退避（`rate_limit.py`）。

---

### 5. Agent 离线音频审校包与安全应用

- 将字幕 Agent 核查拆分为模块化子包 `app/core/subtitle_processor/agent_review/`（`models` / `packer` / `cli` / `applier`）。
- 在审校页选择「导出 → 导出外部核查包」，将包内的 `PROMPT.md`、`manifest.json` 和原声切片交给 Agent。通过「更多工具 → 导入核查裁决」载入返回的 `decisions.json`。也可在「更多工具」直接运行已配置的本地 CLI。
- 待确认的建议显示在对应核查项的说明中，核对后可选「更多 → 采纳核查建议」。需要撤销整批修改时，选「更多工具 → 撤销上次外部核查修改」。
- 支持大批量任务自动分片、心跳日志与稳健的 CLI JSON 提取；应用决策时强制校验身份与冲突，并支持一键撤销。

---

### 6. 架构重构与稳定性加固

- **分层解耦**：
  - 新增应用服务层 `app/application/`（`ProjectService`、`ReviewService`、`SubtitleEditService`）与无界面依赖的纯执行管线 `PipelineRunner`。
  - 抽离 `SubtitleTableModel`、`RetranslateRowsThread`、`PromptDialog`、`AuditionController`、`ReviewDialogCoordinator`，大幅瘦身视图层。
- **卡顿与并发隐患修复**：
  - 修复重听/漏句复查期间的 UI 假死、日志锁竞争风暴与大字幕表格频繁重绘问题。
  - 修复启动器单实例互斥（`app/single_instance.py`）与退出时受跟踪子进程精确回收（`app/core/utils/cancellation.py`）。
- **测试隔离与回归防护**：
  - 支持环境变量 `VIDEOCAPTIONER_DATA_ROOT` 将配置、缓存与工作目录重定向至临时目录，测试完全不污染本机 `AppData/` 与 `work-dir/`。
  - 配套覆盖 ASR、防幻觉、重听策略、翻译状态机、Agent 安全与 UI 流程的自动化单测套件（590+ 用例）。

---

### 7. 清理失效服务、远程更新与历史冗余

- **移除不可用或已停服的外部接口**：
  - 删除原「官方 API」与「软件公益模型」LLM 入口。
  - 删除已失效的「快手 ASR」识别接口与「微软免密翻译（Bing）」。
  - 移除已失效且返回异常广告内容的公共默认地址 `https://api.deeplx.org/translate`（仍保留自建 DeepLx 接口配置）。
  - 旧配置文件中若仍残留已删除的服务枚举值，启动时自动回退到可用默认项，不影响打开与使用。
- **移除远程版本更新与公告检查**：
  - 删除 `version_manager_thread.py`、`checkUpdateAtStartUp` 配置项及主窗口更新/公告弹窗逻辑，程序启动不再主动外联拉取远程版本信息或公告。
- **移除原作者署名与捐助界面**：
  - 删除 `DonateDialog` 及收款二维码图片资源，清理主窗口标题、首页底栏、启动器与多语言 `.ts` 文件中的原作者标识。

---

## 当前支持的服务与引擎

| 类别 | 当前可用选项 |
| --- | --- |
| **语音识别（ASR）** | Faster-Whisper（推荐，支持 XXL r245.4 本地 GPU/CPU）、WhisperCpp、Whisper API、J 接口、B 接口 |
| **大语言模型（LLM）** | OpenAI（及所有 OpenAI 兼容中转/接口）、SiliconCloud、DeepSeek、Gemini、ChatGLM、Ollama、LM Studio |
| **字幕翻译** | LLM 大模型翻译（默认）、DeepLx 翻译（需自建或填有效端点）、谷歌翻译 |

---

## 目录结构速览

```text
app/
├── application/              # 应用服务层（ProjectService / ReviewService / SubtitleEditService）
├── common/                   # QConfig 配置与事件总线
├── components/               # 通用组件、重听弹窗、表格模型、试听控制器、弹窗协调器
├── core/
│   ├── bk_asr/               # ASR 引擎、证据轨、防幻觉过滤、漏句核验、局部重听与成簇分组
│   ├── storage/              # SQLite 缓存与 ASREvidenceCache 持久化
│   ├── subtitle_processor/   # Translation Core v2.2、状态机、PipelineRunner、agent_review 包
│   └── utils/                # 原子读写、进程取消、视频与音频处理工具
├── thread/                   # 后台工作线程（转录、翻译、审校、重听、批量处理、视频合成）
└── view/                     # 6 步主流程页面、批量处理、字幕样式、设置页
docs/                         # 架构规划、性能基准与问题排查记录
scripts/                      # 离线评测、基准测试与重听质量统计脚本
tests/                        # 590+ 项自动化单元与集成测试
```

---

## 运行与测试

### 启动程序

直接运行打包启动器 `VideoCaptioner.exe`，或使用内置 Python 运行时启动：

```powershell
.\runtime\python.exe _pystand_static.int
```

### 运行全量单元测试

测试会自动隔离到临时数据目录，不会修改本地 `AppData/` 或 `work-dir/`：

```powershell
.\runtime\python.exe -m unittest discover -t . -s tests -p "test_*.py" -q
```

### 生成重听质量复盘报告

```powershell
.\runtime\python.exe scripts\report_relisten_quality.py
```
