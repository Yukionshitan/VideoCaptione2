# VideoCaptioner 架构审计报告

> 审计对象：`d:\VideoCaptioner` 当前工作区，即 `HEAD 584148b` 加未提交改动（76 个已修改文件、6 个未跟踪文件，忽略行尾差异后约 +7.6k / −1.1k 行）。
> 审计日期：2026-12-01
> 性质：只读分析，未修改任何业务代码。本文件是本次审计写入仓库的唯一文件。
> 读者：负责复核与实施的编程 Agent。

## 0. 使用说明

### 0.1 编号、分类与优先级

| 前缀 | 领域 |
|---|---|
| `ASR-` | ASR Core v2：`app/core/bk_asr/**`、转录线程、ASR 缓存 |
| `TRN-` | Translation Core：`app/core/subtitle_processor/**`、字幕线程、Agent 裁判 |
| `UIA-` | UI 与应用层：`app/view/**`、`app/components/**`、`app/application/**`、`SubtitleWorkspace` |
| `CON-` | 并发、持久化、异常恢复、启动与退出、安全 |
| `TST-` | 测试体系与仓库卫生 |
| `ARC-` | 跨模块架构问题（主审新增或合并） |

分类：
- **已确认缺陷**：已用脚本或测试复现，或代码路径无歧义且给出了具体触发条件。
- **潜在风险**：在说明的条件下可能出错但未实际演示；或缺口已确认、危害尚未发生。
- **设计偏好**：可维护性与架构判断，属于主观取舍。每条都写明它现在造成的具体代价。

优先级：
- **P0**：安全问题、数据丢失或损坏、主流程崩溃。任何重构之前先修。
- **P1**：常见路径上的错误行为，或阻碍安全重构。
- **P2**：边界条件缺陷，或有持续成本的技术债。
- **P3**：次要问题。

### 0.2 行号与证据

- 行号取自审计时的工作区（编辑器行号，含空行）。文件尚未提交且会继续变动，实施前请用函数名或代码片段重新定位。
- "复现"指向仓库外的脚本 `C:\Users\12733\AppData\Local\Temp\vc_audit\<A–E>\repro_*.py`。这些脚本使用独立的 `VIDEOCAPTIONER_DATA_ROOT`，不联网，ASR、LLM 与网络请求均为替身。它们不在版本控制中，可能被系统清理，实施时建议改写为回归测试。
- 附录 A 列出主审独立复核过的结论；附录 B 是复现脚本索引。
- 标注"HEAD 已存在"的问题不是本次未提交改动引入的；标注"工作区新增"的问题来自未提交改动。

### 0.3 实施守则（硬性）

1. 先完成 §9 阶段 0（安全网与仓库卫生），再修改任何结构性代码。
2. 行尾规范化（TST-10）必须是单独提交，不与逻辑修改混在一起。
3. 当旧的 `mock.patch` 目标仍是某段逻辑唯一的测试覆盖时，不要移动这段代码（TST-07）。先在注入点上补契约测试。
4. 持久化格式（项目状态 JSON、证据侧车、草稿、`cache.db`、`last_session.json`、`recent_tasks.json`）只能新增可选字段。任何改变 `project_id`、缓存 key 或行结构的修改，必须同时提供迁移代码和旧格式 fixture 测试（TST-04、TST-06）。
5. 不要删除或改写用户数据目录（`AppData/`、`work-dir/`、`%LOCALAPPDATA%\VideoCaptioner`）。需要清理时先征得用户同意。
6. 测试与复现不得访问真实网络服务。
7. 每个缺陷修复先写一个会失败的测试，再改代码。各条目的"前置测试"给出最低要求。
8. 涉及 §0.4 决策项的条目，先由负责人确认产品语义再实施。
9. 提交、分支与推送由负责人决定，Agent 不要自行提交本次审计涉及的未提交改动。

### 0.4 需要负责人先做的决策

| 编号 | 问题 | 相关条目 |
|---|---|---|
| D1 | 本分支是否保留上游的版本检查、公告与远程强制更新通道？ | CON-01 |
| D2 | 是否保留上游云端 ASR（B 接口、J 接口）与公益 LLM？默认值改为什么？ | UIA-10、ASR-15 |
| D3 | 独立转录（第 2 步直接开始、批量"仅转录"）输出到 work-dir，还是继续写到媒体旁但禁止覆盖？ | ASR-01 |
| D4 | Qwen 交叉核验能否直接决定删除字幕，还是先只作为 Shadow 证据？ | ASR-02 |
| D5 | 重新运行翻译或校正时，"用户编辑过但未冻结"的行是覆盖、跳过还是先询问？ | TRN-03 |
| D6 | Agent 裁判的 `high` 结论能否自动执行 `delete`/`replace`？「人工试听存疑」的用户编辑行是否允许 Agent 修改？ | TRN-08 |
| D7 | 字幕文件（SRT/ASS）是否继续作为行数据的权威来源之一？ | ARC-01 |

## 1. 结论摘要

**总体判断**：数据安全方面的几项基础设施做得扎实，包括原子写、`state_revision` 乐观并发、子进程整树取消和严格的身份恢复。但架构没有收敛。设计文档描述的目标架构（单向 ASR 流水线、冻结的翻译核心、Shadow 优先、Benchmark 门禁）与实际实现有多处偏差。现有测试在本机全部通过，但还不能作为大规模重构的安全网。

1. **ASR Core v2**：三层证据轨（不可变原始层、派生验证层、字幕投影层）作为数据模型是合理的，词级血缘与 `timing_origin` 门禁在证据消费者中执行一致。处理侧没有形成文档约束 4 所述的单一 Detector → Verifier → Decision 流水线，而是四条并行管线，共用复制出来的基础函数，常量已经分叉（ASR-03）。工作区新增的 Qwen 交叉核验直接决定生产字幕的删除，绕过了 Shadow 与 Benchmark 门禁（ASR-02）。生产中的 Shadow 核验只有检测器，结果也不持久化（ASR-04）。
2. **Translation Core**：文档标为"冻结"的 v2.2 核心仍有 P1/P2 正确性缺陷。校正阶段会清空"不可变"的 `original_asr_text` 和血缘字段（TRN-01）；开启分句后，每次重跑都会更换全部 `segment_id`（TRN-06）。冻结没有契约测试支撑的代码，等于冻结了未经验证的行为。建议改为"冻结契约"：用 golden 测试固定持久化格式、LLM 协议和缓存 key，再修缺陷。
3. **耦合与数据流**：ASR 核心与翻译核心互相依赖，形成包级依赖环。core 层依赖 PyQt5 与 GUI 配置：导入 `pipeline_runner` 会加载 7 个 PyQt5 模块、97 个 qfluentwidgets 模块，并读取用户的 `settings.json`（ARC-02）。同一行字幕数据有四份存储、三套字段命名，靠 41 处手工逐字段构造互相转换，这是多起字段丢失缺陷的共同根源（ARC-01）。
4. **UI 与业务分离**：`SubtitleReviewInterface` 一个类 4,211 行、180 个方法，其中约 1,560 行是领域规则。三个字幕页面之间有 24 对重复方法，部分已经分叉（UIA-11、UIA-14）。应用服务层存在，但被大量绕过，而且由 core 层的 `SubtitleWorkspace` 构造（ARC-02）。
5. **缓存、恢复与并发**：基础机制可靠，但有具体漏洞。一次项目保存由多次独立写入组成，状态写入失败后该项目无法再保存（CON-04）；`settings.json` 非原子写入（CON-05）；一个很长的 `Retry-After` 会让同一端点的所有任务卡到重启（CON-06）；J 接口网络错误抛出 `SystemExit`，任务卡死，进程内后续所有线程池提交都会失败（CON-02）。
6. **安全**：启动时无条件访问上游服务器，服务器可下发 Python 代码由 `exec()` 执行，也可强制关闭程序；`checkUpdateAtStartUp` 配置项从未被读取（CON-01，P0）。转录引擎下载关闭了 TLS 证书校验、不校验哈希，下载后立即执行（CON-03）。
7. **测试体系**：本机全量 529 个测试 99.9 秒全部通过。但测试隔离基础设施本身未提交（TST-01）；在干净副本中至少有 26 个错误/失败，另有 1 个测试永久挂起（TST-02）；37% 的测试依赖私有成员（TST-07）；没有持久化格式 fixture、字幕格式 golden 文件和缓存 key 固定测试（TST-04/05/06）。结论：**不足以保障后续重构**，需要先完成 §9 的阶段 0 与阶段 3。

### 1.1 最高风险前十

| # | 编号 | 优先级 | 分类 | 问题 |
|---|---|---|---|---|
| 1 | CON-01 | P0 | 已确认 | 启动时的版本检查可执行服务器下发的代码、可远程关闭程序，用户无法关闭此功能 |
| 2 | ASR-01 | P0 | 已确认 | 独立转录静默覆盖媒体旁的 `{stem}.srt`，而该路径正是工作流发布最终字幕的位置 |
| 3 | TST-01 | P0 | 已确认 | 测试隔离、启动器依赖的模块与约 7.6k 行改动只存在于未提交工作区 |
| 4 | UIA-01 | P1 | 已确认 | 打开的单元格编辑器在后台切换项目后提交到下一个项目，并把该行冻结 |
| 5 | UIA-02 | P1 | 已确认 | 各入口的忙碌检查不一致；后台转录完成会替换用户正在编辑的项目并自动开始 LLM 翻译 |
| 6 | TRN-01 | P1 | 已确认 | 字幕校正阶段清空 `original_asr_text`、`row_version`、`timing_origin`、`source_word_ids` |
| 7 | ASR-02 | P1 | 已确认 | Qwen 读音在生产过滤器中直接决定日语字幕删除，未经 Shadow 与 Benchmark |
| 8 | CON-03 | P1 | 已确认 | 引擎下载关闭证书校验、无哈希校验，下载后直接执行 |
| 9 | UIA-10 | P1 | 已确认 | 默认配置把音频与字幕文本发往上游第三方服务；翻译器为 Bing 时"中文对比"也走公益 LLM |
| 10 | CON-02 | P1 | 已确认 | J 接口网络错误抛出 `SystemExit`：任务卡死，进程内后续线程池提交全部失败 |

决定重构顺序的结构性根因（不计入前十）：ARC-01（行数据多源多 schema）、ARC-02（分层与依赖环）、ASR-03（四条并行核验管线）、UIA-11（业务规则在视图中）、TST-07（测试绑定私有实现）。

### 1.2 数量统计

| 分类 | P0 | P1 | P2 | P3 | 合计 |
|---|---|---|---|---|---|
| 已确认缺陷 | 3 | 8 | 20 | 12 | 43 |
| 潜在风险 | 0 | 5 | 6 | 5 | 16 |
| 设计偏好 | 0 | 4 | 8 | 4 | 16 |
| 合计 | 3 | 17 | 34 | 21 | 75 |

## 2. 审计方法与范围

- 分五个切片并行审计（ASR Core、Translation Core、UI/应用层、并发与恢复、测试体系）。主审合并去重，并独立复核了全部 P0/P1 与部分 P2 结论（附录 A）。
- 静态分析：用 AST 解析 129 个 `app` 模块（58,312 行），统计依赖环、类与函数规模、私有成员访问和 `mock.patch` 目标。
- 动态验证：约 50 个离线复现脚本，全部使用临时数据根，ASR、LLM 与网络均为替身。
- 全量测试：`runtime\python.exe -X utf8 -m unittest discover -s tests -t .`，529 个测试，99.9 秒，全部通过（本机）。
- 干净副本模拟：只复制已跟踪文件与未被忽略的未跟踪文件后运行部分测试模块，结果见 TST-02。
- 未覆盖：真实媒体上的识别准确率；幻觉启发式与 DP 代价函数的标定；真实 XXL 可执行文件的控制台编码；GUI 交互时序；`json_repair.py`（第三方库的内置副本）逐行审阅；PyStand 启动器二进制。

## 3. 现状架构

### 3.1 分层与规模

| 包 | 行数 | 内容 |
|---|---|---|
| `app/view` | 13,825 | 6 步工作流页面、批量页、设置页 |
| `app/core/bk_asr` | 13,217 | ASR 引擎、幻觉过滤、证据轨、核验、分句 |
| `app/core/subtitle_processor` | 12,495 | 分句、校正、翻译、状态持久化、审校辅助、Agent 裁判 |
| `app/components` | 9,224 | 表格模型、对话框、设置控件 |
| `app/thread` | 2,701 | QThread 工作线程 |
| `app/core/utils` | 1,938 | 取消、日志、ffmpeg、json_repair |
| `app/core`（根） | 1,773 | `entities`、`task_factory`、`subtitle_workspace`、`subtitle_media` |
| `app/application` | 1,700 | `ProjectService`、`ReviewService`、`SubtitleEditService` |
| `app/core/storage` | 817 | SQLite 缓存 |
| 其他 | 622 | `config`、`single_instance`、`qt_runtime`、`common/*` |

| 规模热点 | 规模 |
|---|---|
| `SubtitleReviewInterface`（`view/subtitle_review_interface.py:185`） | 4,211 行，180 个方法 |
| `SubtitleInterface`（`view/subtitle_interface.py:143`） | 2,363 行，139 个方法 |
| `ASRReviewInterface`（`view/asr_review_interface.py:150`） | 1,078 行，52 个方法 |
| `OpenAITranslator`（`subtitle_processor/translate.py:633`） | 1,065 行 |
| `SubtitlePipelineRunner.run`（`subtitle_processor/pipeline_runner.py:164`） | 单个函数 445 行 |
| `OpenAITranslator._translate_chunk`（`translate.py:1016`） | 427 行 |
| `build_review_queue`（`subtitle_processor/review_assistant.py:295`） | 392 行 |
| 超过 100 行 / 超过 200 行的函数 | 74 个 / 14 个 |

### 3.2 主流程数据流（实际实现）

```text
1 创建任务  TaskCreationInterface ─finished→ HomeInterface.switch_to_transcription
            TaskFactory.create_transcribe_task（此时读取 cfg）
2 语音转录  TranscriptThread：video2audio(ffmpeg) → transcribe() → BaseASR.run
              缓存命中：asr_cache 文本 + asr_evidence_cache 证据（key、音频哈希、配置哈希一致才复用）
              未命中：FasterWhisperASR._run：XXL 子进程 → hallucination_filter（Whisper 重听；
                      日语且装有 Qwen 时 Qwen 交叉核验）→ JapaneseSegmentRefiner（仅 legacy）
                      → build_from_faster_whisper（三层证据）
            → segmentation_router：legacy 投影 | dp_experimental（失败回退 legacy）
            → 同一 QLockFile 事务：写 raw.srt、写 asr_evidence.{pid}.json、重存 ProjectTranslationState
3 ASR 核查  enter_from_transcription：load_subtitle_project → load_or_run_shadow_verifier（GUI 线程同步，
            仅检测器）→ smart/pro：auto_fix_timing_anomalies 并保存 → fast/smart：自动进入第 4 步
4 字幕翻译  SubtitleThread → SubtitlePipelineRunner.run：载入状态、prepare_language → 重复字幕清理
            → [split] → [optimize，LLM 翻译时跳过] → [translate：分块 → 结构化输出 → L1 校验 → 补丁请求
            → 单行回退 → cast 校验 → L2 风险 → 段缓存] → 单事务保存（字幕 + 状态 + 证据 segment_id 绑定）
5 字幕审校  SubtitleReviewInterface + ReviewService / SubtitleEditService / ProjectService：重译、重听、
            Gap 复查、Shadow 诊断、Agent 裁判（外部 CLI）→ AsyncWriteGuard 回写 → 900 ms 草稿 / 保存 / 发布
6 视频合成  VideoSynthesisThread → ffmpeg（输出目录下的临时目录 + 原子替换）
批量        BatchProcessThread 对象位于 GUI 线程，run() 为 100 ms 轮询；复用 2/4/6 的线程类；
            待审项经 MainWindow 交给第 5 步，确认后经信号回到批量合成
```

### 3.3 持久化存储

| 存储 | 位置 | 写入方式 | 一致性保护 |
|---|---|---|---|
| 字幕 `.srt`/`.ass` | 用户目录或 work-dir | 临时文件 + fsync + `os.replace` | 经 `saving()` 写入时位于项目锁内 |
| `.txt`/`.json`/`.vtt` 导出 | 用户路径 | 直接 `open("w")` | 无 |
| 项目状态 `translation_state.{pid}.json` | work-dir 或 `AppData/cache/translation_states` | `atomic_write_json`（含 `.bak` 轮换） | `QLockFile`（等待 1 秒，关闭按时间判定过期）+ `state_revision` |
| ASR 证据侧车、Gap 记录 | 项目目录、字幕旁 | `atomic_write_json` | 在状态锁内 |
| 审校草稿 | `<状态目录>/review_drafts/` | `atomic_write_json` | key 为状态名 + revision + 源文件与 Gap 文件时间戳 |
| `cache.db`（SQLite，WAL） | `AppData/cache` | SQLAlchemy，每个管理器一个 engine | busy_timeout 15 秒；没有淘汰 |
| `settings.json` | `AppData` | qfluentwidgets `open("w")` + `json.dump`，每次 `cfg.set` 立即写 | 无 |
| `last_session.json`、`recent_tasks.json` | `AppData` | `Path.write_text` | 无 |
| `subtitle-media.ini`、`translation-projects.ini` | `AppData` | QSettings | Qt 管理；从不清理 |
| 幻觉审计报告与证据侧车 | `AppData/logs/hallucination` | JSON（indent=2） | 两类文件混放（ASR-07） |

同一行字幕同时存在于字幕文件、项目状态记录、审校草稿（直接序列化 `model._data`）和证据投影 `cues[]` 中，见 ARC-01。

### 3.4 线程与取消模型

- GUI 线程拥有全部控件、`SubtitleWorkspace`、表格模型、`ProjectService` 的加载与保存、草稿写入、`cfg.set`，以及批量任务的阶段切换回调。
- 工作线程：`CancellableThread` 子类（转录、字幕、合成、重译、5 个审校线程、Gap 复查）；普通 QThread（视频信息、下载、解压、样式预览、版本检查）。
- 每个分句器、校正器、翻译器实例各有一个 `ThreadPoolExecutor`，回调经 Qt 信号回到 GUI 线程。
- 取消令牌存放在 `threading.local` 中，只对所属 QThread 有效。线程池里的翻译器靠另一套停止机制（`is_running`、`_stop_event`、`executor.shutdown(cancel_futures=True)`）（CON-12）。
- 经 `start_process`/`run_process` 启动的子进程（ffmpeg、XXL、Qwen worker、Agent CLI）在取消时整树终止；退出时 `atexit` 注册的 `MainWindow.stop()` 杀掉全部子进程（CON-09）。

### 3.5 依赖环（主审 AST 分析）

| 包级环（模块顶层导入） | 证据 |
|---|---|
| `core.bk_asr` ⇄ `core.subtitle_processor` | `asr_evidence`、`asr_verifier`、`acoustic_alignment_refiner` 导入 `translation_state`；`agent_review.applier/models/packer` 导入 `asr_data`、`gap_review`、`row_retranscriber` |
| `common` ⇄ `core` | `common.config` 导入 `core.entities`；`core.task_factory` 导入 `common.config` |
| `core` ⇄ `core.subtitle_processor` | `subtitle_workspace` 导入 `segment_identity`；`pipeline_runner` 导入 `task_factory`、`subtitle_media` |
| `core` ⇄ `core.bk_asr` | `subtitle_workspace` 导入 `asr_data`；`bk_asr.base` 等导入 `core.entities` |
| `core.utils` ⇄ `core.subtitle_processor` | `utils.test_opanai` 导入 `rate_limit` |

计入函数内的延迟导入后，还有 4 个模块级强连通分量。最大的含 6 个模块：`asr_data`、`gap_review`、`gap_verifier`、`segment_identity`、`translation_state`、`task_factory`。另一个由三个 `application` 服务与 `core.subtitle_workspace` 组成（core 构造 application 服务）。

## 4. 分主题评估

### 4.1 ASR Core v2

做得好的部分：
- `ASREvidenceTrack` 的三层划分、`{run}:w:{index:06d}` 词 ID 和冻结的原始层数据类，方向正确。
- 所有读取证据轨词级时间的消费者都调用了 `is_reliable_word_timing` 门禁（asr_diagnostics、asr_verifier、dp_segmenter、acoustic_alignment_refiner、segmentation_router）。
- 缓存复用要求 `audio_sha256`、`config_hash`、`cache_key` 与投影一致；旧缓存降级为 `unknown_timestamp` 并标记 `legacy_cache_degraded`。
- XXL 子进程的取消、OOM 重试和清理可靠。FasterWhisper 的缓存 key 覆盖命令行、程序指纹、过滤设置与版本、短语表指纹。

不合理或未完成的部分：
- **没有统一的核验流水线**。ASR 内幻觉过滤、Gap 复查、单行重听、Shadow 核验四条管线各自实现 VAD、能量指标、增益、切片、XXL JSON 解析和读音相似度，常量已不一致。例如同一段安静音频在 Gap 复查中最多放大 4 倍，在 Shadow 中最多放大 6 倍（ASR-03）。约束 6 要求把 `gap_verifier` 演进为三段式结构，实际做法是在旁边新增 `asr_verifier`。
- **生产决策路径绕过了门禁**（ASR-02）。本应记录证据的 Shadow 核验在生产中只运行检测器，`missing_speech` 从不检查，报告从不保存（ASR-04）。
- **ASR 引擎层依赖翻译状态与 Qt**：导入 `bk_asr.base` 会加载 `translation_state`（主审复核）。`ASRData`（1,077 行）同时负责解析、序列化、布局渲染、词级切分、翻译依据计算和侧车缓存（ARC-01、ARC-02）。
- **证据重复存储**：同一词流存于数据库行、审计目录侧车、项目侧车及其 `.bak`。2 万词的侧车约 7 MB（indent=2），且从不清理（ASR-07、CON-13）。
- **实验代码没有边界**：`acoustic_alignment_refiner.py`（1,368 行）在 `app/` 中没有导入方；DP 后端的 `protected_ids` 在生产调用中从未传入（ASR-10、ARC-05）。

结论：保留证据轨数据模型。先收敛基础函数（音频切片、VAD、XXL 词解析、读音比较），再按约束 4/6 组装单一流水线。在此之前不应在生产路径上继续增加判定规则。

### 4.2 Translation Core

做得好的部分：
- 状态写入使用临时文件、fsync、`.bak` 与 `os.replace`；`QLockFile` 事务内重新读取并比较 `state_revision`，并发保存得到 `StateConflictError`，不会丢失更新。
- 段缓存 key 覆盖提示词哈希、背景、风格、已验证术语、显式角色对、目标语言、服务、模型、温度、反思模式和窗口文本。
- LLM 协议有结构化输出协商、L1 行校验、截断时二分；回退路径已有取消检查（`docs/code-recheck-followup.md` 第 3 项已修复）。
- 身份恢复遇到一对多、多对一的歧义时一律不继承冻结状态。

不合理或未完成的部分：
- **行数据模型**：`ASRDataSeg` 有 22 个字段，混合 ASR、翻译、审校与血缘信息，没有复制方法。各阶段手工逐字段构造新对象，漏一个字段就静默丢一份数据（TRN-01、ARC-01）。
- **身份不稳定**：开启分句后每次重跑都对全部未保护行重新切分并分配新 ID，审校状态丢失，状态文件留下孤立记录（TRN-06）。字幕文件不带 ID，每次加载都靠时间轴与文本哈希重新匹配。
- **保护语义不一致**：`pipeline_runner` 计算了 `protected_ids`（冻结行与用户编辑行），但只用于重复清理和分句边界，没有传给翻译器与校正器（TRN-03）。存在冻结行时"全部失败"保护失效（TRN-02）。旧项目里没有语种标记的冻结行会被解冻重译（TRN-04）。
- **知识注入**：约束 10 要求的 `knowledge_injected`/`injected_entry_ids` 在代码中不存在。角色预设改写跳过 L2 审查，并写入跨项目共享的段缓存，预设修改后缓存不失效（TRN-05）。
- **编排集中**：`run` 445 行、`_translate_chunk` 427 行，阶段的失败、清理与取消语义只能整体推理（ARC-04、TRN-12）。
- **"纯 Python 运行器"并不纯**：见 ARC-02。LLM 管道在 6 处重复，有 4 种响应解析协议、5 种缓存 key 方案（TRN-13）；异步写回有 3 套守卫规则，约束 7 的三重校验只有测试在调用（TRN-09）。

结论：把 v2.2 的"代码冻结"改为"契约冻结"。先用 golden 测试固定状态文件格式、`project_id` 计算、段缓存 key 和 LLM 请求/响应协议（TST-04、TST-06），再修 TRN-01/02/04/06，然后引入带复制语义的行记录类型。

### 4.3 模块耦合、职责边界与数据流

- **core 依赖 GUI**：`translation_state`（QLockFile、QSettings）、`subtitle_media`（QSettings）、`subtitle_workspace`（QObject）、`task_factory`（模块级导入 `cfg`）。`app/common/config.py:372` 在导入时执行 `qconfig.load(SETTINGS_PATH, cfg)`，任何导入 `task_factory` 的模块都会读取用户设置文件。测试隔离因此依赖"首次导入 app 之前先设置环境变量"这一顺序约定（ARC-02、TST-01）。
- **应用层反向依赖视图**：`application/project_service.py:423`、`:512` 从 `app.view.task_creation_interface` 导入 `_load_recent_tasks`；最近任务与上次会话的持久化写在视图模块中（ARC-02）。
- **core 构造应用服务**：`SubtitleWorkspace.edit_service/project_service/review_service` 懒加载 `app.application.*`，形成 core ⇄ application 环（ARC-02）。
- **配置读取时机不统一**：`TaskFactory` 在创建每个阶段的任务时读取 `cfg`，下游决策（是否暂停审校、保存目标、批量合成配置）却读取实时 `cfg`；合成页的单次任务控件直接写全局设置（UIA-07）。`TaskFactory.create_*_task(...).subtitle_config` 被当作配置解析器在 9 处调用（UIA-11）。
- **跨对象私有访问**：视图与组件有 80 处直接访问 `model._data`；`MainWindow` 读取 `batch_thread.current_tasks` 并调用审校页的 `_refresh_confirm_action_text()`（ARC-02）。

### 4.4 重复逻辑、废弃代码与历史兼容负担

- **重复**：ASR 基础函数有 3–7 份（ASR-03）；三个字幕页面有 24 对相似方法，约 378 行（UIA-14）；LLM 调用管道 6 份（TRN-13）；Shadow 核验有 4 个入口、2 种线程模型（UIA-14）。
- **废弃代码**：`summarization.py`；`kuaishou.py`（仍被导入）；`SubtitleInterface.show_video_player` 及其唯一使用的 `MyVideoWidget` 和 6 个 `signalBus.video_*` 信号；只有测试开启的 L3 复核；未使用的提示词常量；`subtitle_interface.py` 的 56 个 app 导入中 39 个未使用（ARC-05）。
- **为测试保留的生产垫片**：`agent_reviewer.py` 自述用于"保持现有调用方与 mock patch 目标的兼容"；`asr_data._srt_layout_cache_path` 为让 `patch("app.config.CACHE_PATH")` 生效而延迟导入（TST-07）。
- **历史兼容**：`app/` 中有 111 处 legacy/向后兼容相关代码，集中在 `segmentation_router`（30）、`asr_evidence`（14）、`task_factory`（11，含旧 work-dir 重连）、`translation_state`（9，工作区新增 `_legacy_reviewed_output`、`_restore_srt_orientation`）。媒体指纹 v1 永久保留用于 `project_id`。这些兼容路径本身合理，但没有任何旧格式 fixture 测试固定它们（TST-04），重构时可能悄悄失效。
- **上游遗留**：版本检查与远程代码执行（CON-01）、B/J 云端 ASR（ASR-15）、公益 LLM（UIA-10）。

### 4.5 UI 与业务逻辑分离

- `subtitle_review_interface.py` 约 1,558 行属于领域规则：Agent 编排与校验 350、重听与多轮候选 418、对比/Gap/Shadow 223、保存/发布/确认 213、队列组成 144、行状态规则 143、重译 67。`subtitle_interface.py` 约 560 行，`asr_review_interface.py` 约 342 行（UIA-11）。
- 同一规则在不同页面已经分叉：ASR 页拒绝对冻结行采纳候选，审校页不检查冻结状态；"带未翻译行继续"只在审校页实现，批量流程会拒绝这个决定（UIA-11、UIA-05）。
- 脏标记由 10 个模块的 34 处代码写入，任何 `dataChanged` 都被当作用户编辑（UIA-04、UIA-13）。
- 两个工作线程类定义在对话框模块里（`RowRetranscribeThread`、`GapReviewThread`）。
- 退出时的保存决策写在 `MainWindow` 中，并为测试替身做了 `isinstance(self, QWidget)` 分支（UIA-16）。

### 4.6 缓存一致性、异常恢复与并发安全

- **可靠的部分**：原子写与 `.bak` 回退；`state_revision` 乐观并发；`AsyncWriteGuard`；子进程整树终止；SQLite WAL 与 busy_timeout；草稿 key 包含状态修订号与文件时间戳。
- **缓存一致性**：WhisperAPI 对中文永不命中缓存（ASR-05）；角色预设导致跨项目陈旧命中（TRN-05）；Google/Bing/DeepLX 在 `use_cache=False` 时仍写缓存，写缓存失败会让成功的翻译变成失败行（TRN-14）；缓存与链接表从不淘汰（CON-13）；审计目录混入证据侧车（ASR-07）。
- **异常恢复**：由多次独立写入组成的"原子保存"（CON-04）；`settings.json` 截断（CON-05）；退出时选择的"保存草稿"被 `aboutToQuit` 覆盖（CON-08）；空锁文件永不恢复，损坏且无 `.bak` 的状态被当作空状态（CON-11）；只在最终提交时检测冲突，整次结果被丢弃（TRN-15）；分句临时文件在失败时泄漏（TRN-12）。
- **并发**：`SystemExit`（CON-02）；`Retry-After` 无上限（CON-06）；首页与批量页可同时处理同一媒体并写相同路径（UIA-02）；取消令牌不跨线程（CON-12）。

### 4.7 测试体系能否保障重构

结论：**不能**。按影响排序：
1. 隔离基础设施未提交（TST-01）。
2. 只能在作者机器上运行（TST-02、TST-03、TST-11）。
3. 持久化格式、字幕格式、缓存 key 都没有被固定（TST-04、TST-05、TST-06）。
4. 37% 的测试绑定私有实现，77% 的字符串 patch 指向被测模块内部的导入绑定（TST-07）。
5. 计划中的 UI/业务边界，即应用服务层，几乎没有直接契约测试（TST-08）。
6. 生产分句器没有行为测试，Benchmark 门禁不可执行（TST-09）。

可以保留并作为基础的部分：
- ASR 算法模块以公开 API 做行为测试：hallucination_filter 90%、asr_evidence 91%、asr_diagnostics 94%、gap_verifier 77%、dp_segmenter 77%（行覆盖，切片 E 用 `sys.settrace` 测得）。
- 取消与并发有 14 个测试，包括真实子进程树终止、锁冲突、过期异步写回。
- `tests/test_qwen_runner_and_pipeline.py:110-170` 已有基于 `PipelineDeps` 注入的无头流水线测试，可扩展为端到端测试。

### 4.8 设计约束（`docs/asr_core_v2_plan.md`）与实现对照

| 约束 | 状态 | 说明 |
|---|---|---|
| C1 冻结 Translation Core v2.2 | 偏离 | 工作区修改了 `translation_state.py`（+154 行）、`segment_identity.py`（身份恢复算法）、`translation_alignment.py`、`translate.py`；核心本身仍有 TRN-01/02/04/06 |
| C2 三层证据轨 | 部分 | 三层与词 ID 已实现；`vad_speech_spans` 恒为空（`asr_evidence.py:932`、`:1039`）；缺失 digest 时静默重建（ASR-11） |
| C3 证据缓存恢复与时间戳门禁 | 符合 | 门禁调用完整，旧缓存降级正确；WhisperAPI 的 key 问题见 ASR-05 |
| C4 单向执行顺序；Phase 0 不改 Qwen 采纳规则 | 偏离 | 没有单一流水线（ASR-03）；工作区新增 Qwen 删除判定（ASR-02） |
| C5 DP 软硬约束与标定 | 部分 | 文本保真检查经过归一化且可被跳过，生产不传 `protected_ids`（ASR-10）；标定门禁不可执行（TST-09） |
| C6 Shadow Mode 准入 | 部分 | 只有检测器，Stage 2 不运行，报告不保存（ASR-04）；Agent 可自动应用 verifier 项（TRN-08） |
| C7 三重联合校验 | 偏离 | `can_apply_async_row_update` 只被测试调用；生产的 `AsyncWriteGuard` 不检查 `user_edited` 与磁盘 `state_revision`（TRN-09）；Agent 对「存疑」用户编辑行放开保护（TRN-08） |
| C8 多语种历史与 `basis_status` | 部分 | 有语种标记的行符合；无标记的旧冻结行被解冻（TRN-04） |
| C9 三类哈希 | 基本符合 | v1 保留、v2 回填；开启 `preserve_source_audio` 时 `audio_sha256` 不是 16 kHz 识别流的哈希 |
| C10 知识库禁止循环自证 | 未实现 | 代码与测试中不存在 `knowledge_injected`/`injected_entry_ids`；角色预设改写跳过 L2（TRN-05） |

该文档目前不能作为实施依据，见 ARC-03。

## 5. 问题总表

按优先级排序；同一优先级内依次为已确认缺陷、潜在风险、设计偏好。路径省略前缀 `app/`。

| 编号 | P | 分类 | 标题 | 主要位置 |
|---|---|---|---|---|
| CON-01 | P0 | 已确认 | 版本检查可执行服务器下发代码、可远程关闭；开关从未读取 | `thread/version_manager_thread.py:49-131`、`view/main_window.py:52-53,139` |
| ASR-01 | P0 | 已确认 | 独立转录静默覆盖媒体旁的 `{stem}.srt` | `core/task_factory.py:140-142`、`thread/transcript_thread.py:157-161` |
| TST-01 | P0 | 已确认 | 测试隔离、启动器依赖与 7.6k 行改动未提交 | `tests/isolated_app_data.py`、`app/single_instance.py`（均未跟踪）、`_pystand_static.int:17` |
| UIA-01 | P1 | 已确认 | 编辑器在后台切换项目后提交到下一个项目并冻结该行 | `components/subtitle_table_model.py:592,749-753` |
| UIA-02 | P1 | 已确认 | 忙碌检查不一致；转录完成劫持当前会话并自动翻译 | `view/home_interface.py:195,256-472` |
| TRN-01 | P1 | 已确认 | 校正阶段清空 `original_asr_text` 等 5 个字段 | `core/subtitle_processor/optimize.py:513-537` |
| ASR-02 | P1 | 已确认 | Qwen 读音在生产过滤器中决定删除（工作区新增） | `core/bk_asr/faster_whisper.py:790-819`、`core/bk_asr/hallucination_filter.py:559-565` |
| CON-02 | P1 | 已确认 | J 接口抛 `SystemExit`：任务卡死、线程池全局失效 | `core/bk_asr/jianying.py:176-179`、`thread/cancellable_thread.py:25-29` |
| CON-03 | P1 | 已确认 | 引擎下载关闭证书校验、无哈希、下载后执行 | `thread/file_download_thread.py:48`、`components/FasterWhisperSettingWidget.py:186-200,484-491` |
| UIA-10 | P1 | 已确认 | 默认配置把音频与文本发往第三方；对比功能走公益 LLM | `common/config.py:77,124-127,133,151`、`core/subtitle_processor/review_assistant.py:881-886` |
| TST-02 | P1 | 已确认 | 测试只能在作者机器上运行：至少 26 个错误/失败、1 个挂起 | `tests/test_hallucination_filter.py:507`、`tests/test_video_synthesis.py:274`、`components/FasterWhisperSettingWidget.py:686-692` |
| TST-04 | P1 | 潜在风险 | 持久化格式测试自我引用，没有冻结 fixture | `tests/test_cross_module_invariants.py:543-564`、`application/project_service.py:153-208` |
| TST-05 | P1 | 潜在风险 | 没有字幕格式 golden 测试 | `core/bk_asr/asr_data.py:525-1013` |
| TST-06 | P1 | 潜在风险 | 缓存 key 测试只断言"不相等"，且经由私有 `_get_key` | `tests/test_faster_whisper.py:192-201`、`core/subtitle_processor/segment_cache.py:113-130` |
| TST-08 | P1 | 潜在风险 | 应用服务层缺少直接契约测试 | `application/*.py` |
| TST-09 | P1 | 潜在风险 | 生产分句器无行为测试；Benchmark 门禁不可执行 | `core/subtitle_processor/split.py`、`scripts/eval_baseline.py:831-846` |
| ARC-01 | P1 | 设计偏好 | 行数据四份存储、三套命名、41 处手工构造 | `core/bk_asr/asr_data.py:199-228`、`translation_state.py:686`、`project_service.py:154` |
| UIA-11 | P1 | 设计偏好 | 约 2,460 行领域规则写在视图中；服务层被绕过 | `view/subtitle_review_interface.py`、`view/subtitle_interface.py`、`view/asr_review_interface.py` |
| ASR-03 | P1 | 设计偏好 | 四条并行核验管线，基础函数复制且常量分叉 | `core/bk_asr/gap_review.py`、`gap_verifier.py`、`asr_verifier.py`、`row_retranscriber.py`、`faster_whisper.py` |
| TST-07 | P1 | 设计偏好 | 37% 测试依赖私有成员；生产代码为测试保留垫片 | `tests/**`、`core/subtitle_processor/agent_reviewer.py:3,101-109` |
| ASR-04 | P2 | 已确认 | Shadow 核验不检查漏句、不跑 Stage 2、不持久化 | `core/bk_asr/asr_evidence.py:932,1039`、`application/project_service.py:968-975` |
| ASR-05 | P2 | 已确认 | WhisperAPI 对中文永不命中缓存 | `core/bk_asr/whisper_api.py:74-76,103-107`、`core/bk_asr/base.py:175` |
| ASR-07 | P2 | 已确认 | 证据侧车混入幻觉审计目录，显示为假报告 | `core/bk_asr/faster_whisper.py:427-428`、`core/bk_asr/hallucination_audit.py:8,29` |
| TRN-02 | P2 | 已确认 | 存在冻结行时"全部失败"保护失效 | `core/subtitle_processor/pipeline_runner.py:147-156` |
| TRN-04 | P2 | 已确认 | 无语种标记的旧冻结行被解冻重译 | `core/subtitle_processor/translation_state.py:609-614,741-745` |
| TRN-05 | P2 | 已确认 | 角色预设改写跳过 L2 且不在缓存 key 中，跨项目陈旧命中 | `translate.py:1062-1063,1319-1352`、`segment_cache.py:113-128` |
| TRN-06 | P2 | 已确认 | 开启分句后每次重跑更换全部 `segment_id` | `core/subtitle_processor/pipeline_runner.py:196,276-290,351` |
| UIA-03 | P2 | 已确认 | 切换标签页清除 `editing_source_subtitle`，原文修改存进错误文件 | `view/home_interface.py:511-512`、`view/main_window.py:165-172` |
| UIA-04 | P2 | 已确认 | 任何 `dataChanged` 都标脏，失败运行后写入中间结果 | `view/subtitle_review_interface.py:1223-1226`、`view/subtitle_interface.py:838-840,1688-1691` |
| UIA-05 | P2 | 已确认 | 批量交接拒绝审校页已接受的决定 | `view/subtitle_review_interface.py:4225-4236`、`thread/batch_process_thread.py:539-546` |
| UIA-06 | P2 | 已确认 | 合并行丢失非首行的 Gap 关联，漏句重新出现 | `application/subtitle_edit_service.py:157-172` |
| UIA-07 | P2 | 已确认 | 阶段快照与实时 `cfg` 混用，中途改设置导致字幕不发布 | `core/task_factory.py:199-205`、`view/subtitle_interface.py:1434-1438` |
| CON-04 | P2 | 已确认 | 项目保存由多次写入组成；状态写失败后无法再保存 | `core/subtitle_processor/translation_state.py:807-821`、`application/project_service.py:750-772` |
| CON-06 | P2 | 已确认 | `Retry-After` 无上限，同端点任务卡到重启 | `core/subtitle_processor/rate_limit.py:221,304` |
| CON-07 | P2 | 已确认 | 启动器删除当前工作目录下的 `app*.pyd` | `_pystand_static.int:25-28` |
| TST-03 | P2 | 已确认 | 内置运行时无法 `-m unittest tests.x`，也无法 offscreen | `runtime/python311._pth`、`qt_runtime.py:9-15` |
| TST-10 | P2 | 已确认 | 没有 `.gitattributes`，diff 放大约 2.7 倍 | 仓库根 |
| TST-11 | P2 | 已确认 | 没有 CI、依赖清单与运行文档 | 仓库根 |
| TST-14 | P2 | 已确认 | 测试泄漏到真实 `%LOCALAPPDATA%`、写仓库 `_staging`、无网络守卫 | `tests/isolated_app_data.py`、`core/subtitle_processor/agent_review/packer.py:287` |
| ARC-03 | P2 | 已确认 | 设计约束文档与实现多处不一致 | `docs/asr_core_v2_plan.md` |
| TRN-03 | P2 | 潜在风险 | 重跑翻译/校正覆盖未冻结的用户编辑；`protected_ids` 未传给翻译器 | `pipeline_runner.py:233-241,450-475`、`translate.py:206-232` |
| TRN-07 | P2 | 潜在风险 | 单行回退没有预算，自动模式约 2.2 次请求/行 | `core/subtitle_processor/translate.py:1206-1269,1632-1645` |
| TRN-08 | P2 | 潜在风险 | Agent 自动执行高置信删除/替换；不可信文本直接进入 Agent | `agent_review/applier.py:133,205-206`、`agent_review/models.py:164-166` |
| TRN-10 | P2 | 潜在风险 | 字幕任务的输出路径可能等于输入路径 | `core/task_factory.py:207-230` |
| CON-05 | P2 | 潜在风险 | `settings.json` 截断写，崩溃后全部设置丢失 | qfluentwidgets `common/config.py:341-370` |
| TST-15 | P2 | 潜在风险 | 全局状态与计时断言造成顺序依赖和偶发失败 | `core/subtitle_processor/rate_limit.py:221`、`tests/test_freeze_and_performance_fixes.py:177,320` |
| ARC-02 | P2 | 设计偏好 | core 依赖 Qt 与 GUI 配置；ASR 与翻译核心互相依赖 | 见 §3.5 |
| ARC-04 | P2 | 设计偏好 | 核心编排集中在 400 行以上的函数中 | `pipeline_runner.py:164`、`translate.py:1016` |
| TRN-09 | P2 | 设计偏好 | 三套异步写回守卫规则不一致；三重校验只在测试中调用 | `translation_state.py:447-482`、`core/subtitle_workspace.py:438-489`、`agent_review/models.py:152-212` |
| TRN-13 | P2 | 设计偏好 | LLM 管道 6 处重复，4 种解析协议，5 种 key 方案 | `split.py:219-244`、`optimize.py:59-96`、`translate.py:683-733`、`review_assistant.py:888-963` |
| UIA-13 | P2 | 设计偏好 | `SubtitleWorkspace` 是所有权模糊的共享可变状态 | `core/subtitle_workspace.py` |
| UIA-14 | P2 | 设计偏好 | 三个字幕页面 24 对重复方法，部分已分叉 | `view/subtitle_interface.py`、`view/subtitle_review_interface.py`、`view/asr_review_interface.py` |
| TST-12 | P2 | 设计偏好 | 测试按修复轮次组织，场景与夹具重复 | `tests/**` |
| TST-13 | P2 | 设计偏好 | 断言绑定 UI 文案与控件内部 | `tests/**` |
| ASR-09 | P3 | 已确认 | DP 覆盖保护在整次 ASR 后才判断；`raw.srt` 不存在时跳过 | `thread/transcript_thread.py:153-160` |
| ASR-13 | P3 | 已确认 | "单字时间戳"设置无效；`TranscribeConfig` 类型与运行值不符 | `core/bk_asr/faster_whisper.py:170-174`、`core/entities.py:525-530` |
| ASR-14 | P3 | 已确认 | 日语单语两行字幕被误拆为原文 + 译文 | `core/bk_asr/asr_data.py:949-952` |
| TRN-12 | P3 | 已确认 | 流水线副作用：改全局环境变量、按运行扣配额、临时文件泄漏、提交后仍可取消 | `pipeline_runner.py:334-337,440,570-576`、`thread/subtitle_thread.py:92-110` |
| TRN-14 | P3 | 已确认 | MT 在 `use_cache=False` 时仍写缓存；写缓存失败使翻译失败 | `translate.py:1782,1903`、`core/storage/cache_manager.py:108-172` |
| UIA-08 | P3 | 已确认 | smart/fast 下时间轴修复保存失败，错误显示在隐藏页面上 | `view/asr_review_interface.py:586,631-638` |
| UIA-15 | P3 | 已确认 | 无效或未暴露的设置项、被忽略的工厂参数 | `common/config.py:188,343,361`、`core/task_factory.py:368-404` |
| CON-08 | P3 | 已确认 | 翻译中选择"保存草稿并退出"后草稿被中间结果覆盖 | `view/home_interface.py:331-341`、`view/main_window.py:35` |
| CON-09 | P3 | 已确认 | 退出时杀子进程遇到已退出的进程即中止，且不加区分 | `view/main_window.py:230-234` |
| CON-11 | P3 | 已确认 | 空锁文件永不恢复；损坏且无备份的状态被当作空状态 | `translation_state.py:257-265,809-811` |
| CON-13 | P3 | 已确认 | 缓存、链接表与草稿从不淘汰 | `core/storage/cache_manager.py:73-85,433-451` |
| TST-16 | P3 | 已确认 | `test_window_resize` 在 QApplication 创建后设置 HighDPI 属性 | `tests/test_window_resize.py:10-14,49-52` |
| ASR-10 | P3 | 潜在风险 | DP 硬约束弱于约束 5；生产不传 `protected_ids` | `core/bk_asr/dp_segmenter.py:517-520,983-990`、`core/bk_asr/base.py:119-126` |
| ASR-11 | P3 | 潜在风险 | 缺失 digest 时静默重建，加载时不校验 | `core/bk_asr/asr_evidence.py:231-238,473-483` |
| ASR-12 | P3 | 潜在风险 | FasterWhisper 缓存身份缺模型内容与运行环境；写缓存失败使转录失败 | `core/bk_asr/faster_whisper.py:1010-1021`、`core/storage/cache_manager.py:338-353` |
| TRN-15 | P3 | 潜在风险 | 只在最终提交时检测冲突，整次运行结果被丢弃 | `pipeline_runner.py:225-228`、`translation_state.py:812-814` |
| CON-10 | P3 | 潜在风险 | 退出中断留下临时文件；一条关闭路径可能无限等待 | `view/transcription_interface.py:728-731`、`thread/video_info_thread.py:41-48` |
| ARC-05 | P3 | 设计偏好 | 实验代码与废弃代码没有边界 | `core/bk_asr/acoustic_alignment_refiner.py`、`core/subtitle_processor/summarization.py` |
| CON-12 | P3 | 设计偏好 | 取消令牌是线程局部变量，不进入线程池 | `core/utils/cancellation.py:15,86-107` |
| UIA-16 | P3 | 设计偏好 | 退出保存决策写在 MainWindow，并为测试替身分支 | `view/main_window.py:165-218` |
| ASR-15 | P3 | 设计偏好 | 上游云端引擎仍接入且有遗留缺陷；KuaiShou 是死代码 | `core/bk_asr/bcut.py`、`jianying.py`、`kuaishou.py` |

合并关系：UIA-09 → CON-01；ASR-06 → CON-02；TRN-11、UIA-12、ASR-08 → ARC-02；UIA-17 与 TRN-13 的死代码部分 → ARC-05。

## 6. 已确认缺陷（详情）

### 6.1 P0

#### CON-01（合并 UIA-09）启动时的版本检查可执行服务器下发的代码并远程关闭程序，用户无法关闭
- 分类：已确认缺陷（代码路径无歧义；远程执行需要服务器返回匹配内容）。优先级 P0。置信度：高。领域：安全。
- 证据：
  - `view/main_window.py:52-53` 无条件启动检查；`common/config.py:361-362` 定义的 `checkUpdateAtStartUp` 在 `app/` 与启动器中没有任何读取，设置页也没有对应开关。
    ```python
    self.versionThread.started.connect(self.versionManager.performCheck)
    self.versionThread.start()
    ```
  - `thread/version_manager_thread.py:49-51` 请求 `https://vc.bkfeng.top/api/version`，请求头 `"tdid": f"394{uuid.getnode():013d}"`，可从中还原网卡 MAC 地址；同时上报精确版本号。
  - `version_manager_thread.py:127-131` 与 `:109`：
    ```python
    for version_info in self.history:
        if version_info["version"] == self.currentVersion.lower():
            if version_info["update_code"]:
                self.execute_update_code(version_info["update_code"])
    ...
    exec(update_code, update_namespace)
    ```
  - `main_window.py:136-139`：`force_update` 为真时 `self.close()`；`version_manager_thread.py:137` 在历史条目 `available: false` 时也设为强制更新。
- 推理：客户端上报了精确版本，服务器总能返回匹配的 `history` 条目。`exec` 的命名空间含 `subprocess`、`os`、`requests`、`sys`，内置函数可导入任意模块。控制该服务器、域名或其可信证书的一方，能在每次启动时以当前用户权限执行代码，或者关闭程序。若开启了 `auto_save_on_exit` 且没有任务运行，关闭时会不经询问保存字幕。
- 影响：所有安装，每次启动。
- 修复：删除 `execute_update_code` 与 `history[].update_code` 分支；`versionThread.start()` 受 `cfg.checkUpdateAtStartUp` 控制，本分支默认关闭，并在设置页提供开关；如保留检查，改为指向本分支自己的发布源，去掉 `tdid`（或改用随机安装 ID）；`force_update` 只提示，不关闭程序。需决策 D1。
- 前置测试：替换 `builtins.exec` 与 `requests.get`，返回匹配的 `history` 条目，断言 `exec` 未被调用；开关关闭时 `MainWindow` 不启动版本线程。

#### ASR-01 独立转录静默覆盖媒体旁的 `{stem}.srt`，该路径也是工作流发布最终字幕的位置
- 分类：已确认缺陷（已复现）。优先级 P0（静默且不可恢复地丢失用户可见的字幕文件）。置信度：高。HEAD 已存在。
- 证据：
  - `core/task_factory.py:140-142`：
    ```python
    else:
        need_word_time_stamp = False
        output_path = str(Path(file_path).parent / f"{file_name}.srt")
    ```
  - `thread/transcript_thread.py:157-161` 写入前不检查目标是否已存在、是否由本任务创建；`asr_data.to_srt` 用 `os.replace` 覆盖。
  - 工作流发布目标是同一路径：`task_factory.py:221/225`、`thread/batch_process_thread.py:421`、`application/project_service.py:449/456/470`。音频类媒体强制使用软字幕。
  - `need_next_task=False` 的调用方：`view/transcription_interface.py:377`（在第 2 步直接选择或拖入文件），`batch_process_thread.py:189`（批量"仅转录"）。
- 触发：一个 MP3 走完工作流，翻译好的字幕发布为 `{dir}/{stem}.srt`；之后在转录页再次转录同一文件，该文件被原始 ASR 文本替换，没有提示，也没有备份。
- 复现：`A\repro_transcript_overwrite.py`，输出 `"same_path": true`、`"user_subtitle_lost": true`，目录中只有 `podcast.mp3` 与 `podcast.srt`。
- 影响：第 2 步独立转录与批量仅转录；媒体旁任何已有的 `{stem}.srt`（已发布的译文、用户自己的字幕、下载的字幕）。
- 修复：独立转录与工作流一样写入 work-dir，再显式发布。最小修复：目标已存在且不是本任务创建的文件时，拒绝写入、改名为 `{stem}.asr.srt`，或在界面上确认。需决策 D3。
- 前置测试：预先放置 `{stem}.srt` 后运行 `TranscriptThread`，断言原文件内容不变（复现脚本可直接改写）。

#### TST-01 测试隔离基础设施、启动器依赖的模块与约 7.6k 行改动只存在于未提交工作区
- 分类：已确认缺陷（仓库状态）。优先级 P0（修复成本低，是一切重构的前提）。置信度：高。
- 证据：
  - 未跟踪文件：`app/single_instance.py`、`tests/__init__.py`、`tests/isolated_app_data.py`、`tests/test_single_instance.py`、`tests/test_workflow_audit_fixes.py`（945 行，17 个测试）、`tests/test_workflow_ux_optimizations.py`（1,451 行，26 个测试）。
  - `HEAD` 的 `app/config.py` 写死 `APPDATA_PATH = ROOT_PATH.parent / "AppData"`，不支持 `VIDEOCAPTIONER_DATA_ROOT`；`HEAD` 的 `tests/qt_test_support.py` 不导入 `isolated_app_data`。
  - 已跟踪且已修改的启动器 `_pystand_static.int:17-19` 导入未跟踪的 `app.single_instance.claim_launch`。
- 影响：
  - 执行 `git stash -u`、`git clean`、切换分支或全新克隆后，测试会读写真实的 `AppData/settings.json`（含 API Key）、`cache.db`、项目状态与 work-dir。
  - 只提交启动器而漏掉 `app/single_instance.py`，程序将无法启动。
  - 76 个文件的改动没有任何备份。
- 修复：由负责人用一个专门的提交加入 `tests/__init__.py`、`tests/isolated_app_data.py`、`qt_test_support.py` 与 `app/config.py` 的数据根改动、`app/single_instance.py` 与启动器改动；其余改动按主题分批提交。再加一个守卫测试：测试运行时若 `app.config.APPDATA_PATH` 位于仓库目录内则失败。

### 6.2 P1

#### UIA-01 打开的单元格编辑器在后台切换项目后，把内容提交到下一个项目并冻结该行
- 分类：已确认缺陷（已复现）。优先级 P1。置信度：高。HEAD 已存在。
- 证据：
  - `components/subtitle_table_model.py:749-753` 替换数据后只发 `layoutChanged`，没有 `layoutAboutToBeChanged` 或 `beginResetModel`，已打开的编辑器不会关闭。这也不符合 `QAbstractItemModel` 对 `layoutChanged` 的调用约定。
    ```python
    def update_all(self, data: dict):
        self._data = data
        self._row_errors.clear()
        self.layoutChanged.emit()
    ```
  - `subtitle_table_model.py:592`：通过 `setData` 写入非空译文时设置 `segment["review_status"] = "frozen"`。
- 过程：smart/fast 模式下转录完成 → `enter_from_transcription` → `load_subtitle_project(B)` → `model.update_all(B)`。审校页仍打开的编辑器索引此时指向 B 的行。`_start_stage` 切换标签页，编辑器失焦，把文本提交进 B 并冻结。`page.process()` 把 `model._data` 快照进任务，流水线跳过冻结行，错误文本进入 B 的输出。用户正在为 A 输入的内容没有进入 A，也没有草稿。
- 复现：`C\repro_editor_cross_project_smart.py`，输出 `B row1 translated: 'A译文（用户正在输入）'`、`review_status: frozen`、`drafts saved for A: 0`。
- 影响：跨项目静默写入且被冻结；A 的输入丢失。翻译页在 `start_subtitle_optimization`（`view/subtitle_interface.py:1199`）提交编辑器时也有同样问题。
- 修复：在 `ProjectService.load_subtitle_project` 开头（保存草稿之前）发出新信号 `project_about_to_change`，各页面连接 `_commit_subtitle_editor`；`update_all` 改为 `beginResetModel()`/`endResetModel()`（`merge_rows` 也依赖它）；配合 UIA-02 的统一忙碌检查。
- 前置测试：把复现脚本改为 Qt 测试，断言 B 未被修改、A 的草稿包含输入的文本。

#### UIA-02 各入口忙碌检查不一致；后台转录完成会替换用户当前项目并自动开始翻译
- 分类：已确认缺陷（已复现）。优先级 P1。置信度：高。
- 证据：每个入口检查的忙碌来源不同（✓ 表示检查）：

  | 入口 | 转录 | 工作区锁 | 合成 | 批量 | 下载 |
  |---|---|---|---|---|---|
  | `resume_last_session`（home:256） | ✓ | ✓ | ✓ | ✗ | ✗ |
  | `open_subtitle_file_from_home`（home:297） | ✓ | ✓ | ✓ | ✗ | ✗ |
  | `switch_to_transcription`（home:370） | ✓ | ✓ | ✓ | ✗ | ✗ |
  | `switch_to_asr_review`（home:385） | 调用方 | ✓ | ✓ | ✗ | ✗ |
  | `_start_stage`（home:467，进入第 4 步） | ✗ | ✓ | ✗ | ✗ | ✗ |
  | `switch_to_video_synthesis`（home:440） | ✗ | ✗ | ✓ | ✗ | ✗ |
  | 审校页、翻译页的选择/拖入/加载/开始 | ✗ | ✓ | ✗ | ✗ | ✗ |
  | `MainWindow._confirm_subtitle_close` | ✓ | ✓ | ✓ | ✓ | ✗ |

  `view/home_interface.py:470` 的 `_start_stage` 只检查目标页 `page.is_processing`；`HomeInterface.is_processing`（home:195）不包含批量页。
- 复现：`C\repro_busy_matrix.py`：转录运行期间，审校页仍可打开并编辑另一份字幕；转录完成后工作区切换到 `clip.raw.srt`，翻译自动开始，用户的编辑不再显示在表格中（已转入草稿）。`C\repro_batch_paths.py`：首页第 2 步与批量完整流程对同一媒体推导出相同的 `work-dir\clip-<hash>\subtitle\clip.raw.srt`。另外，任何页面忙碌时完成的下载会被丢弃（home:378-381 在 `consume_downloaded_subtitle` 之前返回）。
- 影响：用户的审校会话被替换；在另一个项目上启动可能计费的 LLM 翻译；为 UIA-01 创造条件；允许两个写入者处理同一 work-dir 文件（状态文件有 revision 保护，字幕与临时文件没有）。
- 修复：新增 `WorkflowGuard` 应用服务（或 `HomeInterface.busy_reason(for_media=None)`），覆盖转录、工作区、合成、下载和同一媒体的批量任务，所有入口统一调用，包括页面内的加载、拖入和开始。后台阶段完成时，如果工作区有未保存修改或用户停留在第 4/5 步，先排队并提示"转录完成，是否切换"，不自动切换。
- 前置测试：所有入口 × 所有忙碌来源的参数化测试。

#### TRN-01 字幕校正阶段清空"不可变"的 `original_asr_text` 与血缘字段
- 分类：已确认缺陷（已复现）。优先级 P1。置信度：高。HEAD 已存在。
- 证据：
  - `core/subtitle_processor/optimize.py:513-537` 的 `_create_segments` 逐字段构造新的 `ASRDataSeg`，没有传 `original_asr_text`、`basis_status`、`row_version`、`timing_origin`、`source_word_ids`（构造函数见 `core/bk_asr/asr_data.py:200-209`）：
    ```python
    ASRDataSeg(
        text=optimized_dict.get(str(i), seg.text),
        start_time=seg.start_time,
        end_time=seg.end_time,
        translated_text=seg.translated_text,
        corrected_text=seg.corrected_text,
        ...
        edit_origin=seg.edit_origin,
        review_status=seg.review_status,
    )
    ```
  - `translation_state.py:699`：`orig_asr = prev.get("original_asr_text") or seg.original_asr_text or seg.text`。对状态中还没有记录的行（首次运行，或分句后的新 ID），回退为已被校正的文本。`:793-794` 把已清空的 `timing_origin`、`source_word_ids` 写入状态。
- 复现：`B\repro_optimizer_fields.py`（假 LLM 在原文后追加"【校正】"；只开校正；新项目），输出 `original_asr_text before='ASR原始A' after=''`、`row_version 7 → 0`、`timing_origin 'real_word_timestamp' → ''`，状态中 `original_asr_text='こんにちわ【校正】'`。
- 影响：开启字幕校正且未使用 LLM 翻译（单语字幕或传统机器翻译）时的每次首次运行，以及分句与校正同时开启的每次运行。下游读取被污染字段的地方：身份恢复（`segment_identity.py:147-152` 的 `text_hashes()`）、后续运行的证据绑定（`pipeline_runner.py:352-358` 把状态中的 `original_asr_text` 作为 `source_texts`）。未定为 P0，因为原始文本仍保存在 `raw.srt` 与证据轨中。
- 修复：先复制再修改，例如 `copy.copy(seg)` 后只改 `text`，或新增 `ASRDataSeg.with_text()`；原文变化且已有译文时重新计算 `basis_status`（变为 `source_changed`）。这是 ARC-01 第 1 步的一部分。
- 前置测试：新项目只开校正，断言 5 个字段全部保留。

#### ASR-02 Qwen 读音在生产幻觉过滤器中直接决定日语字幕删除，未经 Shadow 与 Benchmark
- 分类：已确认缺陷（与锁定约束 4、6 不符；代码路径无歧义；准确率影响未测）。优先级 P1。置信度：代码路径高。工作区新增（`git diff HEAD` 中 `can_crosscheck`、`verify_repair`、Qwen 分支均为新增）。
- 证据：
  - `core/bk_asr/faster_whisper.py:792-819`：检测语言为 `ja` 且存在 Qwen 模型目录时 `can_crosscheck` 为真；重听区域与短语区域一起送入 `_verify_phrases_many(..., sources=verification_sources)`；`verify_repair` 只返回来源为 Qwen 的读音。
  - `faster_whisper.py:638`：使用 Qwen 时 `pad = 0`，即对时间本就可疑的原始片段不加任何前后余量；`:679-685` 中 Qwen 读音为空时结果为 `[]`。
  - `core/bk_asr/hallucination_filter.py:559-565`：独立读音未通过 `_phrase_confirmed` 时设置 `reason = "known_phrase_unconfirmed_on_retry"` 且 `kept_override = None`，该字幕被过滤；空读音算作未确认。
- 推理：约束 4 规定 Phase 0 不改 Qwen 采纳规则；约束 6 规定新的异构取证规则先以 Shadow Mode 写入 `derived_verification.verifier_evidence`，离线评测达标前不改写正式字幕。`docs/` 中没有描述或评测这条规则的文档。被删除的字幕只留在 `derived_verification.decisions` 与审计 JSON 中，ASR 核查页和审校页都不显示；唯一列出它们的界面又受 ASR-07 影响。
- 影响：第 2 步，日语（主要使用场景），默认开启过滤，且安装了 Qwen 模型。命中短语表或孤立问候语（お疲れ様でした、ありがとうございました 等）且词时间异常的真实台词，在 Qwen 于无余量窗口内听不到内容时会被删除。
- 修复：把 Qwen 交叉核验记录为 `mode="shadow"` 证据，生产判定恢复 HEAD 的路径；或放在默认关闭的设置后面。启用前按计划跑离线 Benchmark。在 ASR 核查页显示被过滤的字幕并提供一键恢复。需决策 D4。
- 前置测试：真实问候语 + Qwen 空读音，在 Shadow 模式下字幕保留；仅 Whisper 的路径行为不变。

#### CON-02（合并 ASR-06）J 接口网络错误抛出 `SystemExit`：任务卡死，进程内后续线程池提交全部失败
- 分类：已确认缺陷（已复现）。优先级 P1。置信度：高。
- 证据：
  - `core/bk_asr/jianying.py:176-179`：
    ```python
    except requests.exceptions.RequestException as e:
        raise SystemExit(f"HTTP Request failed: {e}")
    except ValueError as ve:
        raise SystemExit(f"Invalid response: {ve}")
    ```
  - `thread/transcript_thread.py:174` 只捕获 `Exception`；`thread/cancellable_thread.py:25-29` 只捕获 `TaskCancelled`。`SystemExit` 属于 `BaseException`，`error` 与 `finished` 都不会发出。J 接口可在任务创建菜单中选择（`view/task_creation_interface.py:777` 遍历全部 `TranscribeModelEnum`）。
- 复现：
  - `D\repro_systemexit_transcript.py`（真实 `TranscriptThread`，只替换 `video2audio`、`transcribe` 和请求函数）：线程未结束，界面收不到任何信号，进程退出码 `-1073741819`（0xC0000005）。
  - `D\repro_systemexit_atexit.py`：工作线程抛出后，`ThreadPoolExecutor.submit` 报 `cannot schedule new futures after interpreter shutdown`，atexit 处理器在工作线程上运行。
  - `A\repro_jianying_systemexit.py`：`error=[]`、`finished=0`、`cancelled=0`。
- 推理：从 `QThread.run` 逃逸的 `SystemExit` 经 `PyErr_Print` 在工作线程上启动解释器关闭流程，`concurrent.futures` 设置模块级 `_shutdown` 标志。此后进程内每个翻译器、校正器、分句器创建线程池都会失败。自定义 `sys.excepthook` 被绕过，日志里没有原因。批量页 `max_concurrent_tasks = 1`，整个队列停在这一项后面。
- 影响：`asrtools-update.bkfeng.top` 的 DNS、代理、TLS 或服务故障，会让 J 接口转录卡住界面、卡住批量队列，本次会话中所有 LLM 阶段失败，退出时可能崩溃。
- 修复：两处 `raise SystemExit(...)` 改为领域异常（如 `RuntimeError`）；`cancellable_run` 把除 `KeyboardInterrupt` 外的任何非 `TaskCancelled` 的 `BaseException` 转为 `error` 信号；批量页在原生 `QThread.finished` 时把仍为 RUNNING 的任务标为 FAILED。
- 前置测试：替换 `jianying.cancellable_request` 抛出 `ConnectionError`，断言 `TranscriptThread` 发出 `error`；`run` 抛 `SystemExit` 的 `CancellableThread` 发出 `error`，且 `concurrent.futures.thread._shutdown` 仍为 False。

#### CON-03 转录引擎下载关闭 TLS 证书校验、不校验哈希，下载后立即执行
- 分类：已确认缺陷（代码路径）。优先级 P1（需要攻击者位于网络路径上，且由用户发起下载，所以低于 CON-01）。置信度：高。
- 证据：
  - `thread/file_download_thread.py:48`：aria2c 参数含 `'--check-certificate=false'`。
  - `components/FasterWhisperSettingWidget.py:74,81` 下载 XXL 的 7z 包（GitHub）与 `whisper-faster.exe`（modelscope）；`:484-491` 把 `.exe` 直接移入 `BIN_PATH`；`:186-195` 解压 7z 后立即通过 `inspect_program()` 执行 `<exe> --help`（`core/utils/faster_whisper_runtime.py:73-77`）。唯一的"校验"是帮助文本里包含两个参数名。
  - `components/WhisperCppSettingWidget.py:70-110` 为模型列出了 `sha` 值并导入了 `hashlib`，但从未校验。
- 影响：在不可信 Wi-Fi 或拦截代理下，下载的引擎可被替换，并在安装时以及每次转录时以用户权限运行。
- 修复：去掉 `--check-certificate=false`（若内置 aria2c 没有 CA 库，用 `--ca-certificate` 指向 certifi 证书包）；为每个程序与模型固定 SHA-256，在改名、解压和 `inspect_program` 之前校验；使用已有的 whisper.cpp 模型 sha 列表做校验。
- 前置测试：哈希错误的文件交给下载完成处理函数后被删除，且从未被执行。

#### UIA-10 默认配置把音频与字幕文本发往上游第三方服务；"中文对比"在翻译器为 Bing 时也走公益 LLM
- 分类：已确认缺陷（默认配置与代码路径已核实，未联网）。优先级 P1（隐私，影响每个新配置）。置信度：高。需决策 D2。
- 证据：
  - `common/config.py:77` 默认 `LLMServiceEnum.PUBLIC`；`:124-127` 共享密钥 `please-do-not-use-for-personal-purposes` 与 `https://ddg.bkfeng.top/v1`；`:133` 默认翻译器 `BING`；`:151` 默认转录模型 `BIJIAN`（云端"B 接口"）。
  - `core/subtitle_processor/review_assistant.py:881-886`：只有当翻译器不是 OpenAI 且 `base_url` 或 `llm_model` 为空时才回退到本地比对。PUBLIC 配置下两者总是非空，所以永远走网络。
    ```python
    service = subtitle_config.translator_service or TranslatorServiceEnum.OPENAI
    if service != TranslatorServiceEnum.OPENAI and not (subtitle_config.base_url and subtitle_config.llm_model):
        return _local_kana_fallback(...)
    ```
  - 对比功能的配置来自 `TaskFactory.create_subtitle_task(...)`（`view/asr_review_interface.py:1147`、`view/subtitle_review_interface.py:2341`）；设置页不为 PUBLIC 创建任何卡片（`view/setting_interface.py:381-388`），用户看不到实际使用的端点。
  - 其他外发：`translate.py:1740` Google 使用 `http://translate.google.com/m`，字幕文本以明文放在查询串中；`translate.py:1951` DeepLX 默认 `https://api.deeplx.org/translate`；`jianying.py:148` 在偶数年把 MAC 派生的设备 ID 发给签名服务器。
- 复现：`C\repro_defaults.py`，输出 `review_assistant compare would fall back to local-only: False`。
- 影响：新配置默认把音频上传到云端 ASR；ASR 核查页与审校页的"中文对比"把当前行及前后各两行发到共享的上游端点。云端 ASR 也不产生本分支审校功能依赖的词级证据（Shadow 核验、Gap 复查都需要 FasterWhisper 证据）。
- 修复：默认转录模型改为 FasterWhisper；LLM 增加"未配置"选项并作为默认值；LLM 未配置或为 PUBLIC 时，对比与重听回退为本地比对，除非用户明确开启；若保留 PUBLIC，在设置页显示其端点；Google 改用 https。

#### TST-02 测试只能在作者机器上运行：干净副本中至少 26 个错误/失败、1 个测试永久挂起
- 分类：已确认缺陷（在干净副本中执行）。优先级 P1（没有 CI 或第二台机器能充当安全网）。置信度：高。
- 证据（只复制已跟踪与未忽略文件，使用仓库内运行时）：
  - `test_hallucination_filter` 50 个中 22 个错误：`tests/test_hallucination_filter.py:507` 使用 `TemporaryDirectory(dir=ROOT / "_staging")`，`test_hallucination_settings.py:224` 同样（`_staging/` 被 gitignore）。
  - `test_accuracy_workflow` 1 个失败、2 个错误：`:211`、`:384` 写死 `benchmarks/review-20261112/local-repair-smoke/input.wav`，`:34` 经 `video2audio` 调用真实 ffmpeg。
  - `test_video_synthesis.py:274` 写死 `ROOT / "resource/bin/ffmpeg.exe"`，`FFmpegTests` 的 10 个测试会在 `setUpClass` 报错；`:340-350` 还要求 NVENC（AV1 需 RTX 40 系列以上），没有跳过保护。
  - `test_faster_whisper` 挂起：`components/FasterWhisperSettingWidget.py:686-692` 的 `showEvent` 在找不到引擎时调用 `_show_model_manager()`，`:1023` 执行模态 `dialog.exec_()`。窗口隐藏，屏幕上什么也看不到。这同时是产品问题：没有引擎时打开设置页会立即弹出模态框。
- 修复：`_staging` 改为普通 `TemporaryDirectory()`；用 `wave` 模块生成测试音频；为 ffmpeg 与 NVENC 加 `skipUnless`；UI 测试中替换 `_show_model_manager`（或 `resolve_program`）；测试运行时启用 `faulthandler.dump_traceback_later` 与整体超时；`showEvent` 中改为非模态提示。

### 6.3 P2

#### ASR-04 生产中的 Shadow 核验不检查漏句、不运行 Stage 2、不持久化报告
- 置信度：高。复现：`A\repro_shadow_missing_speech.py`（两条字幕间 18 秒空档 → `missing_speech_checked: false`、`report_persisted: false`）。
- 证据：`core/bk_asr/asr_evidence.py:932`、`:1039` 构建时 `vad_speech_spans=()`；`application/project_service.py:968-975` 是 `app/` 中唯一的 `run_shadow` 调用，参数 `run_secondary=False`，且只有 `missing_speech_checked` 为真才保存报告；`core/bk_asr/asr_verifier.py:350-356` 在没有 VAD 区间、原始区间或 wav 时该标志为假。
- 影响：审校队列永远没有 `missing_speech` 类别；双模型核验（Stage 2）从不运行；每次加载项目都重新整轨扫描，4 个调用点中有的在 GUI 线程同步执行（`asr_review_interface.py:614`、`subtitle_review_interface.py:2537`、`review_threads.py:325`、`review_dialog_coordinator.py:78`）；绑定到行的 verifier 项会进入 Agent 包（`agent_review/packer.py:437-438`），`high` 结论会被自动应用（`agent_review/applier.py:133`）。
- 修复：在 `raw_evidence.vad_speech_spans` 中持久化 VAD 区间（XXL 自身的区间，或在 `TranscriptThread` 删除临时 wav 前用 webrtcvad 计算一次）；无论是否检查了漏句都保存报告；明确 Agent 自动应用是否可作用于 verifier 项（D6）。前置测试：带 VAD 区间的轨道产生 `missing_speech` 证据且报告被保存。

#### ASR-05 WhisperAPI 对中文（默认空提示词）永不命中自己的 ASR 缓存
- 置信度：高。复现：`A\repro_whisper_api_cache.py`（中文 3 次相同运行发出 3 次 API 请求；日语 1 次）。
- 证据：`core/bk_asr/whisper_api.py:74-76` 的 key 包含 `self.prompt`；`core/bk_asr/base.py:175` 在 `_run()`（`:183`）之前计算 key；`whisper_api.py:103-107` 的 `_submit` 在中文且无提示词时改写 `self.prompt`；证据轨以改写后的 key 标记，`base.py:147-149` 因 key 不一致拒绝复用。另外 key 不含 `base_url` 与是否需要词时间戳；`whisper_api.py:118` 传 `language=None`，配置的语言从未发给接口。
- 影响：每次重跑中文 WhisperAPI 转录都重新上传音频并重新计费。
- 修复：在 `__init__` 中确定最终提示词，使 key、证据与请求一致；key 加入 `base_url` 与词时间戳标志；把语言传给接口。前置测试：复现脚本改写为单元测试。

#### ASR-07 证据侧车写进幻觉审计目录，在"查看记录"里显示为假报告
- 置信度：高。复现：`A\repro_audit_dir_mix.py`（排第一的"报告"是证据轨，显示"音频 · 保守 · 处理 0 条"；2 万词的侧车 7,032,172 字节）。
- 证据：`core/bk_asr/faster_whisper.py:427-428` 返回 `self.audit_dir / f"{cache_key}.evidence.json"`；`core/bk_asr/hallucination_audit.py:8` 的目录是 `LOG_PATH / "hallucination"`，`:29` 列出该目录下全部 `*.json`；`components/hallucination_setting_group.py:53-65` 按报告格式渲染。
- 影响：每次带缓存的运行在记录列表中产生两条记录，其中一条是假的"0 条"且总是最新；只能看到最近约 10 条真实报告。
- 修复：证据侧车移到 `CACHE_PATH/asr_evidence_cache/`，或在 `load_reports` 中排除 `*.evidence.json`；改用紧凑 JSON。清理见 CON-13。前置测试：`load_reports` 忽略证据文件。

#### TRN-02 存在冻结行时，自动模式下"本阶段全部失败"的保护失效
- 置信度：高。复现：`B\repro_total_failure_frozen.py`（全部请求返回 HTTP 503：无冻结行时抛出 `SubtitleProcessError`；有 1 个冻结行时返回成功并写出输出）。
- 证据：`core/subtitle_processor/pipeline_runner.py:152-156`，`eligible` 包含冻结行；校正器从不处理冻结行（`optimize.py:117`），翻译器也排除它们（`translate.py:206-232`），因此冻结行永远不会出现在 `failed_keys` 中：
  ```python
  eligible = {str(i) for i, seg in enumerate(data, 1) if seg.review_status != "ignored"}
  if automatic and eligible and eligible <= failed_keys and failed_keys.difference(explicit):
  ```
- 影响：完整流程且未开启"合成前审校"时，`view/subtitle_interface.py:1479` 发出 `finished`，视频合成使用未校正、未翻译的字幕，已有输出被覆盖。这是 `docs/code-recheck-followup.md` 第 4 项剩下的一半，翻译阶段共用同一函数。
- 修复：与处理器实际尝试的行比较（让校正器与翻译器暴露 `attempted_keys`），或从 `eligible` 中减去冻结行与显式跳过的行。前置测试：在现有"全部失败"测试中加入冻结行的情形。

#### TRN-04 没有语种标记的旧冻结行被解冻重译，原定稿移入无法恢复的 `other_translations[""]`
- 置信度：机制高，受影响旧项目数量中等。复现：`B\repro_legacy_frozen_overwrite.py`（`seg-1 now: LLM新译おはよう | status: pending | other_translations keys: ['']`）。
- 证据：`core/subtitle_processor/translation_state.py:609-614` 对未保存且无 `translation_language` 的冻结行设 `review_status = "pending"`；`:741-745` 把旧记录放进 key 为 `""` 的变体；`restore_into_segments` 要求非空语种，不会读取 `""`。
- 影响：行级语种标记出现之前保存的项目，冻结定稿在输出中被替换并失去冻结状态，违反约束 7、8；恢复只能手工编辑 JSON。
- 修复：对未标记的冻结行用已有的 `resolved_target_language()`（`translation_state.py:384-403`）推断语种，或保持冻结并添加审校备注；加载时一次性迁移 `""` 变体。前置测试：基于旧格式状态 fixture 的回归测试（依赖 TST-04）。

#### TRN-05 角色预设改写跳过 L2 审查、不在缓存 key 中，导致跨项目陈旧命中
- 置信度：高。复现：`B\repro_cast_cache_stale.py`（用户预设文件改动后，开启缓存的第二次运行仍返回旧改写；另一个不触发预设的项目也拿到了旧改写）。
- 证据：预设由 `project_hint`（文件路径）或轨内自我介绍激活（`translate.py:711-717`、`cast_validator.py:486-509,528-569`）；改写后行被标为已验证（`translate.py:1319-1352`），L2 跳过其读音与角色检查（`translation_alignment.py:373,384`），以"健康行"写入段缓存（`translate.py:1414-1420`）。段缓存 key（`segment_cache.py:113-128`）不含角色集合哈希，也不含项目 ID；`glossary_version`（`translation_context.py:152-165`）只覆盖显式角色对。全部命中缓存时 `translate.py:1062-1063` 在角色校验之前返回。约束 10 要求的 `knowledge_injected` 字段不存在（全库 0 处）。
- 修复：二选一。(a) 把生效角色对集合（含经 `project_hint` 激活的预设）的哈希加入 `BatchContextSnapshot`；(b) 只缓存 LLM 原始结果，命中后重新执行 `validate_self_intro` 与 L2。另外给知识改写的行打来源标记。前置测试：修改预设、切换项目两种情形。

#### TRN-06 开启字幕分割后，每次重跑都重新切分并更换全部 `segment_id`
- 置信度：行为高，频率中（`cfg.need_split` 默认关闭，`common/config.py:268`）。复现：`B\repro_resplit_churn.py`（分句结果完全相同，3 个 ID 复用 0 个，译文全部丢失，状态 `pending`，状态文件 6 条记录对应 3 行）。
- 证据：`pipeline_runner.py:196` `need_split = subtitle_config.need_split and resume is None`；`:276-290` 把每个未保护分组重新转为估算词并标记切分；`split.py` 不携带 `segment_id`，`:351` 的 `ensure_segment_ids` 分配新 ID。
- 影响：对已分句的项目重跑（例如只为清理标点或重新翻译）会丢失逐行审校状态；关闭翻译时还会从输出中去掉译文；状态文件每次运行增加不可达记录。只有冻结、`user_edited` 和忽略的行能保留。
- 修复：只切分仍是原始 ASR 的输入（词级，或按状态判断自转录后未改动）；跳过已有时间与文本匹配的状态记录的分组（与 DP 投影检查的做法一致）；保存时清理孤立记录。前置测试：同一分句结果连续运行两次，ID 与审校状态不变。

#### UIA-03 切换标签页会清除 `editing_source_subtitle`，ASR 核查中的原文修改被存进新的正式字幕，而不是已加载的 `raw.srt`
- 置信度：高。复现：`C\repro_source_flag_tab_switch.py`（切换标签页后退出自动保存：新增 `demo.srt`，`raw.srt` 不含修改）。
- 证据：`view/home_interface.py:511-512` 切到翻译页时设为 False；`view/subtitle_review_interface.py:1122-1125`（`on_activated`）同样；该标志只在 `restore_reviewed=False` 的加载时被设置（`project_service.py:628-629`），回到第 3 步时不会恢复；`view/main_window.py:165-172` 的退出保存按该标志选择路径。
- 影响：pro 模式下的原文修改经 `resolve_save_target`（`project_service.py:485`）写到 `<stem>.srt` 并记为审校输出，原始文件不变；之后从 ASR 入口重进读取的是未修改的原文件；标志被清除后保存的草稿在 ASR 路径上被拒绝（`project_service.py:597`）；Gap 侧车被拆成两份。
- 修复：把"正在编辑源文件"作为已加载项目的属性，在 `load_subtitle_project` 时设置，只在项目被提升到翻译阶段（`reuse_loaded_project` 或 `_start_stage`）时清除；删除两处随标签页切换的写入；退出时的路径选择移入服务（UIA-16）。前置测试：复现脚本，以及"标签页往返后进入翻译会保存原始文件"。

#### UIA-04 视图把每次 `dataChanged` 都当作用户编辑，错误高亮等非编辑操作也会标脏
- 置信度：高。复现：`C\repro_dirty_on_error.py`（失败后 `dirty: True`、草稿计时器启动；`clear_row_errors()` 后仍为 True）。
- 证据：`view/subtitle_review_interface.py:1223-1226` 非处理中收到任何 `dataChanged` 即 `self.workspace.dirty = True`；`view/subtitle_interface.py:838-840` 同理；`:1688-1691` 先释放处理锁，再调用 `set_row_errors` 触发 `dataChanged`；`project_service.py:929-932` 已有针对此副作用的临时补丁；`:823-824` 任何保存异常都会把干净的项目标脏。
- 影响：翻译失败（常见情形：部分行失败）后，未改动的项目显示"有修改"，900 ms 计时器把流水线中间结果写成草稿；退出时默认的自动保存把这些行写到主输出目标（硬字幕时为 `task.output_path` 的 `.ass`）并记为审校输出。
- 修复：只由显式修改接口（`model.setData`、各服务）标脏，例如由模型发出 `rows_edited(rows)` 信号；不再把 `dataChanged` 连接到脏标记；`set_row_errors`/`clear_row_errors` 不计为修改；随后删除 `link_media` 中的补丁。前置测试：带行错误的失败运行后 `dirty` 为 False。

#### UIA-05 批量交接拒绝审校页已接受的决定，且审校页已提前解除与批量项的关联
- 置信度：高。复现：`C\repro_batch_handoff.py`（批量返回 `False`，任务状态"待补翻"，审校页 `batch_review_file_path` 已为 `None`，按钮变成"确认并合成视频"）。
- 证据：`view/subtitle_review_interface.py:4225-4236`：用户可在 `_confirm_untranslated_rows()` 中选择"保留原文并继续"，随后 `batch_review_file_path` 在批量应答前被清空并发出信号；`thread/batch_process_thread.py:539-546`：`not force and cfg.review_before_synthesis.value` 且仍有未翻译行时返回 False。所有调用方都不传 `force=True`（`main_window.py:105`、`batch_process_interface.py:366,543`），`MainWindow` 也忽略返回值。
- 影响：除非翻译完每一行或关闭全局"合成前审校"，批量项一直停在 NEEDS_REVIEW；再次点击会走首页的发布与合成路径，绕开批量队列。
- 修复："允许带未翻译行继续"的规则只放在一处（ReviewService 或新的 PublishService），把用户的明确选择作为 `force=True` 传入；`resume_synthesis_task(...)` 返回 True 之后才清除关联；用返回结果的调用替代信号往返。前置测试：复现脚本。

#### UIA-06 合并行只保留首行的 Gap 关联，已采纳的漏句在下次保存后重新变回"待处理"
- 置信度：高。复现：`C\repro_merge_gap.py`（保存并重新加载后队列出现 `('gap:gap-1', 'missing_speech')`）。
- 证据：`application/subtitle_edit_service.py:157-158` 只复制首行的 `source_gap_id`，`:170-172` 合并后不调用 `_sync_gap_records_if_present()`（删除行时 `:123` 会调用）；合并重转录路径 `:301`、`:314` 有同样的首行规则；`core/bk_asr/gap_review.py:548-550` 把找不到对应行的已采纳记录改回 `pending`。
- 影响：已插入的漏句再次出现，再次采纳会插入重复文本，Gap 统计错误。
- 修复：两条合并路径都保留所有被合并行的 Gap ID（例如在合并行上记录 `merged_from_gap_ids`，`sync_gap_records` 已能识别该字段），并在 `merge_rows` 中调用同步。前置测试：复现脚本加入 `test_application_services`。

#### UIA-07 阶段任务快照与实时 `cfg` 混用，工作流中途改设置导致字幕不发布
- 置信度：高。复现：`C\repro_cfg_midrun.py`（翻译期间关闭"合成前审校"：显示"字幕文件已就绪"，但字幕停留在 work-dir，没有发布到视频旁）。
- 证据：`core/task_factory.py:199-205` 在创建任务时快照 `soft_subtitle`、`review_before_synthesis`；`view/subtitle_interface.py:1434-1438` 完成时读取实时 `cfg.review_before_synthesis`；`thread/video_synthesis_thread.py:35-41` 对软字幕只检查文件存在。其他实时读取：`project_service.py:441`、`batch_process_thread.py:362,539`；合成页的单次任务控件直接写全局设置（`view/video_synthesis_interface.py:223-246`），会改变已打开项目和运行中批量任务的交付方式。
- 修复：在 `switch_to_transcription` 与批量 `add_task` 时生成一次工作流级配置快照（交付方式、合成前审校、是否翻译、目标语言、布局）并随任务传递；`on_subtitle_optimization_finished` 使用 `task.stage_for_review`；`resolve_save_target` 读取快照；单次任务控件不再写全局 `cfg`。与 ARC-02 的 `ConfigSnapshot` 一并实施。

#### CON-04 一次项目保存由多次独立写入组成；状态写入失败后字幕已更新，且该项目再也无法保存
- 置信度：高。复现：`D\repro_replace_while_open.py`（目标文件被另一个句柄打开时 `os.replace` 报 `PermissionError [WinError 5]`）；`D\repro_partial_commit.py`（第一次保存失败但字幕已写入，状态修订号不变，第二次保存被 `StateConflictError` 拒绝）。
- 证据：`core/subtitle_processor/translation_state.py:807-821`，调用方的写入发生在 `yield` 处，早于状态 JSON 的写入：
  ```python
  with project_file_lock(path):
      ...
      yield
      payload = self.to_dict()
      payload["state_revision"] = revision + 1
      atomic_write_json(path, payload, keep_backup=not from_backup)
  ```
  `application/project_service.py:750-763` 在 `yield` 内写字幕、Gap 记录和两个 QSettings 链接表，`:770-772` 成功后才更新 `_loaded_subtitle_inputs`；`:706` 的文档称其为"原子"保存。`atomic_write_json` 没有重试。锁外的读取者存在于其他线程（`pipeline_runner.py:225`、`project_service.py:729`、`batch_process_thread.py:505,522`），杀毒软件与同步客户端也会打开文件。
- 影响：一次短暂占用后，用户被告知文件已被他人修改，只能重新打开项目；磁盘上的字幕与冻结/审校状态不一致。
- 修复：`atomic_write_json` 与 `_publish_subtitle_text` 在 `PermissionError` 时退避重试约 1 秒；提交顺序改为可恢复：先写带 `pending_outputs` 清单（目标路径与内容哈希）的状态，再写字幕，最后清除清单，加载时发现清单且哈希匹配则补完提交。最低限度：`_subtitle_written` 为真时刷新 `_loaded_subtitle_inputs`。前置测试：注入一次失败后第二次保存成功；目标文件被占用 200 ms 时重试成功。

#### CON-06 一个很长的 `Retry-After` 会静默冻结任务，并阻塞同一端点与密钥的后续所有任务直到重启
- 置信度：高。HEAD 已存在。复现：`D\repro_retry_after.py`（`Retry-After: 86400` → 3 秒后仍阻塞，桶冷却剩余 86397 秒，新任务使用同一个桶也被阻塞，只有取消能释放）。
- 证据：`core/subtitle_processor/rate_limit.py:304` `parse_retry_after(error, max_delay=threading.TIMEOUT_MAX - 1)` 覆盖了默认 90 秒上限（`:80`）；`:182-194` 设置 `cooldown_until`；`:221` 的 `_buckets` 是进程级类属性。
- 修复：设置可配置的上限（如 120 秒）；服务端要求更久时抛出带重置时间的 `BatchTransportError` 供界面显示；不要在共享桶中保存超过上限的冷却。前置测试：复现脚本改为单元测试，几秒内得到 `BatchTransportError`。

#### CON-07 启动器删除当前工作目录（而不是安装目录）下的 `app*.pyd`，且在错误处理之前执行
- 置信度：代码行为高，实际工作目录取值中（未反汇编 PyStand）。复现：`D\repro_pyd_cleanup.py`（删除了 `apple.pyd`、`application_helper.pyd`；名为 `app_cache.pyd` 的目录使启动以 `PermissionError` 中止）。
- 证据：`_pystand_static.int:25-28` 在模块级执行，早于日志与 `exception_hook`（`:39-47`）：
  ```python
  for file in os.listdir():
      if file.startswith("app") and file.endswith(".pyd"):
          os.remove(file)
  ```
  桌面快捷方式的工作目录是安装目录，所以正常启动无害；从终端、脚本或计划任务启动时使用调用者的目录。安装目录下目前没有 `app*.pyd`，这段循环没有实际用途。
- 修复：删除该循环。确有需要时改为 `Path(project_root).glob("app*.pyd")`，检查 `is_file()`，每次删除包在 `try/except OSError` 中并记录日志。

#### TST-03 内置运行时无法执行 `-m unittest tests.x`，也无法使用 offscreen 平台
- 置信度：高。
- 证据：`runtime/python311._pth` 使运行时处于隔离模式（`sys.flags.isolated=1`，忽略 `PYTHONPATH`）；`.\runtime\python.exe -m unittest tests.test_dp_segmenter` 报 `ModuleNotFoundError: No module named 'tests'`；`app/qt_runtime.py:9-15` 在没有 offscreen 插件时强制 `QT_QPA_PLATFORM=windows`（运行时只带 `qwindows.dll`）。主审的全量运行设置了 offscreen，实际仍使用原生窗口。
- 影响：最直观的单模块运行命令失败；GUI 测试总是创建原生窗口，需要交互式桌面会话，无法在无头 CI 中运行。
- 修复：新增 `scripts/run_tests.ps1`（或 `tests/run.py`），封装 `discover -s tests -t . -p <pattern>` 并带超时；在运行时中加入 `qoffscreen.dll`，测试默认使用 offscreen。

#### TST-10 没有 `.gitattributes`，行尾状态使 diff 放大约 2.7 倍
- 置信度：高。
- 证据：`core.autocrlf=true` 只来自一个系统级 gitconfig，仓库没有自己的设置，也没有 `.gitattributes`；`git ls-files --eol` 显示 140 个文件索引与工作区均为 LF，64 个索引为 LF、工作区为 CRLF；默认 diff 为 +7,633/−1,056，`core.autocrlf=false` 时为 +15,090/−8,513；16 个文件显示为整文件重写（如 `asr_data.py`、`entities.py`、`FasterWhisperSettingWidget.py`）。
- 影响：没有该系统配置的审阅者与工具看到约 23.6k 行改动而不是约 8.7k 行；用缺少该配置的 git 提交会把 CRLF 写入索引，破坏 `blame`；其余 CRLF 文件一经编辑器或格式化工具改动就会变成整文件重写。
- 修复：加 `.gitattributes`（`* text=auto`、`*.py text eol=lf`，以及 `*.png`、`*.jpg`、`*.qm` 等二进制规则），单独提交一次 `git add --renormalize .`，不与任何重构混合。在此之前审阅时使用 `git diff --ignore-cr-at-eol`。

#### TST-11 没有 CI、依赖清单与运行文档
- 置信度：高。
- 证据：不存在 `requirements*.txt`、`pyproject.toml`、`setup.cfg`、`tox.ini`、`.github/`、README；依赖版本（PyQt5 5.15.11、qfluentwidgets 1.7.1、openai 1.54.3、SQLAlchemy 2.0.37 等）只存在于被忽略的 `runtime/` 中；真实入口 `_pystand_static.int` 不是 `.py` 文件，lint 与覆盖率工具看不到它。
- 修复：用 `runtime\python.exe -m pip freeze` 生成 `requirements.txt`；添加 Windows CI（安装依赖，带超时运行 discover，依赖二进制的测试通过 skip 保护）；写一份简短的 `TESTING.md`。

#### TST-14 隔离缺口：测试产物泄漏到真实 `%LOCALAPPDATA%`，写入仓库 `_staging/`，依赖本机可选库，没有网络守卫
- 置信度：泄漏高，补丁漂移导致真实请求的风险中。
- 证据：
  - `%LOCALAPPDATA%\VideoCaptioner\agent_review\` 下有 4 个项目目录的 `manifest.json`，其 `subtitle_path` 指向测试临时文件（来自 `tests/test_agent_review_interface.py:577`、`tests/test_agent_review_safety.py:244` 的前缀）；`agent_review/packer.py:287` 使用 `LOCALAPPDATA`；`tests/isolated_app_data.py` 只重定向数据根，不重定向 `LOCALAPPDATA`、`APPDATA`、`TEMP`。当前测试已按用例替换 `LOCALAPPDATA`，重跑不再新增条目，泄漏来自早期运行。
  - `test_hallucination_filter.py:507`、`test_hallucination_settings.py:224` 写入仓库的 `_staging/`。
  - `isolated_app_data.py:17-19` 把真实的 `AppData/gap-review-runtime` 加入 `sys.path`；隐藏 pykakasi/numpy 后 `kana_cer` 从 `0.3396` 变为 `null`；`test_eval_baseline.py:179` 在库缺失时静默跳过断言。
  - 没有 socket 守卫；只替换私有 `_call_api` 的测试里出现真实端点（`test_translation_core_v2.py:174,179`：`api.deepseek.com`、`generativelanguage.googleapis.com`）。
- 修复：在 `isolated_app_data.py` 中把 `LOCALAPPDATA`、`APPDATA`、`TEMP` 指向临时配置目录的子目录；加入在非回环连接时抛错的 socket 守卫；可选库用 `skipUnless(HAS_PYKAKASI)` 显式表达。另外，经用户同意后删除那 4 个泄漏的目录。

#### ARC-03 设计约束文档与实现在多处不一致，"冻结"与"Benchmark 门禁"没有被任何机制强制
- 分类：已确认缺陷（文档与实现不一致）。优先级 P2（各项偏差另有自己的优先级）。置信度：高。
- 证据：§4.8 的对照表。主审复核：全库 `knowledge_injected`/`injected_entry_ids` 出现 0 次；`can_apply_async_row_update` 只被 `tests/test_cross_module_invariants.py:614-657` 调用；`asr_evidence.py:932`、`:1039` 写入空的 `vad_speech_spans`；工作区对"冻结"模块的改动：`translation_state.py` +154 行、`segment_identity.py` 修改身份恢复、`translation_alignment.py` +15/−2、`translate.py` 2 行。
- 影响：把 `docs/asr_core_v2_plan.md` 当作权威依据的人或 Agent 会做出错误假设；"冻结"没有测试约束，因此不提供任何保护。
- 修复：按约束逐条更新文档，标注"已实现 / 部分实现 / 未实现"并链接相应条目；用契约测试（TST-04、TST-06）替代"代码冻结"；对 ASR-02 这类例外，在文档中记录决策与评测证据。

### 6.4 P3

- **ASR-09 DP 覆盖保护只在整次 ASR 完成后判断，`raw.srt` 不存在时跳过。** `thread/transcript_thread.py:153-160`。是否请求 DP 和项目状态在开始前就已知，却在长时间转录之后才拒绝；`raw.srt` 被删除或改名而状态仍在时，即使有受保护行也会写出 DP 结果；legacy 后端完全不检查。修复：在提取音频前、基于项目状态而不是 `raw.srt` 是否存在做判断；legacy 重转录遇到受保护行时请求确认。
- **ASR-13 "单字时间戳"设置无效；`TranscribeConfig` 类型与运行值不符。** `FasterWhisperSettingWidget.py:850-856` 暴露 `cfg.faster_whisper_one_word`，但 `core/bk_asr/faster_whisper.py:170-174` 按 `need_word_time_stamp` 覆盖该值。`core/entities.py:525-530` 把模型与 VAD 方法标注为枚举并默认 `VadMethodEnum.SILERO_V3`，而 `TaskFactory` 传入字符串；默认构造的配置会把枚举放进子进程参数与 `json.dumps`。修复：删除或接通该开关；字段统一为字符串类型与字符串默认值。
- **ASR-14 日语单语两行字幕被误拆为原文 + 译文。** `core/bk_asr/asr_data.py:949-952` 按书写系统判断双语，`そうですね\n先生` 被拆为原文"そうですね"与译文"先生"（`A\repro_srt_vtt.py`）。`docs/code-recheck-followup.md` 第 1、6 项已修复。修复：文件中出现假名时把假名与汉字视为同一语言，并要求文件级的第二语言证据才拆分。

- **TRN-12 流水线副作用。** (1) `pipeline_runner.py:440` 对所有翻译器类型、在工作线程中写 `os.environ["DEEPLX_ENDPOINT"]`，会把用户已设置的环境变量覆盖为空串，而端点已显式传入（`:464`）。(2) `thread/subtitle_thread.py:92-110` 每次运行在任何请求之前扣一次公益额度，失败、续跑、"跳过失败行并继续"都扣；`RetranslateRowsThread` 与 `review_assistant` 调用同一端点却不计量，也不使用公益端点的并发限制。(3) 分句临时文件在 `:334-337` 写入，只在成功路径 `:570-576` 删除，没有 `finally`；续跑跳过分句，失败遗留的文件永远不会被删除，却已被 `remember_media_fn` 登记。(4) 状态在 `:515-541` 提交后，`:558,572,589` 仍会检查取消，此时取消会报告"已取消"，跳过其余布局导出与清理。修复：删除环境变量写入；额度按请求或成功后计、覆盖所有 LLM 调用方；临时文件清理放进 `finally` 或不再写；提交后的步骤视为尽力而为，不再响应取消。
- **TRN-14 MT 缓存写入语义错误。** Google、Bing、DeepLX 读缓存前检查 `use_cache`，写缓存不检查（`translate.py:1782,1903,1994`；主审复核了前两处）；重译线程传 `use_cache=False`（`retranslate_rows_thread.py:202`）仍会写入。`cache_manager.py:108-131,152-172` 的写入会重新抛出数据库错误，而写入位于逐行 `try` 内，数据库被锁时一次成功的机器翻译会变成 `RowFailure`，`_translate_single`（`translate.py:1645-1646`）会把有效的 LLM 结果报告为"单行补翻失败"。另外 Google 以截断后的 `text[:5000]` 作为写入 key、以完整文本读取，超长文本永不命中。修复：写入受 `use_cache` 控制；写失败只记日志；唯一索引 + upsert。
- **UIA-08 smart/fast 模式下时间轴修复保存失败，错误显示在隐藏的页面上，工作流静默停止。** `view/asr_review_interface.py:586` 计算了 `err_parent`，但 `:631-638` 的错误提示仍使用 `parent=self`（smart 模式下第 3 步标签页隐藏），随后不发出 `proceed_to_translation`（`C\repro_smart_silent_stall.py`）。修复：使用 `err_parent`；更好的做法是让 `enter_from_transcription` 返回结果对象，由 `HomeInterface` 决定在哪里提示。
- **UIA-15 无效或未暴露的设置项与被忽略的工厂参数。** `checkUpdateAtStartUp`（`common/config.py:361`）从不读取（见 CON-01）；`faster_whisper_model_dir`（`:188`）从不读取，`TaskFactory` 写死 `MODEL_PATH`（`task_factory.py:160`）；`micaEnabled`（`:343`）只在启动时读取且未在设置页暴露；`config.py:6` 的 `import openai` 未使用，每次导入 `cfg` 约多花 0.4 秒；`TaskFactory.create_transcript_and_subtitle_task`/`create_full_process_task`（`task_factory.py:368-404`）接收并忽略配置参数，批量调用后丢弃返回值（`batch_process_thread.py:233,319`）。修复：逐项删除或接通。
- **CON-08 翻译进行中选择"保存草稿并退出"后，`aboutToQuit` 用流水线中间结果覆盖该草稿。** `view/home_interface.py:335-341` 有意保留处理开始时写的草稿，但 `view/main_window.py:35` 连接的 `flush_subtitle_draft` 只检查 `is_processing`，而关闭流程已先 `stop()` 并 `set_processing(False)`（`subtitle_interface.py:1877-1882`）。复现：`D\repro_draft_exit.py`（最终草稿包含 `PIPELINE-INTERMEDIATE`）。修复：`_confirm_subtitle_close` 处理草稿后在 `HomeInterface` 上记录已定稿，之后 `flush_subtitle_draft` 不再写入。
- **CON-09 `MainWindow.stop()` 遇到第一个已退出的子进程就中止，且不加区分地杀掉所有后代进程。** `view/main_window.py:230-234`。复现：`D\repro_atexit_kill.py`（`NoSuchProcess` 后 3 个子进程中 2 个仍存活）。它还会杀掉由 `QDesktopServices.openUrl` 启动、成为子进程的浏览器。修复：逐个捕获 `psutil.Error`；只终止任务登记过的进程树（汇总各 `CancellationToken._processes`），并 `psutil.wait_procs(..., timeout=2)`。
- **CON-11 遗留锁文件与损坏的状态需要手工删除才能再次保存。** `translation_state.py:257-265` `setStaleLockTime(0)`：死进程留下的锁能被回收（0.02 秒），但内容为空的 `.lock`（加锁过程中崩溃或磁盘满）永不恢复，并提示"其他窗口正在保存"；`:809-811` 主文件与 `.bak` 都不可读时拒绝保存，只保存过一次的项目没有 `.bak`，损坏后加载为 0 条记录，冻结与审校状态被静默丢弃（`D\repro_lock_and_corrupt_state.py`）。进程内争用也显示同样误导性的提示。修复：`setStaleLockTime(30000)`；状态不可读时提供隔离选项（改名为 `.corrupt-<时间戳>`）并告知丢失内容；区分进程内争用的提示文字。
- **CON-13 缓存、链接表与草稿从不淘汰。** `cache_manager.py:73-85` `cleanup_old_cache()` 与 `:433-451` `prune_orphaned_asr_evidence()` 在 `app/` 中无调用；用户的 `cache.db` 副本为 24.3 MB，`llm_cache` 11,595 行，最早 2025-11-04，`set_llm_result` 总是插入（`:152-172`）；`translation-projects.ini` 216 KB、`subtitle-media.ini` 60 KB 持续增长，每次 `remember_*` 重写整个文件；`review_drafts` 有 58 个草稿，只有同一源文件再次保存时才删除；`srt_layouts` 每种内容哈希一个文件。修复：启动后在工作线程中执行一次清理；`llm_cache` 按 `(content_hash, model_name)` upsert；清理指向不存在文件的 INI 条目；删除源文件已不存在且超过 N 天的草稿。
- **TST-16 `test_window_resize` 在 QApplication 创建后设置 HighDPI 属性。** `tests/test_window_resize.py:10` 先导入 `qt_test_support`（此时创建 QApplication），`:49-52` 再调用 `setHighDpiScaleFactorRoundingPolicy`/`setAttribute`，产生全量运行中的 "must be set before QCoreApplication is created" 警告。该设置无效但无害。修复：删除 `:11-14`、`:49-53`，由 `qt_test_support` 独占 Qt 初始化。

## 7. 潜在风险（详情）

### 7.1 P1（测试缺口已确认，危害在重构时出现）

#### TST-04 持久化格式测试自我引用，没有冻结的旧格式 fixture
- 证据：`tests/` 下没有任何非 `.py` 文件。所谓"旧版 v1 状态"测试用当前代码生成 fixture：`tests/test_cross_module_invariants.py:543` `compute_project_identity(...)`、`:545` 拼出状态文件名、`:564` `compute_basis_text_hash(...)`。`translation_state.py:163-188` 由 `sha256("media:{fp}")` 派生 `project_id`，一旦算法变化，用户的状态文件就找不到了，但测试用新代码重新计算 ID，照样通过。草稿直接持久化模型私有字典（`project_service.py:154` `"rows": self.model._data`），`:208` 遇到其他版本时静默返回 None。多轮/对比缓存（`project_service.py:325,393`）、`last_session.json`/`recent_tasks.json`（定义在视图模块 `task_creation_interface.py:75-76`）、`cache.db`（`database.py:47` 只有 `create_all`，没有迁移）都没有旧文件测试。
- 影响：重构可以改变 ID、key 或行结构，静默孤立或丢弃用户的状态、草稿与缓存，所有测试仍然通过。
- 建议：建立 `tests/fixtures/persistence/v1/`，放手写或采集的文件与写死的期望值：带已知媒体字节与期望 `project_id` 字面量的 `translation_state.<id>.json`、审校草稿、多轮/对比缓存、`last_session.json`、`recent_tasks.json`、Gap 记录、证据侧车、Agent manifest v2、SRT 布局缓存，以及一个按当前 schema 创建的 `cache.db`。全部经公开加载函数读取并断言结果。

#### TST-05 没有字幕格式的 golden 测试
- 证据：没有 fixture 文件；仅有的输出检查是 `test_transcription_progress.py:146-147`（数 `Dialogue:`）、`test_review_fixes.py:171`（以 `WEBVTT\n\n` 开头）、`test_failure_recovery.py:418`（数 ` --> `）。`ASRData.from_ass`、`to_lrc`、`from_youtube_vtt`、`read_srt_cues` 没有任何测试引用。`asr_data.py` 的行覆盖率随测试组合在 30%–73% 之间。
- 影响：时间戳格式、`\N` 处理、转义、布局顺序（原文在上/译文在上/仅原文/仅译文）、BOM 或行尾的变化不会被发现。
- 建议：对 `asr_data.py:525-1013` 的每个读写函数建立逐字节 golden 文件与读写往返测试，覆盖多行字幕、零时长、`<`/`&`、双语布局、YouTube VTT 与 ASS 样式。

#### TST-06 缓存 key 测试只断言"不相等"，并经由私有 `_get_key()`
- 证据：`tests/test_faster_whisper.py:192-201` `assertNotEqual(original, engine._get_key())`；`faster_whisper.py:1010-1029` 与 `segment_cache.py:113-130` 的 key 组成没有字面量测试；段缓存测试（`test_translation_core_v2.py:578-680`）覆盖内容与窗口失效，但从不改变模型、目标语言、服务、提示词、术语或温度；whisper_cpp、whisper_api、bcut、jianying、kuaishou 的 key 没有测试。
- 影响：调整 key 载荷的顺序会让所有用户的 ASR 缓存失效（重新占用 GPU）；漏掉一个字段会静默复用陈旧译文。两者都不会让测试失败。
- 建议：对一个固定配置把 key 固定为字面量；建立参数化矩阵，要求每个字段变化都改变 key；在引擎与 `BatchContextSnapshot` 上提供公开的 `cache_key()`。

#### TST-08 计划中的 UI/业务边界（应用服务层）几乎没有直接契约测试
- 证据：从未被任何测试引用的方法：`ReviewService` 的 `reject_corrected_rows`、`clear_review_notes`、`dismiss_item`、`dismiss_gap_cue`、`dismiss_review_items`、`undismiss_item`、`apply_agent_bundle`、`has_valid_agent_undo`、`undo_last_agent_bundle`；`ProjectService` 33 个可调用对象中的 25 个（含 `export_all_layouts_to_dir`、`save_review_state_only`、`link_media`、`resolve_media_path`、`discard_review_draft`、`reuse_loaded_project`、`load_or_run_shadow_verifier`）；`SubtitleEditService` 的 `insert_gap_cues`、`update_timing`、`auto_fix_timing_anomalies`、`apply_retranslate_result`。服务自身测试测得的覆盖率：project_service 49%、review_service 43%、subtitle_edit_service 50%；其余行为只能经由构造整个 `HomeInterface` 的 UI 测试到达。
- 影响：把逻辑从视图移出时，提供覆盖的 UI 路径随之消失，没有服务层测试补位。
- 建议：每个公开服务方法用一个 `SubtitleWorkspace` 而不构造视图进行测试；最近任务与上次会话的持久化先移到服务 API 后面并补测试。

#### TST-09 生产分句器没有行为测试，Benchmark 门禁不是可执行的门禁
- 证据：`split.py`（`SubtitleSplitter`，1,039 行）只有 `test_api_request_recovery.py:233-258` 一个测试，且只检查冷却时间与客户端关闭；其他地方都被 mock 掉（`test_review_fixes.py:130`、`test_phase3_integration.py:318`、`test_translation_workflow_improvements.py:203`）。`dp_segmenter` 只有 7 个手写样例，没有性质测试。`docs/asr_core_v2_plan.md:65`、`:113` 要求经 Benchmark 验证才替换生产分句，但 `scripts/eval_baseline.py:831`、`:846` 只在一致性检查失败时返回非零，指标从不参与门禁；基准输入只存在于被忽略的 `benchmarks/`（`baseline-START-606-C` 为 5,573 MB）。
- 建议：用假 LLM 客户端为 `split_subtitle`/`merge_short_segment` 写特征测试；为 `segment_evidence_dp` 写带种子的性质测试（文本守恒、有序不重叠、时长约束、保护岛不变、确定性、digest 不变）；在确认内容版权后把小型冻结证据（130–326 KB 的 `asr_evidence.json` 与 `.ja.srt`）提交为 fixture；新增 `scripts/benchmark_gate.py`，指标（CER、半覆盖、孤立片段、超长字幕）回退时以非零退出。

### 7.2 P2

#### TRN-03 重跑翻译或校正会覆盖未冻结的用户编辑；`protected_ids` 计算了但没有传给翻译器与校正器
- 置信度：中（实现已核实，预期语义需决策 D5）。复现：`B\repro_user_edited_overwrite.py`（`translated_text: LLM译文:おはよう | edit_origin: user_edited | review_status: pending`）。
- 证据：`pipeline_runner.py:233-241` 把 `edit_origin in ("user_edited","user_requested")` 的行算作受保护，但该集合只用于重复清理与分句边界（`:263,279,340`）；`:450-475` 调用 `create_translator(...)` 时不传 `frozen_segment_ids`（参数存在于 `translate.py:149,165,211`）；翻译器只保护"已冻结且已有目标语种译文"的行（`translate.py:206-232`），其余全部覆盖并保留 `user_edited` 来源（`translate.py:579`）；校正器只排除冻结与忽略行（`optimize.py:117`），会改写用户修正过的原文。在表格中直接输入译文会被冻结（`subtitle_table_model.py:592`），所以主要风险在于"用户改了原文但未冻结"与"冻结被解除"的行。
- 影响：用户在审校中修正了若干原文，修改术语后再点开始，原文修正被 LLM 改写，译文被覆盖，只留在状态的 `revision_history` 中；该行仍标为 `user_edited`，Agent 的保护（`agent_review/models.py:152-167`）此后保护的是 LLM 文本。
- 建议：把运行器的 `protected_ids` 作为 `frozen_segment_ids` 传给翻译器，并从校正器输入中排除；或在覆盖已编辑行之前请用户确认。前置测试：含一条用户编辑行的流水线测试。

#### TRN-07 单行回退链没有预算：模型持续返回不可用结果时，自动模式约每行 2.2 次请求
- 置信度：高。复现：`B\repro_fallback_amplification.py`（10 行一批，`skip_failed=True` 时共 22 次请求，全部跳过）。
- 证据：L1 失败后 `translate.py:1206` 发补丁请求；仍失败的行进入 `_translate_single`（`:1223-1225`），后者带上下文、不带上下文各试一次（`:1632-1645`）；之后仍错位的行再单独请求（`:1265-1269`）；自动模式强制 `skip_failed=True`（`pipeline_runner.py:371-372`）。
- 影响：配置错误或能力不足的本地模型处理 1,000 行视频，约 2,200 次请求后以全部跳过结束；每次请求还可能经历最多 4 次限流重试与 3 次瞬时错误重试。公益端点额度按运行计（TRN-12）。
- 建议：每批或每个任务设熔断，例如一批内连续 K 行单行回退失败后跳过该批剩余行；总回退请求数上限为行数的固定倍数。

#### TRN-08 Agent 自动应用：不可信字幕文本进入 Agent，`high` 结论（含删除）无需确认即执行，Agent 的"保留"看起来像人工审校
- 置信度：中。需决策 D6。
- 证据：manifest 携带原始行文本与上下文（`agent_review/models.py:288-293`）以及最多 2,000 字符的 `custom_prompt`（`packer.py:602,706`），交给可写文件的 Agent（codex `--sandbox workspace-write`，`cli.py:311`；agy `--mode accept-edits`，`cli.py:334`）；只有置信度控制自动应用（`applier.py:133`），包括 `delete`（`:205-206`）；撤销只有一级，任何后续编辑或保存后失效（`review_service.py:288-305`）；`is_row_protected_from_agent` 有意对带「人工试听存疑」备注的 `user_edited` 行放开保护（`models.py:164-166`），而约束 7 把 `user_edited` 禁令写成绝对的；`keep` 会丢弃待定的 `corrected_text` 并设 `review_status="reviewed"`，不修改 `edit_origin`（`applier.py:33-41,195-199`）。
- 影响：含注入指令的导入字幕或 ASR 输出可能诱导 Agent 返回高置信删除或替换并被批量执行；Agent 的 `keep` 把条目移出人工审校队列，行上没有来源记录。
- 建议：`delete`/`replace` 自动执行前需确认或设每批上限；在 `PROMPT.md` 中把不可信字段框起来并声明字幕文本只是数据；Agent 来源与人工 `reviewed` 分开记录（`keep` 也记为 `edit_origin="agent_reviewed"`）。

#### TRN-10 `create_subtitle_task` 可能令 `output_path == subtitle_path`，流水线覆盖自己的输入
- 置信度：中（工厂层已确认，界面触发路径未追踪）。复现：`B\repro_output_collision.py`（`movie.srt` 与 `movie.mp4` 同目录时两个分支都覆盖源文件）。
- 证据：`core/task_factory.py:207-230` 中暂存软字幕分支与无视频分支做了大小写不敏感的冲突改名，`is_soft and not staged` 分支与 `elif video_path:` 分支没有。
- 影响：布局为"仅译文"时，用户的原语言字幕被只含译文的内容替换。主工作流的源文件位于 work-dir，需要已知视频路径且输入恰为 `<视频名>.srt` 才会触发。
- 建议：所有分支使用同一冲突保护，或拒绝并询问；为各分支写参数化测试。

#### CON-05 `settings.json` 以截断后写入的方式保存，写入中途崩溃会静默重置全部设置
- 置信度：后果已复现，崩溃为模拟。复现：`D\repro_settings_truncation.py`（文件截断后重启 `openai_api_key=''`，再执行一次 `cfg.set` 后文件中已无该键）。
- 证据：qfluentwidgets `runtime\Lib\site-packages\qfluentwidgets\common\config.py:341-345` 用 `open(..., "w")` + `json.dump` 保存，`:366-370` 读取失败时静默使用 `{}`；`QConfig.set` 每次修改都保存，应用一次 Faster-Whisper 预设连续调用 10 次（`FasterWhisperSettingWidget.py:1000-1010`）。`last_session.json`/`recent_tasks.json`（`task_creation_interface.py:131,180-183`）与 `.txt`/`.json`/`.vtt` 导出（`asr_data.py:491-492,550-551,753`）用同样的写法。单实例互斥量按可执行文件路径与 `Local\` 命名空间区分（`single_instance.py:93-95`），两个 Windows 会话或经 `runtime\python.exe` 的开发运行可同时写同一个 `AppData`，后写者覆盖。
- 建议：在 `app/common/config.py` 中继承 `QConfig`，`save()` 改用 `atomic_write_json`（保留 `.bak`），`load()` 失败时回退到 `.bak` 并明确记录日志；其他 JSON 使用同一个辅助函数。

#### TST-15 共享的全局状态与计时断言造成顺序依赖和偶发失败
- 置信度：中。
- 证据：进程级的 `RateLimitRegistry._buckets`（`rate_limit.py:221`）只在 16 个构造 LLM 客户端的测试文件中的 4 个里重置，其余文件包括在补丁时钟下触发 429 的 `test_translation_workflow_improvements.py:591-630`，且 `https://api.example.com/v1` 被使用 9 次；`test_translation_core_v2.py:917` 修改 `cfg.target_language`，`:931` 在 `finally` 之外恢复；墙钟断言 `test_freeze_and_performance_fixes.py:177`（`< 0.12 s`）与 `:320`（`< 1.5 s`）；33 处 3–10 秒的真实线程等待。
- 建议：公共基类在 `setUp`/`addCleanup` 中重置 `RateLimitRegistry` 并快照 `cfg`；计时断言改为确定性检查（假时钟）；等待信号用带宽松超时的辅助函数，不用固定等待。

### 7.3 P3

- **ASR-10 DP 硬约束弱于约束 5，生产中 `protected_ids` 从未传给分句器。** `core/bk_asr/dp_segmenter.py:983-990` 用 `normalize_asr_text`（去掉空白与全部 Unicode 标点）比较文本，只要任一保护岛带 `preserved_text` 就整体跳过检查；`:517-520` 合并重叠保护岛时丢掉 `preserved_text`；`core/bk_asr/base.py:119-126` 调用 `apply_segmentation_backend` 时不传 `protected_segment_ids`。目前因为保护岛不可达而安全，一旦按计划传入保护 ID，岛内的人工文本会关闭检查，重叠岛会用原始词静默替换用户文本。建议：对每个可编辑片段与每个岛分别比较 `"".join(text.split())`；带 `preserved_text` 的岛不合并，改为回退。
- **ASR-11 缺失 `raw_evidence_digest` 时静默重建，加载时不校验完整性。** `asr_evidence.py:231-238`（`from_dict`）与 `:473-483`（`__post_init__`）在 digest 为空时重新计算；`ASREvidenceTrack.load`（`:689`）不调用 `verify_integrity`。篡改词后保留 digest → 不可靠；同样篡改并删除 digest → 可靠（`A\measure_digest_cost.py`）。48,000 词校验一次 0.13 秒，DP 投影会重复计算 3 次。建议：非空原始层缺 digest 时视为降级；在 `load()` 中校验一次并缓存结果。
- **ASR-12 FasterWhisper 缓存身份缺少部分输入；写缓存失败会让已完成的转录失败。** `faster_whisper.py:1010-1021` 的身份不含模型文件内容（只有名称）、Qwen 模型内容（只有路径）与 pykakasi 是否可用（`hallucination_filter.py:34-39` 的判定会因此不同）；`cache_manager.py:338-353` 先查后插且有唯一索引，`set_asr_result` 会重新抛出错误（`base.py:193` 未保护），重复插入、磁盘满或锁超过 15 秒都会把完成的 ASR 变成失败任务。建议：身份加入模型指纹（`model.bin` 的大小与修改时间）和核验环境标记；`set_asr_result` 改为 upsert，失败只记日志。
- **TRN-15 只在最终提交时检测冲突，可能丢弃整次运行的结果。** `pipeline_runner.py:225-228` 在开始时检查快照，`translation_state.py:812-814` 在提交事务内再次比较修订号。若期间另一个窗口、批量线程或第二个进程保存了同一项目，全部 LLM 结果在最后被丢弃（开启缓存时只留在段缓存中）。数据保持一致，但代价全部落在最后。建议：提交时在锁内重新加载状态，只合并 `row_version` 未变的行；或在阶段之间检查修订号并尽早失败。
- **CON-10 退出中断留下部分产物，一条关闭路径可能无限等待。** 解释器退出时仍在运行的 QThread 被放弃，其 `finally` 不执行（`D\repro_busy_qthread_exit.py`），遗留 `%TEMP%` 中的临时 wav（`transcript_thread.py:113-117,186-191`）、输出目录下 `.videocaptioner-*` 临时目录中的半成品视频（`video_utils.py:193-197`，Windows 上点号前缀不隐藏）、`caption-gap-*`（`gap_review_dialog.py:103`）。`view/transcription_interface.py:728-731` 在 GUI 线程上对每个视频信息线程 `thread.wait()`，而 `video_info_thread.py:41-48,129-136` 调用 ffmpeg 没有超时，网络共享卡住时窗口无法关闭；此时再次启动会因互斥量存在而静默退出（`single_instance.py:108-112`）。建议：启动时清理超过一天的上述临时项；视频信息的 ffmpeg 调用加超时（或使用带令牌的 `run_process`），`closeEvent` 中改为 `wait(2000)`。

## 8. 设计偏好（详情）

以下条目属于架构判断，不是对错问题。每条写明了它目前造成的具体代价，供负责人取舍。

### 8.1 P1（阻碍安全重构，且已产生具体缺陷）

#### ARC-01 同一行字幕有四份存储、三套字段命名，靠手工逐字段构造互相转换
- 置信度：高。需决策 D7。
- 证据：
  - 四份存储：(1) 字幕文件，不含 ID，每次加载由 `recover_segment_identities`（`segment_identity.py:204-313`，依次按 ID、时间轴 + 文本哈希、重叠度三轮匹配）重新关联；(2) 项目状态记录，`sync_from_segments`（`translation_state.py:686` 起）保存 `start_ms`、`end_ms`、`current_source_text`、`original_asr_text`、`translated_text`、`review_status`、`edit_origin`、`basis_*`、`row_version`、`row_content_hash`、`other_translations`、`revision_history` 等约 30 个字段，本身已是完整的行存储；(3) 审校草稿，直接序列化表格模型的私有字典（`project_service.py:154`）；(4) 证据投影 `subtitle_projection.cues[]`。
  - 三套命名：`ASRDataSeg` 属性（`text`、`translated_text`）；表格行字典（`original_subtitle`、`translated_subtitle`，`asr_data.py:607-608`、`:901-902`）；状态记录（`current_source_text`、`translated_text`）。
  - `ASRDataSeg`（`asr_data.py:199-228`）有 22 个字段，没有复制或替换方法；`app/` 中有 41 处 `ASRDataSeg(...)` 构造，分布在 18 个文件，每处自行决定带上哪些字段。
- 代价：漏传字段即静默丢数据（TRN-01）；分句、合并、重转录产生的新行只能靠启发式恢复身份（TRN-06、UIA-06）；保存需同时写字幕与状态，无法真正原子提交（CON-04）；"保存到哪里"的规则复杂，`resolve_save_target` 有 13 个返回分支（UIA-13），工作区还新增了 `record_reviewed_subtitle`、`_restore_srt_orientation`、`_legacy_reviewed_output` 来弥补字幕文件与项目状态的不一致。
- 建议（分步，保持旧格式可读）：
  1. 给 `ASRDataSeg` 增加 `copy_with(**changes)`（或改为 `@dataclass` 并使用 `dataclasses.replace`），把 41 处构造改为"复制后修改"；加一个测试，遍历构造参数做往返，保证新增字段被所有阶段保留。
  2. 定义唯一的行字典 schema 与转换函数（`row_to_dict`/`row_from_dict`），表格模型与草稿都经由它，不再直接序列化 `model._data`。
  3. 让项目状态成为行数据的权威来源，字幕文件只作为导出产物；加载外部字幕时显式"导入"一次并生成 ID。
- 前置条件：TST-04（状态与草稿 fixture）、TST-05（字幕格式 golden）。

#### UIA-11 约 2,460 行领域规则写在视图中，应用服务层被大量绕过
- 置信度：数字高，分类边界中。
- 证据（按方法人工分类，不含渲染与布局）：
  - `view/subtitle_review_interface.py` 约 1,558 / 4,395 行：Agent 编排与校验 350（`_agent_export_kwargs` 3331-3376、`start_agent_cli_review` 3387-3440、`import_agent_decisions` 3547-3594、`_adopt_selected_agent_advisory` 3641-3673）；重听/多轮候选与缓存 key 418（`_build_batch_relisten_candidates` 2914-3012、`batch_retranscribe_rows` 3046-3093、`_adopt_multipass_candidate` 2844-2889）；对比/Gap/Shadow 223；保存/发布/确认/加载 213；队列组成 144（`_include_agent_advisories` 1369-1412 在刷新时修剪 `workspace.agent_advisories`，`_merge_repetition_alerts` 1414-1441 与 `_filtered_items` 1443-1468 按中文消息前缀匹配）；行状态规则 143；重译 67。
  - `view/subtitle_interface.py` 约 560 行；`view/asr_review_interface.py` 约 342 行（`enter_from_transcription` 569-643、`_resolve_live_row` 970-999、`adopt_selected_candidate` 1078-1111）。
  - 绕过服务：`mark_rows_ignored`（2647-2680）与 `flag_rows_uncertain`（2699-2741）直接修改行字典、`dismissed_review_ids`、`agent_advisories`，由视图发出 `dataChanged`，不更新修订号；`SubtitleInterface.update_data` 直接写 `row["translation_language"]`（`subtitle_interface.py:1710`）；`TaskFactory.create_*_task(...)` 在 9 处被当作配置解析器。
  - 规则已分叉：ASR 页的 `_resolve_live_row` 拒绝冻结行，审校页的 `_editable_item_row`（3695-3709）不检查冻结；"带未翻译行继续"只在审校页（`_confirm_untranslated_rows` 4188-4219），批量流程拒绝它（UIA-05）。
- 代价：审校或发布行为的每次修改要在 2–3 个视图中重复；这些规则只能通过构造 4,000 行的控件来测试，现有测试都要构造 `HomeInterface`。
- 建议：`ReviewService` 增加 `mark_ignored`、`flag_uncertain`、队列组成（含建议、重复合并、资格判断）与统一的 `resolve_item_row(item)`；新建 `AgentReviewService`（导出参数、manifest 与范围校验、导入）、`RelistenService`（多轮 key、缓存、候选、释义复用）、`PublishService`（确认、发布、批量决定）；用 `ConfigSnapshot` 取代把 `TaskFactory` 当解析器。前置条件：TST-08。

#### ASR-03 四条并行的检测/核验/决策管线，基础函数复制粘贴且常量已经分叉
- 置信度：高。
- 证据：
  - 四条管线：ASR 内过滤（`hallucination_filter` + `faster_whisper._retranscribe_many`/`_verify_phrases_many`）；Gap 复查（`gap_review.find_speech_gaps` → `gap_verifier.review_japanese_gaps`）；单行重听（`row_retranscriber` 复用 `gap_verifier._whisper_clips`/`_qwen_clips`/`compare_readings`）；Shadow（`asr_verifier` + `asr_diagnostics`）。
  - VAD：`gap_review.py:93-124` 与 `asr_diagnostics.py:118-170` 是同一 webrtcvad 算法（30 ms 帧、420 ms 拖尾、360 ms 最短），只有前者限制 18 秒并检查取消。
  - 能量与增益：`gap_verifier.py:268`、`asr_diagnostics.py:81`、`asr_verifier._measure_open_wav_acoustics`、`gap_review.py:77` 四处实现，`33956.0`（−45 dBFS）粘贴了三次；送入 Qwen 前的增益，`gap_verifier.py:504-506` 与 `row_retranscriber.py:261-263` 最多 4 倍到 8,192 峰值，`asr_verifier.py:704` 用 `target_peak=26000, max_gain=6.0`；`qwen_runner.py:4-7` 声称与 `gap_verifier` 共用归一化，实际并非如此。
  - 切片有 7 种实现（`faster_whisper` 中 3 段内联 ffmpeg、`row_retranscriber._extract_row_clip`、`gap_verifier._write_clips`、`asr_verifier.verify_batch`、`gap_review_dialog.py:106` 的整轨提取，其参数与 `video2audio` 不同）；XXL JSON 词解析 4 种（缺失概率时一处默认 1.0、一处要求必须有）；字幕到词映射 3 种（±800 ms、±600 ms 与 `_repeat_cue_parts`）。
  - 短语表：可编辑、带指纹的目录之外，`gap_verifier.py:64-75` 与 `asr_verifier.py:86-99` 各有一份写死的列表，后者多两项；填充词正则只有 `asr_verifier.py:81` 含"ん"。
  - 读音相似度 3 种实现；生产过滤器读取 Shadow 模块的私有全局变量（`hallucination_filter.py:34-39` 使用 `asr_verifier._to_hiragana`、`_KAKASI_CONVERTER`）。
  - Qwen 目录常量出现在 `qwen_runner.py:28`、`gap_verifier.py:31`、`asr_verifier.py:76`；pykakasi 运行时在 `asr_verifier.py:112`、`asr_diagnostics.py:73` 经 `APPDATA_PATH` 定位，在 `qwen_gap_worker.py:11` 经 `parents[3]/AppData` 定位，设置 `VIDEOCAPTIONER_DATA_ROOT` 时两者不一致。
- 代价：同一 Qwen 读音"ありがとうございました"在 Shadow 中算作非实质内容，在 Gap 复查中只算风险提示；任何阈值修正要改 3–4 处；生产过滤依赖 Shadow 模块的内部实现。
- 建议：抽取共享模块 `audio_clips`（一个切片器、一个增益策略、一个指标函数）、`vad`、`xxl_words`（一个 JSON 解析器与返回词 ID 的映射器）、`readings`（假名转换与相似度）；静默短语并入短语目录；再把 Gap 复查改成接入 `VerificationDecisionEngine` 的 Detector。前置测试：对 `compare_readings`、`_assess_hallucination_risk`、`VerificationDecisionEngine.decide` 在固定输入上的输出做 golden 测试。

#### TST-07 测试绑定私有实现与导入绑定，生产代码已经为测试保留垫片
- 置信度：计数高，按领域的判断中高。
- 证据：529 个测试中 198 个（37%）访问应用定义的私有名称，共 617 处，最多的是 `_data`（160）、`_call_api`（19）、`_translate_single`（18）、`_local_worker`（18）、`_get_key`（17）、`_init_client`（16）、`_build_command`（15）；383 个字符串 `patch()` 中 294 个（77%）指向被测模块内部的导入绑定（如 `app.core.bk_asr.faster_whisper.subprocess.Popen`、`app.view.subtitle_review_interface.InfoBar.success`）；36 个 patch 指向按值复制的路径常量（`task_creation_interface.LAST_SESSION_PATH` 11 次）。生产垫片：`core/subtitle_processor/agent_reviewer.py:3` 自述保留"mock patch 目标"，`:101-109` 为此比较函数对象；`asr_data.py:176-177` 为让 `patch("app.config.CACHE_PATH")` 生效而延迟导入。
- 按领域：ASR 算法模块是行为契约（专属测试文件 0 处私有访问）；FasterWhisperASR 引擎、视图与组件、线程是内部实现的特征测试；翻译核心在线协议层检查行为，但入口全是私有方法。
- 代价：函数换模块后 `patch("old.module.X")` 报错（响亮但费时）；更糟的是旧模块仍导入 X 而新代码路径不再从那里查找时，patch 成功但不拦截任何调用，测试运行真实依赖（真实子进程或真实 LLM 端点，见 TST-14）。
- 建议：重构前先加注入点（LLM 客户端工厂、进程运行器、InfoBar/QMessageBox 通知器、路径提供者），在注入点上写新的契约测试，再迁移旧测试；旧 patch 目标仍是唯一覆盖时不移动代码；迁移完成后删除垫片。

### 8.2 P2

#### ARC-02（合并 TRN-11、UIA-12、ASR-08）core 依赖 Qt 与 GUI 配置；ASR 核心与翻译核心互相依赖
- 置信度：高。
- 证据：
  - 主审复核：导入 `app.core.subtitle_processor.pipeline_runner` 会加载 7 个 PyQt5 模块、97 个 qfluentwidgets 模块、`openai` 与 `app.common.config`；导入 `app.core.bk_asr.base` 会加载 `translation_state`。
  - `pipeline_runner.py:1-9` 的文档声明"无 Qt 依赖"；`:48` 只为纯字符串函数 `clean_subtitle_stem` 导入 `task_factory`，后者第 9 行在模块级导入 `cfg`；`common/config.py:6` 的 `import openai` 未被使用；`:372` 导入时即加载设置文件。
  - `translation_state.py:16` 导入 `QLockFile, QSettings`；`subtitle_media.py:8` 导入 `QSettings`；`subtitle_workspace.py:9` 是 `QObject`，并在 `:135-157` 构造 application 服务；`project_service.py:423,512` 导入视图模块。
  - `asr_data.py` 承载翻译依据逻辑（`compute_basis_status`、行哈希），`asr_evidence.py:34` 在导入时依赖 `translation_state`，形成 §3.5 中的 `bk_asr ⇄ subtitle_processor` 环；`BaseASR`（`base.py:47`）的构造函数为每个实例新建 `CacheManager`（新的 SQLAlchemy engine，`pool_size=5`，从不释放）并对整段音频求哈希，`gap_review_dialog.py:136` 与 `row_retranscriber.py:282` 只为调用 `_build_command` 就构造完整的 `FasterWhisperASR`（还会执行一次 `--help`）。
  - 视图与组件中 80 处外部 `._data` 访问；应用服务中 26 处读取、3 处赋值（`subtitle_edit_service.py:67,98,120`）；`main_window.py:93` 读 `batch_thread.current_tasks`，`:101` 调用 `_refresh_confirm_action_text()`。
- 代价：核心逻辑无法在无 GUI 的环境（命令行、CI、独立批处理进程）中使用和测试；测试隔离依赖导入顺序（TST-01）；Qt 语义渗入持久化层（`setStaleLockTime(0)`，CON-11）；ASR 与翻译核心无法独立修改；每次重听都打开一个不关闭的数据库连接池。
- 建议：
  1. `clean_subtitle_stem` 移到 `app/core/utils`；删除未使用的 `import openai`。
  2. 引入纯数据类 `ConfigSnapshot`，由组合根（`HomeInterface`、批量入口）从 `cfg` 生成后传入 `TaskFactory` 与流水线，core 不再导入 `app.common.config`（同时根治 UIA-07）。
  3. 文件锁与项目链接表放到小接口后面（锁用 `msvcrt`/`filelock` 实现，链接表用 JSON）。
  4. 应用服务在 `HomeInterface` 中构造并注入；最近任务与上次会话移到 `app/application/session_store.py`（原子写）。
  5. 翻译依据函数从 `asr_data.py` 移到 `segment_identity` 或独立模块，切断 `bk_asr → subtitle_processor`；`BaseASR` 的缓存改为懒创建；抽出纯函数 `XXLCommandBuilder(program_info, settings)`。
  6. 加架构测试：导入 `app.core.bk_asr.base` 与 `pipeline_runner` 后，`sys.modules` 中不得出现 `PyQt5.QtWidgets`、`qfluentwidgets`、`app.common.config`；core 不得导入 `app.view`、`app.components`、`app.application`。

#### ARC-04 核心编排集中在 400 行以上的函数中
- 置信度：高。
- 证据：`SubtitlePipelineRunner.run` 445 行（`pipeline_runner.py:164`），包含 6 个阶段、检查点、保护行、证据绑定、保存与清理；`_translate_chunk` 427 行（`translate.py:1016`）；`build_review_queue` 392 行；`segment_evidence_dp` 357 行；`asr_verifier.detect` 328 行；`filter_hallucinations` 255 行；`apply_agent_decisions_to_model_data` 249 行。全仓库 74 个函数超过 100 行，14 个超过 200 行。
- 代价：TRN-02（失败判定没有"本阶段尝试了哪些行"的概念）与 TRN-12（清理不在 `finally` 中、提交后仍响应取消）都源于阶段逻辑与事务边界混在同一函数里；单元测试只能整体运行 `run()`。
- 建议：流水线拆成阶段对象（`prepare → run → result`），由运行器统一负责检查点、取消、事务与清理，每个阶段返回 `attempted_keys`/`failed_keys`/`skipped_keys`；`_translate_chunk` 按"请求 → 校验 → 补丁 → 单行回退 → 后处理"拆分。前置条件：TST-08 的无头端到端测试与 LLM 协议契约测试。

#### TRN-09 三套异步写回守卫规则不一致；唯一实现约束 7 三重校验的函数只在测试中调用
- 置信度：高。依赖 D5、D6 的语义决策。
- 证据：状态级守卫 `translation_state.py:447-482` `can_apply_async_row_update` 检查 `state_revision`、冻结、`user_edited`、`row_version` 与内容哈希，调用方只有 `tests/test_cross_module_invariants.py:614-657`（主审复核）；`AsyncWriteGuard`（`subtitle_workspace.py:438-489`）检查项目代次、冻结、修订号、时间与内容哈希，不检查 `user_edited` 与磁盘 `state_revision`，重译与重转录使用它；Agent 用自己的匹配规则（`agent_review/models.py:179-212` `agent_live_row_key` 与 `is_row_protected_from_agent`）。三处行哈希辅助函数对空 `review_status` 的处理不同：`subtitle_workspace.py:58` 用 `""`，`models.py:106` 与 `translation_state.py:716` 用 `"pending"`。
- 代价：未来的异步写入者（如约束 7 的多模态 L3）面对三套规则；测试给人"三重校验已强制执行"的印象，生产实际不调用。
- 建议：保留一个守卫模块，合并内存修订号与状态级检查，只用一个哈希函数；删除 `can_apply_async_row_update`，或让重译与 Agent 回写经由它。

#### TRN-13 LLM 调用管道重复 6 次，有 4 种响应解析协议、5 种缓存 key 方案
- 置信度：高。
- 证据：凭据规范化、`OpenAI(...)` 构造与限流运行器分别出现在 `split.py:219-244`、`optimize.py:59-96`、`translate.py:683-733`、`review_assistant.py:888-963` 与 `:1095-1159`、`core/utils/test_opanai.py:19-33`；解析协议包括宽松的 `json_repair`（`optimize.py:335`、`review_assistant.py:977,1183`）、带重复 ID 检测的严格 `_batch_reply`（`translate.py:1533`）、`agent_review/cli.py` 的 `_extract_decisions_from_text`、`split.py` 的 `<br>` 文本协议；缓存 key 前缀有 `split-v2_`、`strict-ids-v2_`、`translation_revision: 7`、`v2.3-ordered-window`、review_assistant 的 `op`/`version`；`retry_times` 循环（默认 1）仍与 `LLMRequestRunner` 并存；`translate.py:9,16,17,21` 与 `optimize.py:11` 有未使用的导入。
- 代价：每个新的 LLM 功能都以略有不同的方式重新实现超时、重试、取消、JSON 修复与缓存 key；校正器宽松、翻译器严格的解析差异，是两个阶段失败方式不同（TRN-01、TRN-02）的原因之一。
- 建议：一个 `llm_client` 模块（凭据 → 客户端 → 运行器 → 响应解析器 → 缓存 key 构造器），所有调用方共用。

#### UIA-13 `SubtitleWorkspace` 是所有权模糊的共享可变状态
- 置信度：高。与 UIA-03、UIA-04 的缺陷直接相关。
- 证据：约 35 个公开属性、16 个信号，同时充当服务定位器（`subtitle_workspace.py:135-157`）。`set_processing`（`:258-264`）在已有持有者时静默忽略第二个持有者且无返回值；同名 `is_processing` 在第 3/4/5 页表示"任何页持有工作区锁"，在第 2/6 页是普通布尔值，`HomeInterface` 统一遍历两者；ASR 页从不获取锁，所以 `home_interface.py:338` 的 `is_processing_for(self.asr_review_interface)` 是死条件。`revisions_changed` 有 7 处发出、0 个监听者；`stale_write_rejected` 0 个监听者，被拒绝的异步写入除重译计数外从不显示；`structural_edit_occurred` 在修改之前发出。状态重复：媒体（`task.video_path`、`audition_media_path`、`pending_synthesis[0]`）、输出（`task.output_path`、`work_output_path`、`publish_output_path`、`pending_synthesis[1]`、`_reviewed_output_inputs[0]`）、语言（任务配置、工作区、`cfg`、逐行、项目状态，共 5 处）。`dirty` 由 10 个模块 34 处写入；草稿计时器由 6 个信号源驱动（`home_interface.py:150-157`），每次处理开始还会写一次完整的 `model._data` JSON（`:343-347`）。`SubtitleInterface` 通过私有命名的属性转发 10 个工作区属性（`subtitle_interface.py:209-278`），其中 `_audition_media_path`、`_gap_records` 在模块内无人使用。
- 代价：任何"当前项目是什么、谁在修改它"的问题都要读多个文件才能回答；状态不一致只能靠补丁修复。
- 建议：引入 `ProjectSession` 值对象（路径、媒体、任务快照、语言、模式），加载时整体替换，取代 `project_service.py:600-652` 的逐字段写入；唯一的获取接口为 `try_acquire_processing(owner) -> bool`；删除死信号与死属性；`structural_edit_occurred` 改在修改之后发出。

#### UIA-14 三个字幕页面有 24 对重复方法，部分已经分叉
- 置信度：高。
- 证据：相似度 ≥ 0.6 的同名方法 24 对，约 378 行，例如（SI = 翻译页，SR = 审校页，AR = ASR 页）：`_commit_subtitle_editor` SI:1387-1392 / SR:4034-4039（0.99）；`_set_persistent_error` SI:1060-1070 / SR:975-985（0.99）；`reject_corrected_rows` SI:2183-2203 / SR:3737-3752（0.98）；`on_export_all_layouts_clicked` SI:1573-1609 / SR:4138-4168（0.93）；`_on_retranslate_finished` SI:2317-2355 / SR:3801-3834（0.90）；`on_save_format_clicked` SI:1744-1792 / SR:4109-4136（0.87）；`show_context_menu` SI:2071-2151 / SR:4270-4347（0.69）；`_is_tab_sleeping` 有 3 份（AR:532、SI:801、SR:1116）。
- 已分叉的重复：Shadow 核验有 4 个入口、2 种线程模型（SR:1150-1169 异步线程；SR:2530、协调器的 `open_shadow_verifier_dialog`、AR:614 在 GUI 线程同步执行）；Gap 扫描有协调器模态对话框与 SR 内联线程两套流程，过期检查方式不同；"中文对比"有两套实现（SR:2324-2402 写入重听缓存并用 `workspace.custom_prompt_text`，AR:1127-1216 只保留在内存并回退到 `cfg.custom_prompt_text`）；SI 的 `confirm_and_proceed_to_synthesis`（1546-1568）没有未翻译检查、批量分支和仅字幕分支，在首页中因 `delegate_review_to_parent=True` 不可达；"打开文件夹"的平台相关代码有 4 份。
- 建议：抽出两页共同组合的 `SubtitleTableController`（编辑器提交、行操作、右键菜单、试听、错误横幅、导出与另存为）；Shadow、Gap 与对比统一经 `ReviewDialogCoordinator` 或 UIA-11 中的服务，使用同一种异步线程模型；删除 SI 中不可达的确认流程。

#### TST-12 测试按修复轮次组织，场景与夹具重复
- 置信度：高。
- 证据：10 个按修复/改进轮次命名的文件共 172 个测试（`test_audit_p1_p2_fixes`、`test_workflow_audit_fixes`、`test_review_fixes`、`test_freeze_and_performance_fixes`、`test_workflow_regressions`、`test_workflow_ux_optimizations` 等）；同一段 7 行首页断言出现在 `test_asr_review_workflow.py:104-110` 与 `test_subtitle_review_workflow.py:575-581`，后者名为 `test_home_has_five_steps_…`（:571）却断言 `count() == 6`；FasterWhisper 缓存 key 失效在 4 个文件中测试；`_IsolatedCase` 基类复制在 8 个文件中，`FakeTranslator` 3 份，`fake_create` 4 份；`test_agent_review_safety.py:16-18` 从另一个测试模块导入，使发现过程中同一模块以两个不同对象加载。
- 代价：一处行为变化要改 6–10 个测试文件；11 个超过 100 行的多场景测试失败时难以定位。
- 建议：建立 `tests/support/`（cfg 隔离基类、Qt 控件生命周期、假 LLM、假 ASR、媒体构造器）；新的契约测试按模块组织（如 `tests/contracts/test_<module>_*.py`）；逐步合并重复场景；测试模块之间不再互相导入。

#### TST-13 断言绑定 UI 文案与控件内部
- 置信度：高。
- 证据：112 个断言把控件文本与字面量比较，232 个断言检查控件状态，例如 `test_failure_recovery.py:409` `"继续翻译"`、`test_workflow_ux_optimizations.py:427-437` 固定全部导航标签、`test_frontend_upgrades.py:552` 断言完整提示文本；`test_subtitle_review_workflow.py:590` 的 `assertFalse(hasattr(..., "gap_review_button"))` 在属性改名后永远通过。
- 代价：改文案、国际化或调整布局会产生假失败；改名会让否定检查失效。
- 建议：断言状态、枚举与角色（按钮角色、`objectName`、模型角色）；保留少量针对集中文案表的"文案测试"。

### 8.3 P3

- **ARC-05（合并 UIA-17 与 TRN-13 的死代码部分）实验代码与废弃代码没有边界。** `acoustic_alignment_refiner.py`（1,368 行）在 `app/` 中无导入方，只被 `scripts/benchmark_phase3c1_acoustic.py` 与测试使用；`summarization.py` 无导入方，其 `__main__` 缺少必需参数；`kuaishou.py` 没有枚举入口却仍被 `transcribe.py:6`、`bk_asr/__init__.py:4` 导入；`SubtitleInterface.show_video_player`（`subtitle_interface.py:1947-1985`）无连接，是 `MyVideoWidget`（676 行）唯一的使用路径，而 `AuditionController.play_span` 每次仍发出 `signalBus.play_video_segment`；L3 复核只在 `tests/test_translation_core_v2.py:740` 开启；`SINGLE_TRANSLATE_PROMPT` 未使用；`subtitle_interface.py` 的 56 个 app 导入中 39 个未使用，`subtitle_review_interface.py` 74 个中 23 个；测试仍 patch 已失效的 `app.view.subtitle_interface.remember_media`（`test_subtitle_review_workflow.py:631`、`test_translation_workflow_improvements.py:331`），这些 patch 不拦截任何调用。建议：实验模块移到 `app/experimental/` 或在模块头部声明状态；删除死代码；失效 patch 改为 `app.application.project_service.remember_media`；两个对话框模块中的线程类移到 `app/thread/`。

- **CON-12 取消令牌是线程局部变量，不进入线程池与辅助线程。** `core/utils/cancellation.py:15` `_state = threading.local()`；`:86-89` 没有令牌时 `check_cancelled()` 什么也不做；`:101-107` 只有调用线程持有令牌时 `start_process` 才登记进程。线程池（`translate.py:188-191`、`optimize.py:100`、`split.py:248`）中的代码看不到令牌，翻译器另用一套停止机制（`translate.py:607-630`）。`translate.py:191` 注册的 `atexit.register(self.stop)` 在退出时来不及取消排队任务（Python 在 atexit 之前先 join 线程池工作线程）。目前线程池里没有子进程或 `check_cancelled` 调用，但今后在其中调用 `run_process`/`start_process` 将无法取消，也不会被孤儿进程追踪。建议：令牌改放 `contextvars.ContextVar`，通过 `contextvars.copy_context().run(fn)` 包装提交；处理器观察 `token.event` 而不是独立的 `_stop_event`；去掉逐实例的 `atexit` 注册。
- **UIA-16 退出时的保存决策写在 `MainWindow`，并为测试替身做分支。** `view/main_window.py:165-218`：`_save_workspace_for_exit` 以未绑定方法形式调用（`:187,218`），`isinstance(self, QWidget)` 为假窗口切换父对象（`:167,190`），测试直接调用 `MainWindow._confirm_subtitle_close(fake_win)`（`test_application_services.py:285,315`、`test_workflow_ux_optimizations.py:99-214`）；路径选择读取 `dirty`、`review_metadata_dirty`、`editing_source_subtitle` 三个视图标志，UIA-03 正是经此影响退出保存。建议：新增纯函数 `ProjectService.exit_plan(busy, has_draft) -> ExitPlan`（保存源文件 / 保存主输出 / 只保存元数据 / 只写草稿）与 `HomeInterface.prepare_exit(choice)`，`MainWindow` 只负责显示对话框。
- **ASR-15 上游云端引擎仍接入且带有遗留缺陷；KuaiShou 是死代码。** B、J 接口在 `transcribe.py:33-40` 接入；`bcut.py:163-167` 轮询 500 × 1 秒且忽略失败状态，随后直接 `json.loads(task_resp["result"])`；`jianying.py:102` 只查询一次结果不轮询；`jianying.py:148` 在偶数年把 MAC 派生的设备 ID 发给第三方签名服务器（`:168`）与字节跳动接口；三个云端引擎都把整个 WAV 读入内存（`BaseASR.requires_audio_bytes` 默认为真），以 `audio.mp3` 的名义上传 16 kHz WAV；WhisperAPI 请求会让取消最多阻塞 120 秒。建议：按 D2 决定去留。保留则加入失败状态轮询、流式上传并去掉 MAC；删除 `kuaishou.py`。

## 9. 修复路线图

每一步都先写会失败的测试，再修改代码。阶段之间的依赖必须遵守；同一阶段内的条目可以并行。

### 阶段 0：安全网与仓库卫生（不改变产品行为）

| 步骤 | 内容 | 条目 | 验收标准 |
|---|---|---|---|
| 0.1 | 由负责人把隔离基础设施与启动器依赖作为单独提交加入版本控制，其余改动按主题分批提交 | TST-01 | 全新克隆中 `app/config.py` 支持 `VIDEOCAPTIONER_DATA_ROOT`，启动器可导入 `app.single_instance` |
| 0.2 | 添加 `.gitattributes` 并单独提交 `git add --renormalize .` | TST-10 | `git -c core.autocrlf=false diff --stat` 与默认结果一致 |
| 0.3 | 测试可移植：去掉对 `_staging/`、`benchmarks/`、写死 ffmpeg 路径的依赖；二进制与 GPU 相关测试加 `skipUnless`；UI 测试替换 `_show_model_manager`；测试运行脚本带超时 | TST-02、TST-03 | 干净副本运行全量：0 个错误、0 个挂起，每个跳过都有明确原因 |
| 0.4 | 隔离补全：重定向 `LOCALAPPDATA`/`APPDATA`/`TEMP`；socket 守卫；可选库显式 skip；守卫测试 | TST-14、TST-01 | 全量运行前后用户目录的文件列表一致；任何非回环连接都使测试失败 |
| 0.5 | `tests/support/`：cfg 快照基类、`RateLimitRegistry` 重置、假 LLM 客户端、假 ASR 引擎、媒体构造器 | TST-12、TST-15 | 新测试只依赖 support 与公开 API |
| 0.6 | `requirements.txt`、Windows CI、`TESTING.md` | TST-11 | CI 通过 |

### 阶段 1：P0/P1 安全与数据丢失（改动小）

| 条目 | 改动要点 | 前提 |
|---|---|---|
| CON-01 | 删除 `exec` 通道；检查受开关控制且默认关闭；去掉 `tdid`；`force_update` 只提示 | D1 |
| CON-03 | 启用证书校验；固定 SHA-256，在改名、解压、执行之前校验 | — |
| ASR-01 | 独立转录不再覆盖已有文件 | D3 |
| CON-07 | 删除启动器中的 `app*.pyd` 清理循环 | — |
| UIA-10 | 调整默认值；对比与重听在 LLM 未配置或为公益端点时本地回退；Google 改为 https | D2 |
| CON-02 | `SystemExit` 改为领域异常；`cancellable_run` 兜底 `BaseException`；批量看门狗 | — |

### 阶段 2：P1/P2 正确性缺陷

| 组 | 条目 | 改动要点 |
|---|---|---|
| 项目切换协议 | UIA-01、UIA-02、UIA-08 | `project_about_to_change` 信号；`update_all` 改为模型重置；统一的 `WorkflowGuard`；后台阶段完成时不自动切换项目 |
| 行字段保持 | TRN-01、UIA-06、TRN-04 | 引入 `ASRDataSeg.copy_with`（ARC-01 第 1 步）并修复校正与合并；旧冻结行推断语种 |
| 失败语义 | TRN-02、TRN-07、TRN-14、CON-06 | 按实际尝试的行判断全部失败；回退预算；缓存写失败不影响结果；`Retry-After` 上限 |
| 生产判定回到门禁内 | ASR-02、ASR-04 | Qwen 交叉核验改为 Shadow 或默认关闭（D4）；持久化 VAD 区间与 Shadow 报告 |
| 保存与恢复 | CON-04、CON-05、CON-08、CON-11 | `os.replace` 重试与可恢复的提交顺序；设置文件原子写；退出草稿定稿；锁过期与损坏隔离 |
| 工作流语义 | UIA-03、UIA-04、UIA-05、UIA-07 | 源文件编辑归属项目；只由显式编辑标脏；批量交接传递用户决定；工作流配置快照 |
| 缓存一致性 | ASR-05、TRN-05、ASR-07 | 修正 key；角色预设进入 key 或命中后重新校验；证据侧车迁出审计目录 |
| 身份稳定 | TRN-06 | 只切分原始 ASR 输入；保存时清理孤立记录 |
| 需先决策 | TRN-03（D5）、TRN-08（D6） | 按决策实施 |

### 阶段 3：契约安全网（阶段 4 的前置条件）

| 契约 | 条目 | 要求 |
|---|---|---|
| 持久化 fixture：状态 v1、草稿 v1、多轮/对比缓存、`last_session.json`、`recent_tasks.json`、Gap 记录、证据侧车、Agent manifest、`cache.db` | TST-04 | 期望值为字面量，包括 `project_id` |
| 字幕格式 golden：4 种布局 × SRT/VTT/ASS/JSON/TXT/LRC 写出，读入往返 | TST-05 | 逐字节比较 |
| 缓存 key golden 与字段矩阵 | TST-06 | 通过公开的 `cache_key()` |
| 服务层契约：`ProjectService`、`ReviewService`、`SubtitleEditService`、`SubtitleWorkspace` | TST-08 | 不构造任何视图 |
| 无头端到端：假 ASR → 假 LLM → 保存 → 发布；批量完整流程一次 | TST-08 | 断言磁盘文件与项目状态 |
| 分句器行为测试、DP 性质测试、可执行的 Benchmark 门禁 | TST-09 | 指标回退时非零退出 |
| 注入点：LLM 客户端工厂、进程运行器、通知器、路径提供者 | TST-07 | 新测试不 patch 模块内部导入 |
| 架构测试（导入约束） | ARC-02 | 见 ARC-02 建议第 6 点 |

### 阶段 4：结构重构（按顺序）

1. **ARC-02 分层**：迁移 `clean_subtitle_stem`；注入 `ConfigSnapshot`（同时根治 UIA-07）；锁与链接表接口化；服务在组合根构造；`session_store`。
2. **ARC-01 行数据模型**：统一行 schema 与转换层；项目状态成为权威来源（D7）。
3. **ARC-04、TRN-13、TRN-09**：流水线阶段化；统一 `llm_client`；统一写回守卫。
4. **ASR-03**：抽取 `audio_clips`、`vad`、`xxl_words`、`readings`；Gap 复查作为 Detector 接入 `VerificationDecisionEngine`。
5. **UIA-11、UIA-13、UIA-14、UIA-16**：扩展 `ReviewService`；新增 `AgentReviewService`、`RelistenService`、`PublishService`、`SubtitleTableController`、`ProjectSession`、`exit_plan()`。
6. **ARC-05、ASR-15、ARC-03**：实验代码归位，删除死代码与失效 patch；按 D2 处理云端引擎；更新设计文档。

每一步的验收：阶段 3 的契约测试全部通过且期望值未被修改；架构测试通过；全量测试在干净副本中通过。

## 10. 已核查且无需处理的部分

实施时不必重复检查以下内容：

- **ASR**：`video2audio` 经 `run_process` 每 0.2 秒检查取消并整树终止；XXL 进程登记到令牌，OOM 重试前删除不完整输出，进度解析只依赖 ASCII 标记。文本缓存与证据缓存共用 `(cache_key, asr_type)`，完整性校验失败时降级为只用文本。原始层不可变（冻结数据类与元组），精修器与核验器返回新轨道。默认路径下 ASR 提取与 Gap 复查提取的 16 kHz WAV 逐字节相同。legacy 与 dp_experimental 之间切换会复用原始缓存，DP 失败带原因回退。`docs/code-recheck-followup.md` 第 1、6 项（多行 SRT、带样式 VTT）已修复。
- **翻译**：回退路径中的取消（第 3 项）已修复，取消后 0 次新请求；校正阶段保留译文（第 2 项）已修复；手动模式下校正全部失败会报错且不写输出（第 4 项的手动部分）；`ERROR` 与空回复按缺失处理；关闭分句时不再要求 LLM。LLM 翻译时跳过校正阶段在设置页与翻译页均有提示（`setting_interface.py:123-128,663-666`、`subtitle_interface._update_optimize_hint`）。检查点 `matches()` 比较路径、完整 `SubtitleConfig` 与逐行签名；续跑时重新读取项目上下文。插入一行后分块边界能重新同步（95% 窗口复用）。限流按（端点、密钥）分桶，401/403/404 视为致命，传输错误不会转成单行重试。
- **Agent CLI**：命令为参数列表，从不使用 `shell=True`；`.cmd`/`.bat` 经环境变量间接传参并拒绝引号与换行；超时经轮询的 `run_process` 并整树终止；决策解析校验 `schema_version`、`batch_id`、唯一 ID 与字符串类型，未知动作降为 `needs_human`；行按 `segment_id`、时间、文本与哈希匹配后才应用；清理包目录时跳过符号链接。
- **持久化与并发**：状态、证据、Gap、草稿与 SRT/ASS 写入均为临时文件 + fsync + `os.replace`，磁盘满时原文件不受影响；`QLockFile` 能回收死进程的锁；没有发现同一项目锁的嵌套获取；批量与交互写同一项目时，后写者得到 `StateConflictError` 而不是覆盖；草稿失效判断包含状态名、修订号与文件时间戳。SQLite 使用短生命周期会话、`check_same_thread=False`、WAL、`busy_timeout=15000`，额度更新为原子 upsert。`SubtitleThread.stop()` 从 GUI 线程关闭 `_db_manager` 是无害的（工作线程只在公益端点检查时使用数据库）。`_open_batch_item_in_review` 在 GUI 线程读取 `current_tasks` 是安全的，因为只有 GUI 线程修改该字典。工作线程只发信号，不直接访问控件。
- **UI**：重译与重转录结果经 `validate_write_guard` 回写；协调器在模态对话框返回后重新检查路径与处理状态；所有页面级加载在工作区锁被持有时拒绝切换项目；`load_subtitle_project` 切换前写草稿，写不了就抛 `DraftSaveError`（未提交的编辑器文本除外，见 UIA-01）；退出自动保存失败时回到提示框；审校页与 ASR 页的对比、Shadow 工作线程按项目代次校验结果。`dpiScale`、`language` 在启动时生效，`hallucination_*` 设置由 `hallucination_filter_values()` 动态读取，都不是死配置。
- **测试**：37 个导入 `app.*` 的测试模块都在首次导入 app 之前导入隔离模块；所有 `patch(...).start()` 都有对应的 `stop()` 或 `addCleanup`，132 个字符串 patch 目标都能解析；没有测试模块在 `qt_test_support` 之前创建 QApplication；15 个 `scripts/*.py` 都能在当前 API 下导入；没有二进制文件或用户数据被纳入版本控制（`_pystand_static.int` 是有意跟踪的启动脚本）。

## 附录 A：主审独立复核记录

| 结论 | 复核方式 | 结果 |
|---|---|---|
| CON-01 | 通读 `version_manager_thread.py`、`main_window.py`；全库搜索 `checkUpdateAtStartUp`、`exec(` | 确认；`exec(` 只出现在 `version_manager_thread.py:109` |
| ASR-01 | 阅读 `task_factory.py:130-142`、`transcript_thread.py:153-161`；`git show HEAD` | 确认，HEAD 已存在 |
| TST-01 | `git status` 未跟踪文件；`git show HEAD:app/config.py`、`HEAD:tests/qt_test_support.py`；启动器 diff | 确认 |
| UIA-01 | 阅读 `subtitle_table_model.py:575-600`、`:744-773` | 确认机制，HEAD 已存在 |
| UIA-02 | 通读 `home_interface.py` | 确认 |
| TRN-01 | 阅读 `optimize.py:505-544` 与 `ASRDataSeg.__init__`；`git diff` 确认 `optimize.py` 未改动 | 确认，HEAD 已存在 |
| ASR-02 | 阅读 `faster_whisper.py:790-822`、`hallucination_filter.py:545-567`；`git diff HEAD` | 确认，工作区新增 |
| CON-02 | 搜索 `jianying.py` | 确认 |
| CON-03 | 搜索 `file_download_thread.py`、`WhisperCppSettingWidget.py` | 确认 |
| UIA-10 | 阅读 `config.py` 默认值、`review_assistant.py:864-890`、`translate.py:1740,1951` | 确认 |
| TST-02 | 搜索测试中的 `_staging`、`benchmarks`、`resource/bin`；阅读 `FasterWhisperSettingWidget.py:686-692,1020-1023` | 依赖确认；挂起未由主审复现 |
| TRN-02 | 阅读 `pipeline_runner._stage_skips`、`optimize.py:117` | 确认机制 |
| TRN-03 | 搜索 `frozen_segment_ids`、`protected_ids`；阅读 `translate.py:204-235` | 参数未传确认；语义待决策 |
| TRN-05 | 搜索 `segment_cache.py` 的 key 字段 | key 中没有角色预设，确认 |
| TRN-14 | 阅读 `translate.py:1754-1790`、`:1898-1908` | 确认 |
| UIA-03 | 阅读 `home_interface.py:505-515`、`main_window.py:165-172` | 确认 |
| UIA-05 | 阅读 `subtitle_review_interface.py:4221-4241`、`batch_process_thread.py:531-552`；搜索调用方 | 确认 |
| CON-04 | 阅读 `translation_state.py:252-295`、`:799-822` | 提交顺序确认 |
| CON-06 | 搜索 `rate_limit.py`；`git diff HEAD` | 确认，HEAD 已存在 |
| CON-07 | 通读 `_pystand_static.int` | 确认 |
| ASR-05 | 搜索 `whisper_api.py`、`base.py` | key 计算早于提示词改写，确认 |
| ARC-01 | 统计 `ASRDataSeg(` 构造点；列出 `sync_from_segments` 写入的字段 | 41 处 / 18 个文件；约 30 个字段 |
| ARC-02 | 在临时数据根下独立执行导入检查；AST 依赖分析 | 7 个 PyQt5 模块、97 个 qfluentwidgets 模块、`openai`、`cfg`；`bk_asr.base` 加载 `translation_state` |
| ARC-03 | 搜索 `knowledge_injected`、`can_apply_async_row_update`、`vad_speech_spans=` | 0 处；仅测试调用；构建时恒为空 |
| 全量测试 | 本机 `-m unittest discover -s tests -t .` | 529 个测试，99.9 秒，全部通过 |

其余结论来自切片审计的代码阅读与复现脚本，主审核对了引用位置与描述的一致性，未逐一重新执行。

## 附录 B：复现脚本索引

位于 `C:\Users\12733\AppData\Local\Temp\vc_audit\`（仓库外，未纳入版本控制）。每个脚本使用独立的 `VIDEOCAPTIONER_DATA_ROOT`，不联网。

| 目录 | 脚本 | 对应条目 |
|---|---|---|
| `A\` | `repro_transcript_overwrite.py`、`repro_whisper_api_cache.py`、`repro_jianying_systemexit.py`、`repro_systemexit_qthread.py`、`repro_shadow_missing_speech.py`、`repro_audit_dir_mix.py`、`repro_srt_vtt.py`、`measure_digest_cost.py` | ASR-01、ASR-05、CON-02、ASR-04、ASR-07、ASR-14、ASR-11 |
| `B\` | `repro_optimizer_fields.py`、`repro_total_failure_frozen.py`、`repro_user_edited_overwrite.py`、`repro_legacy_frozen_overwrite.py`、`repro_cast_cache_stale.py`、`repro_resplit_churn.py`、`repro_fallback_amplification.py`、`repro_output_collision.py`、`repro_qt_deps.py`、`repro_cancel_fallback.py`、`repro_chunk_cascade.py` | TRN-01、TRN-02、TRN-03、TRN-04、TRN-05、TRN-06、TRN-07、TRN-10、ARC-02；后两个证明对应问题已修复 |
| `C\` | `repro_editor_cross_project_smart.py`（及 `_resetfix` 变体）、`repro_busy_matrix.py`、`repro_batch_paths.py`、`repro_source_flag_tab_switch.py`、`repro_dirty_on_error.py`、`repro_batch_handoff.py`、`repro_merge_gap.py`、`repro_cfg_midrun.py`、`repro_smart_silent_stall.py`、`repro_defaults.py` | UIA-01、UIA-02、UIA-03、UIA-04、UIA-05、UIA-06、UIA-07、UIA-08、UIA-10 |
| `D\` | `repro_systemexit_transcript.py`、`repro_systemexit_atexit.py`、`repro_partial_commit.py`、`repro_replace_while_open.py`、`repro_settings_truncation.py`、`repro_retry_after.py`、`repro_pyd_cleanup.py`、`repro_draft_exit.py`、`repro_atexit_kill.py`、`repro_busy_qthread_exit.py`、`repro_lock_and_corrupt_state.py` | CON-02、CON-04、CON-05、CON-06、CON-07、CON-08、CON-09、CON-10、CON-11 |
| `E\` | 静态分析与覆盖率脚本（`analyze_tests.py`、`patch_targets.py`、`private_access.py`、`trace_cov.py` 等） | TST-04 至 TST-15 的统计数字 |

五个切片的原始报告（`A_asr_core.md` 至 `E_tests.md`）也在该目录中，包含本文省略的细节。
