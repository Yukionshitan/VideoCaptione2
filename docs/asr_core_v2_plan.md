# VideoCaptioner ASR Core v2 与长期知识引擎优化规划

> 版本：`v2.0-locked-constraints`
> 日期：2026-11-25
> 战略原则：**冻结 Translation Core v2.2 主链路，向上游构建 ASR Core v2 提高原始字幕与时间轴质量，向下游通过多模态 L3 与受控长期知识引擎降低人工审校成本。**
> 授权原则：参考 FineSub 等外部项目的算法思想后独立设计与实现，严禁复制 GPL 代码。
> 实证原则：**所有性能增益、准确率提升与阈值配置均以离线 Benchmark 实测为准，不得将未经实测的估计描述为已验证结论。**

---

## 一、固化的 10 项不可突破架构约束

### 约束 1：冻结 Translation Core v2.2 主链路
- 除已确认的正确性 Bug 修复和最小必要接口扩展外，**不重构**现有的字幕稳定身份（[segment_identity.py](file:///d:/VideoCaptioner/app/core/subtitle_processor/segment_identity.py)）、两层单条缓存（[segment_cache.py](file:///d:/VideoCaptioner/app/core/subtitle_processor/segment_cache.py)）、状态机持久化（[translation_state.py](file:///d:/VideoCaptioner/app/core/subtitle_processor/translation_state.py)）和翻译核心协议（[translate.py](file:///d:/VideoCaptioner/app/core/subtitle_processor/translate.py)）。
- 任何上游 ASR 升级与下游复核扩展均通过独立数据轨或受控只读接口接入，禁止破坏既有数据结构与项目状态兼容性。

### 约束 2：`ASREvidenceTrack` 三逻辑层次与血缘映射
- 在 [asr_evidence.py](file:///d:/VideoCaptioner/app/core/bk_asr/asr_evidence.py) 中定义独立的 `ASREvidenceTrack`，严格划分为三个逻辑层次：
  1. **不可变原始证据层（`raw_evidence`）**：记录主 ASR 原始词流（`words[]`）、原始段级声学指标（`raw_segments[]`）、原始 VAD 语音区间（`vad_speech_spans[]`）与原始字幕摘要（`raw_srt_sha256`）。一次生成后不可修改，并附带 `raw_evidence_digest` 校验完整性。
  2. **派生验证证据层（`derived_verification`）**：记录幻觉过滤决策（`decisions[]`）、既有边界精修事件（`refinement_events[]`）、通用异构取证记录（`verifier_evidence[]`）以及经筛选/采纳的有效词 ID 列表（`effective_word_ids[]`）。
  3. **字幕投影层（`subtitle_projection`）**：记录最终呈现字幕行（`cues[]`），包含 `cue_index`、绑定后的 `segment_id`、显示起止时间、`timing_origin`、`alignment_status` 及向原始证据溯源的 **`source_word_ids[]`** 血缘映射。
- 顶层元数据强制包含：`evidence_schema_version`、`evidence_version`、`asr_run_id`、`audio_sha256`、`audio_crc32`、`config_hash`、`cache_key`、`timing_origin`。每个原始词强制拥有唯一 `word_id`（格式 `{asr_run_id}:w:{index:06d}`）。

### 约束 3：ASR 缓存完整证据恢复与时间戳可信分级
- ASR 缓存不仅缓存最终字幕文本，还必须通过独立持久化通道（`ASREvidenceCache` SQLite 表及侧车原子 JSON 备份）保存并完整恢复 `ASREvidenceTrack`（保留同一 `asr_run_id`、`word_id`、`raw_evidence`、`derived_verification` 与 `subtitle_projection`）。
- 严格区分三种时间戳来源（`timing_origin`）：
  - `real_word_timestamp`：来自 ASR 引擎真实输出的词级对齐时间戳（如 Faster-Whisper XXL `--word_timestamps true` JSON、带真实词级数组的 API/云端引擎）；
  - `estimated_timestamp`：基于句级时间按字符/音素比例插值估算的伪词级时间戳（如 [ASRData.split_to_word_segments](file:///d:/VideoCaptioner/app/core/bk_asr/asr_data.py)）；
  - `unknown_timestamp`：无词级元数据或来自历史旧缓存条目的降级结果。
- **硬性禁止**：任何声学覆盖率分析、对齐异常检测或基于词级停顿的可靠性判定，**严禁将 `estimated_timestamp` 或 `unknown_timestamp` 视作可靠声学证据**（通过 `is_reliable_word_timing()` / `require_reliable_word_timing()` 强制门禁）。
- 旧版本遗留的纯文本 `ASRCache` 缓存记录必须向后兼容读取，恢复时显式标记 `timing_origin = "unknown_timestamp"` 与 `legacy_cache_degraded = True`，绝不伪造词级时间戳。

### 约束 4：ASR Core v2 目标生产执行顺序
目标流水线严格按以下单向顺序执行（避免多次拆并导致身份漂移）：

```text
原始识别 (raw_evidence, 不可变)
  ↓
异常检测 (AnomalyDetector: gap / hallucination / repetition / language / weak_speech / alignment_anomaly)
  ↓
异构取证 (DualModelVerifier: Whisper 无上下文 + Qwen3-ASR 独立取证 -> derived_verification)
  ↓
已采纳有效词流 (effective_word_ids, 保持 word_id 血缘)
  ↓
全局 DP 统一分句 (subtitle_projection, 绑定 source_word_ids)
  ↓
稳定字幕身份建立 (segment_id 首次落盘；已冻结行严禁后台自动拆并)
  ↓
Translation Core v2.2 翻译与人工审校
```

> **阶段纪律**：在 Phase 0（当前阶段）仅完成证据持久化、缓存恢复、正确性 Bug 修复与跨模块测试锁定，**暂不修改现有生产分句逻辑与 Qwen 自动采纳规则**。

### 约束 5：全局 DP 分句的软硬约束分层与实验标定
- **硬约束（绝不违反）**：
  - 字符级文本保真断言（`"".join(output) == "".join(input)`，失败必须回退）；
  - 已冻结/人工编辑边界（`protected_ids`）绝对保护，禁止后台自动拆并；
  - 时间轴单调合法性（`start_ms < end_ms`、非倒序、非异常重叠）。
- **软惩罚（参与联合代价寻优，不写死为不可绕过硬切）**：
  - 日语/多语种语言学约束（行首助词、接尾辞、促音、片假名词内部、连用形等优先设为高权重软惩罚而非一刀切失败，防止无合法切点时退化为超长句）；
  - 时长 $C_{\text{duration}}$、字数/阅读速率 $C_{\text{length}}$、停顿 $C_{\text{pause}}$、对齐可靠度 $C_{\text{alignment}}$ 与语义 $C_{\text{semantic}}$ 的联合代价：

$$C(i, j) = C_{\text{duration}} + C_{\text{length}} + C_{\text{semantic}} + C_{\text{pause}} + C_{\text{alignment}}$$

- **实验标定要求**：所有权重与阈值必须参数化并经固定离线 Benchmark 标定验证，未通过对照实验前不替换现有默认生产分句器。

### 约束 6：`ASRVerifier` 扩展 `alignment_anomaly` 与 Shadow Mode 准入
- 将现有 [gap_verifier.py](file:///d:/VideoCaptioner/app/core/bk_asr/gap_verifier.py) 演进为 `Detector → Verifier → Decision Engine` 三段解耦架构，输出统一证据对象 `ASRVerificationEvidence`。
- 新增 **`alignment_anomaly`** 检测类别，并明确区分三类根本问题：
  - `missing_speech`（漏识别：VAD 语音区间未被有效词覆盖，包括句间空档与句内差集 $G_{\text{suspect}} = V_{\text{speech}} \setminus \bigcup W_i$）；
  - `recognition_error`（识别错误：幻觉、复读退化、语种漂移、耳语漏听/低置信分歧）；
  - `alignment_anomaly`（对齐错误：词级时间戳塌陷、单字异常拉伸吸收长静音、起止时间与声学包络严重错位）。
- **Shadow Mode 默认运行**：新检测与异构取证规则上线初期默认仅以 **Shadow Mode** 写入 `derived_verification.verifier_evidence` 与离线评测报告，**不自动改写正式字幕、不改变现有 Qwen 自动采纳规则**；仅在离线评测证明误改率与净收益达标后，才允许按类型逐步开放人工采纳入口。

### 约束 7：多模态 L3 三重并发/版本联合校验
- 扩展 [translate.py](file:///d:/VideoCaptioner/app/core/subtitle_processor/translate.py) 现有 L3 钩子支持按需音频片段复核（仅针对 L2 高风险及双模型分歧行；Phase 0 不引入新的多模态 API 依赖）。
- 任何异步/延迟写回（含未来多模态 L3）必须同时通过**三重联合校验**才允许提交，任一校验不通过即放弃写回并记录冲突：
  1. **单行内容哈希（`row_content_hash`）**：校验目标行当前的 `text + corrected_text + translated_text + review_status` 与发起复核时的快照完全一致；
  2. **行版本（`row_version`）**：校验 `ProjectTranslationState` 中该 `segment_id` 的单行递增版本号未前进；
  3. **状态文件事务版本（`state_revision`）**：在 `QLockFile` 事务锁内校验磁盘 `state_revision` 未被其他操作推进。
- **绝对禁令**：严禁覆盖 `review_status == "frozen"`、`edit_origin in ("user_edited", "user_requested")` 行及不可变 `original_asr_text`。

### 约束 8：多语种历史定稿保留与独立 `basis_status`
- 在 [asr_data.py](file:///d:/VideoCaptioner/app/core/bk_asr/asr_data.py)、[segment_identity.py](file:///d:/VideoCaptioner/app/core/subtitle_processor/segment_identity.py)、[translation_state.py](file:///d:/VideoCaptioner/app/core/subtitle_processor/translation_state.py) 与 [subtitle_interface.py](file:///d:/VideoCaptioner/app/view/subtitle_interface.py) 中引入独立的 **`basis_status`** 字段，明确表达译文与当前原文的依据状态：
  - `aligned`：译文依据哈希与当前原文一致；
  - `proposed_correction`：译文基于待审校的 `corrected_text` 生成；
  - `source_changed`：当前原文已变化，与生成该语种译文时的 `basis_text_hash` / `current_source_text` 不一致；
  - `mismatch`：用户拒绝校正建议或依据指纹异常不一致；
  - `unknown`：历史旧项目无 `basis_text_hash` 记录。
- **严禁静默清空多语种历史定稿**：当用户在 A 语种修改/采纳了原文校正后切换到 B 语种时，`prepare_language()` **必须保留 B 语种已保存的历史译文与冻结标记**，同时将 `basis_status` 标为 `source_changed` 并附加人工复核提示，绝不因源文变化而静默清空 `translated_text`。

### 约束 9：三类媒体/音频哈希严格区分与旧项目向后兼容
明确定义并分离三类身份哈希（[translation_state.py](file:///d:/VideoCaptioner/app/core/subtitle_processor/translation_state.py)）：
1. **快速媒体指纹**：
   - `media_fingerprint`（Legacy Fast v1：`size + 头/中/尾 3×64KiB` 24 位摘要）——**永久保留用于旧项目 `project_id` 计算与旧状态文件定位**，确保 100% 向后兼容；
   - `fast_media_fingerprint_v2`（增强 5 点 `0%/25%/50%/75%/100% × 64KiB + size`，前缀 `fpv2:`）——作为附加校验字段随状态保存，旧项目首次加载时兼容通过并在下次保存时平滑回填。
2. **完整媒体内容哈希（`full_media_sha256`）**：全文件流式 SHA-256，按需计算用于严格防碰撞校验与基准归档，不阻塞常规大视频打开。
3. **实际识别音频哈希（`audio_sha256`）**：实际送入 ASR 识别的 16kHz 音频流/文件的完整 SHA-256，用于 `ASREvidenceTrack`、缓存证据校验与漏句复查对齐。

### 约束 10：知识库禁止循环自证
- 长期知识引擎继续坚持“项目上下文（`ProjectTranslationContext`）与跨项目知识库（`GlobalKnowledgeBase`）彻底解耦 + `KnowledgeCompiler` 批次级编译 + 含 `retriever_algo_version` 的局部 `knowledge_pack_hash`”。
- 保留此前共识的全部防污染规则：四级优先级仲裁与同级显式冲突记录、`asr_variants` 仅作 `candidate_only` 且不触发 L2 `glossary_mismatch`、字段级 `provenance.verified_fields`、非阻塞「知识候选 (N)」工作台入口、`auto_update` 仅进待审池、假名模糊召回（K4）与 Whisper 热词（K5）后置实验。
- **新增硬红线（禁止循环自证）**：任何在 Prompt 中注入了已有知识库词条的 LLM 翻译/校正输出，必须标记 `knowledge_injected = True` 与 `injected_entry_ids[]`；**受已有知识注入影响的模型输出不得作为该知识条目的新增独立验证证据，也不得自动提升词条可信度或触发自动转正**。新增证据只能来自人工显式审校确认或未受该词条注入影响的独立声学/双模型证据。

---

## 二、分阶段实施路线与当前执行边界

| 阶段 | 范围与核心交付 | 严格边界（不做） | 验收标准 |
| --- | --- | --- | --- |
| **Phase 0（当前实施）** | 1. 固化本规划文档（10 条约束）<br>2. 修复确认的正确性 Bug（多语种历史保留 + `basis_status`、三类指纹区分与旧项目兼容、既有回归修复）<br>3. 落地三层 `ASREvidenceTrack` 与 `timing_origin` 门禁<br>4. 打通 ASR 缓存完整证据恢复与项目侧车持久化<br>5. 补齐跨模块不变量集成测试 | **不修改**现有生产分句逻辑；**不修改** Qwen 自动采纳规则；**不引入**多模态 API 依赖；**不重构** v2.2 翻译主链路 | 全量单测与新增跨模块集成测试通过；缓存命中后完整恢复词级血缘；旧项目与旧缓存无损兼容 |
| **Phase 1（Benchmark 与词级覆盖率）** | 基于持久化 `ASREvidenceTrack` 扩展 [eval_baseline.py](file:///d:/VideoCaptioner/scripts/eval_baseline.py)，在固定样本上测量 VAD 词级覆盖率、对齐异常率、CER、漏句数与断句合规度 | 不切换默认生产路径 | 产出可复现基线报表，标定 `alignment_anomaly` 与差集容差参数 |
| **Phase 2（全局 DP 分句 + Shadow `ASRVerifier`）** | 1. 独立实现 `dp_segmenter.py`（软硬约束分层 + 参数标定）<br>2. 扩展 `ASRVerifier`（含 `alignment_anomaly`）先以 Shadow Mode 运行 | 未经 Benchmark 净收益验证不替换生产分句；Shadow Mode 不改写正式字幕 | 离线对照评测验证断句质量、漏句召回与误报率；通过零改字与冻结边界断言 |
| **Phase 3（Multimodal L3 + 长期知识引擎）** | 1. 在现有 L3 挂载按需音频复核（强制 `row_content_hash + row_version + state_revision` 三重校验）<br>2. 落地 K1 + 精简 K2（精确/已验证别名候选）+ K3（非阻塞候选审校），强制防循环自证 | 暂不开默认假名模糊召回与 Whisper 热词 | 实测错误诱导率（False Induction Rate）受控、异步写回零覆盖冻结行 |
| **Phase 4（说话人分离与重叠语音）** | `ASREvidenceTrack` 扩展可选说话人轨，向 DP 提供说话人切换软信号，导出支持按说话人分轨 ASS | 保持单人视频零额外开销 | 多人重叠样本实测切分与观感净收益 |

---

## 三、核心数据契约摘要（Phase 0 落地版本）

### 1. `ASREvidenceTrack`（`evidence_schema_version = 1`）
- **顶层**：`evidence_schema_version`, `evidence_version`, `asr_run_id`, `audio_sha256`, `audio_crc32`, `config_hash`, `cache_key`, `asr_engine`, `model_name`, `language`, `detected_language`, `audio_duration_ms`, `timing_origin`, `legacy_cache_degraded`, `created_at`
- **`raw_evidence`（不可变）**：`raw_evidence_digest`, `raw_srt_sha256`, `words[{word_id, raw_seg_index, text, start_ms, end_ms, probability, timing_origin}]`, `raw_segments[{raw_seg_index, text, start_ms, end_ms, word_ids, no_speech_prob, avg_logprob, compression_ratio}]`, `vad_speech_spans[]`
- **`derived_verification`**：`hallucination_filter_version`, `refiner_version`, `filter_status`, `decisions[]`, `refinement_events[]`, `verifier_evidence[]`, `effective_word_ids[]`
- **`subtitle_projection`**：`projection_version`, `timing_adjusted_by`, `cues[{cue_index, segment_id, start_ms, end_ms, text, timing_origin, alignment_status, source_word_ids[]}]`

### 2. `ProjectTranslationState` 扩展字段（100% 向后兼容旧 `schema_version=1` 状态文件）
- 项目级：`media_fingerprint`（Legacy Fast v1，兼容旧 `project_id`）、`fast_media_fingerprint_v2`、`full_media_sha256`、`audio_sha256`
- 单行级：`basis_status`（`aligned | proposed_correction | source_changed | mismatch | unknown`）、`row_version`（整数单调递增）、`row_content_hash`（单行内容 SHA-256，为后续多模态 L3 三重校验预置契约）
