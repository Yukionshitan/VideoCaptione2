# Phase 3C.2 预研计划：Qwen3-ForcedAligner 局部声学对齐实验方案

> **当前阶段定位**：仅作独立预研方案与成本/门槛评估。本轮**不安装** Forced Aligner 生产依赖、**不修改**主流程、**不开启**自动时间戳改写。仅在 Phase 3C.1 纯信号处理精修经人工标注集验证后未达标时，方考虑按本方案启动局部实验。

---

## 一、定位与适用边界（为何绝不做全片强制对齐）

1. **只对局部异常窗口运行（Local Suspect-Window Only）**：
   - Faster-Whisper 在 90%+ 常规词上的词级时间戳已经足够支撑断句与阅读，全片跑 Forced Aligner 既增加显存/时长开销，又可能因整句文本有识别错字（如把 `羞恥心` 听成 `忠知心`）导致 CTC/注意力全局漂移。
   - **唯一适用场景**：经 `AcousticAlignmentRefiner` v1 标记为以下三类高风险局部异常且**文本本身已通过高置信度校验（非幻觉套话）**的短切片（前后各补 1.5–2.0s 上下文，总长一般 3–12s）：
     1. `internal_stretch`（句中内部词拉长，如 `MIMK-138-C` `失礼します。` 中 `礼` 拉长 4.68s，`僕はこうして` 中 `は` 拉长 3.74s — 纯单/双轨包络无法可靠定位句中词界）；
     2. `conflict_kept_raw`（强 BGM 或重混响场景下，原声轨与 MDX 人声轨起音分歧 `> 350ms`）；
     3. `collapsed_word_timing`（连续 `<= 40ms` 坍塌词簇，需恢复真实词内时间分布用于 DP 切分）。
2. **明确不适用场景（前置拦截）**：
   - `RAW_SEG` 已被检出为疑似静音幻觉/复读套话（如 `ご視聴ありがとうございました。` 14s、`お疲れ様でした。` 26.8s、`お母さん…` ×4）：应由上游 `hallucination_filter` / `ASRVerifier` 处置，**绝不**交给 Forced Aligner 强行对齐假文本！
   - 已被人工编辑或 `frozen` 的字幕行。
   - 缺少真实词级时间戳或 `audio_hash` 不匹配的旧项目。

---

## 二、模型依赖、显存与运行成本预估

> 注：以下显存与推理耗时为基于模型公开参数量与本地硬件（RTX 5080 Laptop GPU 16 GB VRAM）的工程预估，**尚未在本机实测**，正式立项时需先做独立单步实测标定。

| 评估维度 | 候选方案 A：`Qwen3-ForcedAligner-0.6B`（BF16/FP16 或 INT8 ONNX） | 候选方案 B：轻量 CTC Forced Aligner（如 Wav2Vec2 / MMS / NeMo CJK） |
|---|---|---|
| **运行依赖** | 若采用独立子进程 worker（对齐现有 `qwen_gap_worker.py` 架构）：PyTorch + `qwen-asr`/transformers 或导出 ONNX/sherpa 封装；**不侵入主 Qt/runtime 环境** | `onnxruntime` / `torchaudio` + 日语/多语种 CTC 声学模型 + 假名/音素字典 |
| **磁盘体积（预估）** | FP16 ~1.2 GB；INT8 量化 ~0.65 GB | ~0.3–1.2 GB（视单语/多语种） |
| **峰值显存（预估）** | GPU FP16 约 **1.5–2.5 GB VRAM**（需与 Faster-Whisper-XXL 分时运行，即主 ASR 进程退出后再拉起局部对齐子进程，避免 16 GB 显存峰值叠加 OOM）；CPU INT8 约 1.2–1.8 GB RAM | GPU FP16 约 0.8–1.5 GB VRAM；CPU ONNX 约 0.5–1.0 GB RAM |
| **冷启动与单窗耗时（预估）** | 批量单进程加载 1 次模型（冷启动 ~2–5s），单段 5–10s 切片 GPU 约 0.1–0.4s / CPU INT8 约 0.8–2.5s；每 10 分钟视频约 5–15 个局部窗口，总增量目标控制在 **< 8s（GPU）/ < 25s（CPU）** | 冷启动 ~1–2s；单段 5–10s 切片 CPU 约 0.1–0.4s |
| **日语汉字/假名适配** | 原生支持中日英等多语种字词对齐，无需额外 G2P 词典维护 | 强依赖日语分词与假名/音素映射，汉字多音字易错位 |

---

## 三、数据契约与隔离架构（严格不污染 Layer 1）

1. **进程隔离**：沿用 `qwen_gap_worker.py` 模式，通过独立子进程 + JSONL 清单批量调用局部切片，任何 OOM、超时或依赖缺失均静默安全回退至 Phase 3C.1 信号处理结果或 Layer 1 原始边界。
2. **输出仅写 Layer 2**：
   - 对齐结果写入 `AcousticAlignmentOverlay`（`refiner_version="qwen3-forced-aligner-v0-shadow"`，`mode="shadow"`），绑定 `word_id`、`asr_run_id`、`audio_hash`、`evidence_revision`、`raw_evidence_digest`。
   - **Layer 1 `raw_evidence` 永不修改**；只有人工标注独立验证集通过全部门槛后，才允许通过显式实验开关投影到 Layer 3。
3. **置信度与越界保护**：
   - 若局部切片的对齐得分低于阈值、出现时间戳倒序/零时长，或文本与原词字符保真校验不一致，立即丢弃该窗口对齐结果并回退原边界。

---

## 四、启动条件（Entry Gate）与验收门槛（Exit Gate）

### 4.1 是否启动本实验的前置触发条件（须由人工标注验证集决定）
仅当完成 Phase 3C.1 人工逐词起止点标注集（≥ 80–120 个真实异常词）实测后，出现以下任一情况，才批准立项启动 Phase 3C.2：
1. 纯信号处理 `AcousticAlignmentRefiner` v1 在 `leading_stretch` / `trailing_stretch` 上的真实声学 `MAE > 250 ms` 或 `P95 > 600 ms`；
2. 强 BGM / 混响子集的 `conflict_kept_raw` 占比 `> 40%`（导致大量真实拉长词无法修复）或错误裁剪率 `> 3%`；
3. 人工审核确认 `internal_stretch` 与 `collapsed_word_timing` 显著影响下游字幕可读性且无法靠上游幻觉过滤消除。

### 4.2 实验退出验收门槛（均须基于独立未见人工标注集实测）
- 局部窗口真实声学边界 `MAE` 较 Raw Whisper 下降 `≥ 50%` 且优于纯信号处理基线；
- 错误裁剪率（吞字 `> 80ms`）严格 `< 3%`；
- 字符保真 `100%`、非法时间轴 `0`、Layer 1 哈希 `100%` 不变；
- 9 分钟视频端到端局部对齐增量耗时 `< 10s`（GPU 分时）或 `< 25s`（CPU），且无显存 OOM 风险。
