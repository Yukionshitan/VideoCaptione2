# Phase 3B / 4 预研方案：Acoustic Alignment Refiner（声学起止点精修器）

> **当前阶段定位**：仅做接口设计、数据结构约束与独立验证计划预研。本轮不引入 Forced Aligner 模型、不开发多模态 L3、不实施知识库自动更新。

---

## 一、问题背景与实测动机

Phase 2 标定实测清晰揭示了一个两难问题：

1. **Whisper 词级时间戳存在系统性前向静音拉长（stretched opening word）**：
   - `MIMK-138-C`：`僕` (`121.90–127.60s`, `5700 ms`)、`は` (`127.60–131.34s`, `3740 ms`)、`礼` (`203.77–208.45s`, `4680 ms`)；导致 `dp-calibrated-v1` 在不盲裁时保留了 `#21 [121.90–131.76s] 僕はこうして`（显示时长 `9.86s`）。
   - `START-606-C`：`洗` (`382.82–385.28s`, `2460 ms`)、`脳` (`520.34–523.20s`, `2860 ms`)、`流` (`524.30–526.14s`, `1840 ms`)。
2. **规则盲裁（固定 `end_ms - 350ms`）已被实测证伪**：
   - 在 `START-606-C` 上，对所有拉长词盲目裁到 `end_ms - 350ms` 导致 `half_covered` 从 `51/62` 降至 `45/62`（混响语音 `8/14 → 4/14`），并产生 17 处相对 Layer 1 的边界漂移。
   - 根本原因是：**缺少声学起音证据时，算法无法区分“真正被吸收的静音”与“慢速/混响拉长的真实发音”**。
3. **`projection_boundary_drift` ≠ 真实声学对齐误差**：
   - `projection_boundary_drift` 仅衡量 Layer 3 相对 Layer 1 原始 Whisper 词时间戳的偏移。要真正评估边界质量，必须面向音频真实声学起止点（ground-truth acoustic onset/offset）。

---

## 二、核心架构约束（与 ASR Core v2 对齐）

1. **Layer 1 `raw_evidence` 绝对不可变**：
   - `AcousticAlignmentRefiner` **严禁**修改 `RawASREvidence.words` 或 `raw_evidence_digest`。
   - 精修结果必须作为 **Layer 2 派生声学对齐覆盖层（`RefinedWordTimingOverlay`）** 独立持久化，并仅在 Layer 3 `SubtitleProjectionEvidence` 渲染显示时间时按开关引用。
2. **前置准入门控**：
   - 必须调用 `track.require_reliable_word_timing("acoustic_alignment_refiner")`，拒绝 `estimated_timestamp` 与 `unknown_timestamp`。
3. **局部有界 + 保守回退**：
   - 任何单字/单句边界修正严格限定在安全邻域 `[prev_word.end_ms, cur_word.end_ms - min_phoneme_ms]` 内，绝不跨越相邻词边界、绝不制造重叠或倒序时间轴。
   - 当局部信噪比（SNR）或起音对比度不足（如持续强 BGM 或重混响无明显能量台阶）时，**必须保守保持 Layer 1 原始时间戳**，并记录 `status="skipped_ambiguous_snr"`。
4. **冻结/人工编辑不可覆盖**：
   - 对 `frozen`、`user_edited`、`user_requested` 字幕行，完全跳过自动声学起止点精修。

---

## 三、拟议数据契约与接口设计

```python
@dataclass(frozen=True)
class AcousticRefinerConfig:
    version: str = "acoustic-refiner-v0-proposal"
    target_stretched_min_ms: int = 1000        # 仅针对 >=1000ms 的疑似拉长词/句首词
    target_max_chars: int = 2                  # 优先处理 1-2 字短词（如 僕 / 脳 / 洗）
    frame_ms: int = 10                         # 10ms 短时分析帧
    vad_aggressiveness: int = 3                # WebRTC VAD 辅助门控
    min_onset_snr_db: float = 8.0              # 起音前后局部能量台阶门槛
    min_keep_word_ms: int = 240                # 精修后该词最少保留时长
    pre_roll_ms: int = 60                      # 真实起音点前保留 60ms 缓冲避免吞字
    post_roll_ms: int = 60                     # 句尾衰减缓冲
    max_trim_ratio: float = 0.85               # 单词最大裁剪比例上限

@dataclass(frozen=True)
class RefinedWordBoundary:
    word_id: str
    raw_start_ms: int
    raw_end_ms: int
    refined_start_ms: int
    refined_end_ms: int
    confidence: float                          # [0.0, 1.0] 声学起音置信度
    status: str                                # "refined" | "kept_speech_continuous" | "skipped_ambiguous_snr"
    acoustic_source: str                       # "original" | "mdx_vocal"
    onset_snr_db: float
    reason_codes: Tuple[str, ...]

@dataclass
class RefinedTimingOverlay:
    refiner_version: str
    asr_run_id: str
    audio_sha256: str
    raw_evidence_digest: str
    word_boundaries: Dict[str, RefinedWordBoundary]
    stats: Dict[str, Any]
```

核心入口函数：

```python
def refine_stretched_word_timings(
    track: ASREvidenceTrack,
    wav_path: Path,
    *,
    vocal_wav_path: Optional[Path] = None,
    config: AcousticRefinerConfig = AcousticRefinerConfig(),
) -> RefinedTimingOverlay:
    ...
```

---

## 四、无 Forced Aligner 阶段信号处理流程（预研算法）

对每个满足 `len(norm(w)) <= 2` 且 `w.end_ms - w.start_ms >= 1000ms` 的候选词 `w`（优先句首词与大停顿后首词）：

1. **分析轨选择**：若存在 MDX 分离人声轨（`vocal_wav_path`），优先在人声轨上提取包络，并在原声轨上交叉核对防止 MDX 吞掉轻声辅音。
2. **多特征帧序列**（10 ms 帧移，20 ms 汉宁窗）：
   - 短时 RMS 能量 $E(t)$（dBFS）
   - 频谱通量（Spectral Flux, 300 Hz – 3400 Hz 语音频段），抑制稳态 BGM / 持续混响尾音
   - WebRTC VAD 语音激活标记 $V(t) \in \{0, 1\}$
3. **逆向起音搜索（Backward Onset Tracking）**：
   - 从 `w.end_ms` 向 `w.start_ms` 逆向回溯：先确认末尾 `[w.end_ms - 350ms, w.end_ms]` 处于有效语音峰；
   - 沿能量与频谱通量包络逆向寻找语音持续回落至局部底噪（低于语音峰 `>= min_onset_snr_db` 且连续静音 `>= 120ms`）的转折点 $t_{\text{onset}}$；
   - 若整个 `[w.start_ms, w.end_ms]` 区间持续高于语音阈值（如慢速混响拖音 `洗〜〜脳`），判定为 `kept_speech_continuous`，**完全不裁剪**（避免复现 Phase 2 盲裁覆盖率下降！）。
4. **安全回写至 Layer 2 Overlay**：
   - `refined_start_ms = clamp(t_onset - pre_roll_ms, lower=max(w.start_ms, prev_end_ms), upper=w.end_ms - min_keep_word_ms)`；
   - DP 分句和字幕导出器仅在显式开启时消费 `RefinedTimingOverlay` 生成 Layer 3 显示时间。

---

## 五、独立验证计划与准出门槛（Go / No-Go）

### 5.1 人工标注真实声学起止点验证集（独立于 `START-606-C` / `MIMK-138-C`）
- 抽取 **80–120 个真实拉长词样本**，覆盖：
  - 普通对话静默后句首拉长（目标应精准裁剪前导静音）
  - 慢速/拖音/混响持续发声（目标应识别为 `kept_speech_continuous` 避免吞字）
  - 强 BGM 伴奏下轻声句首（目标应触发 `skipped_ambiguous_snr` 保守不误裁）
- 由人工看波形/语谱图 + 试听标注真实声学起音时间 $t_{\text{gt\_onset}}$（精确到 `±30ms`）。

### 5.2 核心实测指标
1. **真实声学边界误差（Acoustic Onset Error）**：
   - $\text{MAE} = \text{mean}(|t_{\text{pred}} - t_{\text{gt\_onset}}|)$、`p90`、`p95`（单位 ms），分别对比 `Raw Whisper` vs `Blind Clamp` vs `AcousticAlignmentRefiner`。
2. **吞字率（Over-trim / Speech Clipping Rate）**：
   - 定义为 `t_pred > t_gt_onset + 80ms` 的比例（强约束指标，要求 **< 3%**）。
3. **下游基线无退化**：
   - 在开发集与独立泛化集上，`half_covered`、`semantically_covered`、`CER` 不得劣于不裁剪基线；
   - 长尾异常时长（`> 8.5s` 由句首拉长导致的伪长条）明显下降。
4. **耗时预算**：
   - 纯 CPU 信号处理，9 分钟音频单次精修耗时目标 **< 300 ms**。

### 5.3 后续是否需要引入 Forced Aligner（如 Wav2Vec2 / CTC Aligner）的判定条件
- **仅当**纯信号处理方案在独立验证集上满足以下任一失败条件时，才立项评估轻量 CTC Forced Aligner：
  - 强 BGM / 混响子集吞字率 `> 5%`，或
  - 对话句首拉长词的真实声学 `MAE > 250ms` 且难以通过 VAD + 频谱通量改善。
