# AGENTS.md — VideoCaptioner Engineering Guide

Project-specific rules, runtime conventions, and architectural invariants learned from auditing and maintaining this repository.

## 1. Python Runtime & Test Execution (Windows)

- **Always use the bundled runtime**, not system `python`:
  - Full test suite: `./runtime/python.exe -B -X utf8 -m unittest discover -s tests -p "test_*.py" -v`
  - Single test file (when the file has `unittest.main()`): `./runtime/python.exe -B -X utf8 tests/test_<name>.py -v`
  - Single test file via discovery: pass `-t .` (`./runtime/python.exe -B -X utf8 -m unittest discover -s tests -t . -p "test_<name>.py" -v`) because the embedded Python `._pth` omits `.` from `sys.path` unless `-t .` is supplied.
- **Japanese reading dependency (`pykakasi`)**: Bundled under `AppData/gap-review-runtime` rather than standard site-packages. Both `app/core/bk_asr/asr_verifier.py` and `app/core/subtitle_processor/translation_alignment.py` lazy-load from `Path(APPDATA_PATH) / "gap-review-runtime"` and the repo's `AppData/gap-review-runtime`.
- **Test isolation**:
  - Import `isolated_app_data` before app modules so `APPDATA_PATH` / `CACHE_PATH` point to a temporary directory and never pollute `AppData/`.
  - Import `qt_test_support` for Qt widgets/models (`SubtitleTableModel`, `RowRetranscribeDialog`, etc.).
- **Read-only audit snapshots**: Never mutate project directories under `work-dir/` (e.g., `work-dir/avfan07.com@DSOD-155-0cf1218c`) or `AppData/cache/cache.db` during audits/replays; open SQLite with `?mode=ro` URI and verify file hashes before and after.

## 2. Cache & Version Invalidation Contracts

Whenever derived logic changes in any of these pipelines, bump the corresponding version constant so stale caches/reports do not silently bypass the fix:

| Subsystem | Constant | File |
|---|---|---|
| Shadow gap/anomaly detector | `DETECTOR_POLICY_VERSION` | `app/core/bk_asr/asr_verifier.py` |
| Hallucination filter | `FILTER_VERSION` | `app/core/bk_asr/hallucination_filter.py` |
| Japanese boundary refiner | `REFINER_VERSION` | `app/core/bk_asr/japanese_segment_refiner.py` |
| Relisten context scoring | `RELISTEN_SCORING_VERSION` | `app/core/bk_asr/row_retranscriber.py` |
| Auto-glossary LLM cache | `AUTO_GLOSSARY_CACHE_VERSION` | `app/core/subtitle_processor/auto_glossary.py` |
| Semantic review checkpoints | `SEMANTIC_REVIEW_VERSION` | `app/core/subtitle_processor/semantic_review.py` |

- `FasterWhisperASR._read_cache_entry` explicitly validates `derived_verification.hallucination_filter_version` and `refiner_version` (in addition to cache keys) so fallback key reads reject outdated entries.
- `ASRVerifierReport.preserve_unchanged_ids(previous)` preserves user dismissal IDs across `DETECTOR_POLICY_VERSION` upgrades for byte-equivalent evidence records.
- `auto_glossary.py` caches the **post-filtered** `entries` list (not raw LLM JSON); changing `_filter_and_validate_entries` requires bumping `AUTO_GLOSSARY_CACHE_VERSION`.

## 3. Translation Pipeline (L1 / L2 / L3) & Error Classification

- **HTTP error classification (`app/core/subtitle_processor/rate_limit.py`)**:
  - In `classify_fatal_api_error`, specific global causes (`API_KEY_INVALID`, region unsupported, billing, model not found) take priority over per-request causes (`context_length`, `too many tokens`, `content_filter`, `invalid input`), which in turn take priority over bare gRPC status names (`FAILED_PRECONDITION`, `PERMISSION_DENIED`, `UNAUTHENTICATED`).
  - `LLMRequestRunner.invoke` converts retryable `408/409/429/5xx` and `APIConnectionError`/`APITimeoutError` into `BatchTransportError` after retries are exhausted.
- **L3 targeted review (`app/core/subtitle_processor/translate.py`)**:
  - Exact segment-cache hits (`seg_request.cached_rows`) MUST still go through `_review_cached_rows` (L2 + source-locked L3 when L2 flags high risk).
  - Always save already-clean cached rows into `_validated` **before** calling `_run_l3_targeted_review` so an L3 error never wipes healthy cached rows.
  - Inside `_run_l3_targeted_review`, re-raise `BatchTransportError` **only** for retryable `OVERLOAD_STATUSES` (`429/503`) on the initial `skip_failed=True` pass (so `_collect_batches` can defer and replay unresolved rows). For non-overload transport failures (`500/502/504`, connection/timeout), `skip_failed=False`, or failed replays, call `_mark_l3_pending` to attach `L3_PENDING_REVIEW_NOTE` (registered in `is_high_risk_correction_note`) and keep existing translations unadopted.
- **R5 correction risk (`app/core/subtitle_processor/translation_alignment.py`)**:
  - Verified glossary terms NEVER auto-bypass R5 phonetic checks.
  - Expand contiguous Kanji around the diff (`_expanded_kanji_diff`) before skipping 1-char substitutions so shared-Kanji entity swaps (`東京大学 -> 東北大学`, `新宿駅 -> 原宿駅`, `佐藤さん -> 加藤さん`) are caught as high risk, while non-entity 1-char ASR fixes (`永久出勤 -> 永久出禁`, `忠知心 -> 忠誠心`, `回線 -> 解説`) still pass.
  - Numeral checks compare Arabic digits and Kanji numerals by numeric value, while exempting pure Japanese homophone spelling normalizations (`ちば駅 -> 千葉駅`, `ひとり -> 一人`) whose full sentence reading is identical and Arabic digits are unchanged.

## 4. Correction Decisions & Language-Track Isolation

- Decisions (`accepted` / `rejected`) are scoped to `(language_track, proposal_wording)` via `correction_decision` + `correction_decision_text` across `ASRDataSeg`, `SubtitleTableModel`, `ProjectTranslationState`, and `OpenAITranslator._create_segments`.
- **Pipeline ordering gotcha**: `OpenAITranslator._create_segments` runs **before** `ASRData.remove_punctuation()` (`pipeline_runner.py`). Always compare `correction_decision_text` against `proposed` tolerating `trim_subtitle_ending` (`_same_proposal_wording`) so rejecting a trimmed proposal survives re-translation when the model re-emits trailing punctuation.
- Manual source edits in `SubtitleTableModel` (`_set_cell_data` col 2 and `set_row_source_and_translation`) MUST clear `correction_decision` and `correction_decision_text` so prior proposal decisions do not poison subsequent trust checks.

## 5. Relisten Caching & Context Trust

- **Two-layer cache**: Acoustic readings (Whisper/Qwen candidates) persist across scoring changes; LLM context scores (`fit`, `chinese_gloss`, `fit_note`) are bound by `relisten_scoring_signature(request, target_language, custom_prompt=...)` and dropped when version, context, language, or `custom_prompt` changes.
- **Rescore triggers**: `score_relisten_results` marks unanswered/timed-out rows `stale_scoring=True`, and `RowRetranscribeDialog._needs_rescoring` rescores both `stale_scoring` entries and unsigned entries that have no scores (`not entry.scoring_signature and not has_context_scores(entry)`), while leaving in-memory test fixtures that already carry scores untouched.
- **Single source of truth for relisten context**: Every scoring and comparison surface (`MultiPassRetranscribeThread`, `RelistenRescoreThread`, `RowRetranscribeThread`, AND `RowRetranscribeDialog._surrounding_context_for_item` for "用中文对比") MUST go through `review_assistant.relisten_context_for_rows`.
- **Unverified rewrite isolation**: Batch freezing (`review_status="frozen"`) does not confirm per-row accuracy. Pending proposals (`translation_basis="proposed_correction"`), adopted proposals (`correction_decision="accepted"`), and legacy pre-decision adopted high-risk rewrites (`edit_origin="user_edited"`, `correction_decision="pending"`, high-risk R5 divergence without low-risk `relisten_choice`) must contribute `original_asr_text` with an empty translation to both the row and its neighbours.

## 6. ASR Word Mapping, Hiragana Matching & Auto-Glossary

- **Word mapping (`app/core/bk_asr/asr_evidence.py`)**: Never treat bare `> 0` (1 ms) overlap as ownership when deciding whether a candidate word slice is stolen from `next_seg` or whether `next_seg` has its own subsequent run (`_next_has_own_slice` must compare `ov_self >= ov_after`). When checking `_next_claims_slice` for non-prefix next cues (e.g. `ヤバい?` followed by `え、ヤバい?`), pass the non-punctuation word end (`end_idx + 1`), not the trailing-punctuation-extended index `k`.
- **Hiragana glossary matching (`app/core/subtitle_processor/term_rules.py`)**: Guard short pure-Hiragana terms against negative verb conjugations (`わかんない`, `わかんないな`, `分かんないらしい`, `たんないよ`, `みないで`) and verb okurigana (`集まりました`), while allowing standard particles (`で`, `から`, `まで`, `より`, `だけ`, `しか`, `じゃない`, `なら`, `たち`, ...) and colloquial particle-dropped verbs (`いる/いた/いて/いない/いつ/いく/いった/くる/きた`) after names.
- **Confirmed person-name anchors (`app/core/subtitle_processor/auto_glossary.py`)**: Keep user-confirmed names as read-only reference anchors for homophone clustering (`possible_same_person_as`) even when excluded from extraction or appearing fewer than `min_name_count` times with honorifics. When parsing `existing_prompt`, respect `【...】` section headers and never promote entries under `【全片高频...】` (unconfirmed model suggestions) to `confirmed=True`.

## 7. Batch Delivery Safety & Portable SRT Layout Sidecars

- **Stale translation gating (`app/core/bk_asr/asr_data.py`, `app/core/subtitle_processor/pipeline_runner.py`, `app/thread/batch_process_thread.py`, `app/application/project_service.py`)**:
  - `ASRDataSeg.has_stale_translation` is the single predicate for stale non-empty translations (`source_changed`, `mismatch`, or drifted `basis_text_hash`).
  - Turning off `review_before_synthesis` or resuming with `force=True` may waive missing translations (`include_missing=False`), but MUST NEVER waive stale translations on non-ignored rows whenever translated output is exported (including standalone `SubtitlePipelineRunner.run` when `stage_for_review=False`, `TRANS_SUB`, `FULL_PROCESS` soft/hard, and `"仅原文"` when `need_translate and export_all_layouts` publishes extra translated SRTs).
  - Check `has_stale_translation` BEFORE `ProjectTranslationState.sync_from_segments`, and preserve explicit `source_changed`/`mismatch` without a stored basis hash in `sync_from_segments`.
  - `TRANS_SUB` locks `SynthesisConfig(need_video=False, soft_subtitle=True)` so resuming after a stale-translation pause publishes soft SRTs only and never triggers video rendering.
- **Non-overwriting SRT publication (`app/core/bk_asr/asr_data.py`, `app/core/task_factory.py`, `app/core/subtitle_processor/pipeline_runner.py`, `app/thread/batch_process_thread.py`, `app/application/project_service.py`)**:
  - `TaskFactory.create_subtitle_task` honors `stage_for_review` for BOTH soft and hard subtitle tasks (`staged = bool(need_next_task and video_path and defer_publish)`), so batch tasks never prematurely dump extra layout SRTs during the subtitle stage.
  - Shared `reserve_srt_output` atomically claims unused `stem.srt` / `stem (N).srt` paths (avoiding existing `.srt`, `.srt.layout.json`, symlinks, and protected paths case-insensitively) across `BatchProcessThread._publish_staged_soft_subtitle` (including hard-subtitle post-synthesis extra layouts), `SubtitlePipelineRunner` extra-layout exports, and `ProjectService.export_all_layouts_to_dir` (both manual 「导出全部排布」 and post-save exports), cleaning up/rolling back on failure.
- **Portable multiline SRT layout sidecar (`app/core/bk_asr/asr_data.py`, `app/core/subtitle_processor/translation_state.py`)**:
  - `ASRData.to_srt` writes `<file>.srt.layout.json` beside multiline `.srt` exports (with content-hashed local cache fallback) and removes stale sidecars when re-saving single-line `.srt` files.
  - `ASRData.from_subtitle_file` checks `<file>.srt.layout.json` before the local cache so identical SRT bytes with different line-split boundaries stay distinct; `load_review_subtitle` honors `data.file_layout`.
  - `ASRData.output_files(path)` yields the subtitle, ignored-rows cache, and `.srt.layout.json` so transactional rollback in `ProjectService`, `SubtitlePipelineRunner`, and `BatchProcessThread` restores them together.
