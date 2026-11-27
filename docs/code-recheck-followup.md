# 修复后的第二轮代码复查

结论：前次修复对应的既有回归仍通过，但补充离线样例确认还有 **6 处遗漏**。其中 3 项会丢失字幕内容或在取消后继续请求，建议优先处理。以下是待修复项，本报告不将它们记为已经修复。

本轮检查了取消与线程生命周期、批处理阶段切换、编辑数据传递、异常片段复查、字幕格式解析与保存，以及翻译和校正的失败路径。记录目录沿用复查启动时创建的 `benchmarks/recheck-20261112`。

## 确认的问题

### 1. [P1] 混合单行、多行 SRT 导入会丢失后续文本行

位置：[ASRData.from_srt](D:/VideoCaptioner/app/core/bk_asr/asr_data.py:609)。当整份字幕没有满足“双语字幕”的启发式判断时，解析分支仅取 `lines[2]`，其余文本行被丢弃。

复现输入含两个字幕块：第一个块有 `FIRST LINE`、`SECOND LINE` 两行正文，第二个块只有 `SINGLE LINE`。导入再保存后，第一块只剩 `FIRST LINE`，第二行既没有进入原文，也没有进入译文。这会影响实际导入、处理和再导出。

建议普通 SRT 正文保留全部文本行；双语拆分应有明确规则或选项，不能以牺牲未识别文本为代价。证据字段：`multiline_srt.second_line_preserved = false`。

### 2. [P1] 仅开启字幕校正仍会清空已编辑的译文

位置：[SubtitleOptimizer._create_segments](D:/VideoCaptioner/app/core/subtitle_processor/optimize.py:232)。校正后重新创建 `ASRDataSeg` 时没有传入 `translated_text`，默认变成空串。前次修复已把表格快照传入处理线程，但译文随后在这里丢失，`update_all` 还会把表格中的译文一并清空。

使用包含三条手工译文 `MANUAL TRANSLATION` 的任务快照，关闭分割、关闭翻译，仅开启校正；模拟校正结果原文完全不变。处理仍清空全部译文，并保存没有译文的结果文件。建议保留已有译文；若原文变化需要译文复核，应明确提示，不应静默删除。证据字段：`manual_translation.ui_translations` 全为空，`output_contains_manual_translation = false`。

### 3. [P1] 取消 OpenAI 翻译后，内部回退仍会继续发新请求

位置：[批量失败后的回退](D:/VideoCaptioner/app/core/subtitle_processor/translate.py:314)，[逐条翻译循环](D:/VideoCaptioner/app/core/subtitle_processor/translate.py:328)。外层 `_safe_translate_chunk()` 已检查停止标记，但批量请求在取消后失败，会在返回外层之前进入逐条翻译；这个内部回退和循环没有取消检查。

使用真实 `SubtitleThread` 和 `OpenAITranslator`，只替换外部接口响应：在第一个批量请求里触发 `worker.stop()`，再返回 HTTP 503。程序又调用了 **3 次逐条翻译接口**，之后才发出取消信号。最终没有输出文件，也没有误报完成，但取消不能阻止新的请求，仍可能产生额外费用并延长“正在取消”的等待。

建议在回退入口、每次逐条请求之前及异常重试之前检查停止标记，并限制客户端自身重试。证据字段：`cancel_translation.total_api_calls = 4`，`new_calls_after_cancel = 3`。

### 4. [P2] 字幕校正全部失败，仍报告成功并覆盖已有成品

位置：[SubtitleOptimizer._parallel_optimize](D:/VideoCaptioner/app/core/subtitle_processor/optimize.py:119)。失败分块只写日志并替换为原文，没有向 `SubtitleThread` 返回失败状态。此问题在校正器中仍然存在，前次修复的翻译器已经采用不同处理。

模拟全部校正请求返回 HTTP 503，实际收到 0 次 `error`、1 次 `finished`、最终进度 100；提前放在目标路径的 `EXISTING GOOD RESULT` 也被原文覆盖。建议明确区分失败、部分失败和成功，阻止失败结果作为正常成品继续流入视频合成。证据字段：`optimization_failure`。

### 5. [P2] 批处理阶段创建失败会永久占用运行名额

位置：[BatchProcessThread.on_full_process_finished](D:/VideoCaptioner/app/thread/batch_process_thread.py:305)。下一阶段的任务创建、线程构造和启动发生在异步完成回调中，未被 `_process_task()` 的异常处理覆盖。出错后原任务仍保持 RUNNING，也不会发出 `task_error`。其他阶段切换回调存在相同模式。

注入读取字幕样式的 `PermissionError` 后，异常从回调中抛出；此时原工作线程已经停止，任务仍占一个运行名额。再启动真实批处理调度循环，后续任务保持 WAITING，没有进入执行。建议每个阶段切换捕获启动异常，标记失败、报告错误并释放名额。证据字段：`batch_stage_failure`。

### 6. [P2] 合法的带样式 VTT 会被错误路由到 YouTube 解析器

位置：[ASRData.from_subtitle_file](D:/VideoCaptioner/app/core/bk_asr/asr_data.py:521)。仅根据文本中是否出现 `<c>` 判断 YouTube 字级字幕，但普通 VTT 也可包含此样式标签。YouTube 分支要求时间戳在块的第一行，不支持普通 VTT 的可选编号，还忽略不含 `<c>` 的普通块。

使用含可选编号及 `<c>First line</c>` 的标准两条 VTT，直接调用已修复的 `from_vtt()` 能解析两条；从实际文件导入入口读取同一内容却得到 **0 条**。建议根据真实的内联时间戳结构判断特殊格式，并为不匹配的块使用通用解析。证据字段：`styled_vtt.generic_parser_count = 2`，`file_import_count = 0`。

## 验证与范围

| 检查 | 结果 |
| --- | --- |
| 完整既有回归 | 134/134 通过，15.230 秒 |
| app 与 tests Python 语法解析 | 93 个文件通过 |
| 六个补充离线问题样例 | 全部复现，脚本断言通过 |
| 相对前次修复清单的 SHA-256 校验 | 清单内 27 个文件均未变化 |
| 补充样例执行前后设置文件校验 | SHA-256 一致 |

外部接口使用模拟响应和故障注入，没有调用付费服务；字幕均是临时测试文件。本轮没有重跑用户完整长视频。已通过的 134 项测试没有覆盖上面六种组合条件，不能据此判断程序没有剩余问题。本轮新增复查材料，没有调整业务代码或现有测试。

## 可复核材料

- [补充样例脚本](D:/VideoCaptioner/benchmarks/recheck-20261112/reproduce_remaining.py)
- [六项实际观察结果](D:/VideoCaptioner/benchmarks/recheck-20261112/findings.json)
- [补充样例日志](D:/VideoCaptioner/benchmarks/recheck-20261112/reproduce.log)
- [完整回归日志](D:/VideoCaptioner/benchmarks/recheck-20261112/regression.log)
- [语法及源文件校验结果](D:/VideoCaptioner/benchmarks/recheck-20261112/source-check.json)

复现命令：在 `D:/VideoCaptioner` 中运行 `.\runtime\python.exe benchmarks\recheck-20261112\reproduce_remaining.py`。脚本退出码 0 表示上述缺陷观察被成功复现，不表示程序无缺陷。
