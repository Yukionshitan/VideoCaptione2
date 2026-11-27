# VideoCaptioner 代码、运行与界面检查记录

后续状态：下列问题已在用户授权后修复，见 [修复与验证记录](D:/VideoCaptioner/docs/bugfix-2026-11-12.md)。本文保留修复前的观察结果和证据。

检查日期：2026-11-12。对象：`D:/VideoCaptioner` 当前安装版源码，版本标记为 `v1.3.4-local.1`。该目录没有 Git 元数据，本次检查当前实现，不判断问题由哪一次变更引入。

发现 **6 项可复现的功能 bug**，另有 **1 项测试生命周期问题**。本次没有修改 `app/` 业务代码；新增检查报告、离线复现脚本、日志和截图。P1 表示建议优先修复，会丢失编辑内容、生成错误结果或在取消后继续执行；P2 表示功能或配置不符合界面约定。

1. **[P1] 合并不连续字幕行会删除未选中的字幕。** 导入四行字幕，按 Ctrl 选择第 1、3 行后合并。实际结果只剩“第 1 行 + 第 3 行”和第 4 行，第 2 行被静默丢弃。`preserved_keys` 删除了首个选中行至末个选中行的整个区间，但合并内容只包含选中的行。应只移除被选中的行，或明确禁止合并不连续的选择。[代码位置](D:/VideoCaptioner/app/view/subtitle_interface.py:795)。复现字段：`noncontiguous_merge.unselected_row_2_deleted = true`。

2. **[P1] 表格中的手工修改不会进入处理流程，并会被处理结果覆盖。** 将首行改成 `USER CORRECTION` 后点击“开始处理”。复现中翻译器实际收到的仍是磁盘文件中的 `Original sentence 1`，完成后表格和输出文件也恢复成旧文字。启动任务只传入 `subtitle_path`，后台重新读取原始文件，没有接收表格数据。应在提交前结束当前编辑并给任务传递当前字幕快照，或明确处理未保存编辑。[启动位置](D:/VideoCaptioner/app/view/subtitle_interface.py:469)，[重新读取文件的位置](D:/VideoCaptioner/app/thread/subtitle_thread.py:113)。复现字段：`edited_input`。

3. **[P1] 取消正在运行的批量转录只删除记录，后台仍执行并写出文件。** 以真实 `TranscriptThread` 运行本地临时文件，将识别函数替换为可控的离线等待，再调用 `stop_task()`。记录已移除，但线程仍在运行；释放等待后生成 SRT，并收到一次“已完成”信号。`TranscriptThread` 和 `VideoSynthesisThread` 均没有 `stop()`，调用方却在找不到该方法时直接删除任务记录。应提供可协作取消的线程/子进程接口，并过滤取消任务的后续信号。相同根因下，`stop_all()` 在界面线程中无超时 `wait()`，清空列表或切换批量类型可能一直等到耗时任务结束；这个阻塞后果来自代码检查，未运行长任务制造卡死。[取消位置](D:/VideoCaptioner/app/thread/batch_process_thread.py:351)，[等待位置](D:/VideoCaptioner/app/thread/batch_process_thread.py:371)。复现字段：`batch_cancel`。

4. **[P1] 翻译全部失败仍报告 100% 完成，并把错误标记写进字幕。** 用离线翻译器模拟每个分块都返回 HTTP 503 异常。结果 `error` 信号为 0 次、`finished` 为 1 次、最终进度为 100，导出的双语 SRT 含有 `原文||ERROR`。异常被 `_parallel_translate()` 捕获后转换成普通翻译文本，`SubtitleThread` 因此继续保存并报告成功；全流程也可能继续合成错误字幕。应把失败分块作为失败/部分失败结果返回，阻止其以正常成品状态流转，并提供重试入口。[代码位置](D:/VideoCaptioner/app/core/subtitle_processor/translate.py:128)。复现字段：`translation_failure`。

5. **[P2] 关闭字幕分割后，短字幕仍强制要求 LLM。** 输入两条单词字幕 `Yes` 和 `No`，同时关闭分割、校正和翻译。程序仍调用 API 配置检查，并因未配置 API 而失败。后续 API 判断及断句分支只检查 `is_word_timestamp()`，没有同时检查 `need_split`；普通短回答也会命中这个启发式判断。应在 API 需求计算和实际断句分支中统一遵守分割开关。[API 判断](D:/VideoCaptioner/app/thread/subtitle_thread.py:124)，[断句分支](D:/VideoCaptioner/app/thread/subtitle_thread.py:143)。复现字段：`split_disabled`。

6. **[P2] 保存菜单提供 VTT，但实际无法导出。** 从字幕页选择“保存 → vtt”，指定合法 `.vtt` 路径，程序显示 `Unsupported file extension` 且没有生成文件。输出枚举提供 VTT，但 `ASRData.save()` 没有相应分支，`to_vtt()` 也明确抛出 `NotImplementedError`。应实现 VTT 序列化并接入保存，或在实现之前移除/禁用该菜单项。[保存分支](D:/VideoCaptioner/app/core/bk_asr/asr_data.py:216)，[未实现的 VTT 导出](D:/VideoCaptioner/app/core/bk_asr/asr_data.py:408)。复现字段：`vtt_export`。

**验证结果**

| 检查 | 结果 |
| --- | --- |
| `app/` 全部 82 个 Python 源文件语法解析 | 通过 |
| 7 组现有测试分别在独立进程运行 | 120/120 通过 |
| 保留进程级 QApplication 后，完整测试集统一运行 | 120/120 通过，15.164 秒 |
| 真实批处理队列与 Qt 排队信号的离线正常流程 | 两个任务均完成，未复现信号丢失 |
| 上述 6 个问题的独立补充样例 | 全部复现，详见 JSON 及脚本 |
| 真实 MainWindow 离线启动与渲染 | 7 个页面 × 2 个尺寸，共 14 张截图 |
| 窗口尺寸 | 1050×800 和 700×450，实际尺寸与请求一致 |
| 界面布局 | 未见新增阻塞性重叠；样式页窄窗口预览需横向滚动，现有缩放与滚动可达性测试通过 |
| 截图生成前后设置文件 SHA-256 | 一致；可分享截图使用测试连接参数 |

现有视频测试使用生成的两秒素材，实际执行 FFmpeg 编码、字幕烧录和输出检查，涵盖 CPU 编码、NVENC、字幕流、失败重试对已有成品的保护等。字幕处理的网络成功和错误场景使用模拟返回。没有重新跑用户的完整长视频，也没有调用付费识别/翻译服务，因此本报告不验证当前真实服务连通性或长片识别准确率。

桌面操作工具因本地执行环境初始化失败而不可用；本次界面核验通过运行实际 Qt 类、调用控件逻辑、窗口布局测试和渲染截图完成，未执行人工鼠标端到端流程。主窗口渲染时只屏蔽版本联网检查和设置落盘。

**测试生命周期问题**

直接执行 `runtime/python.exe -m unittest discover -s tests -p 'test_*.py' -v` 时，先创建 QApplication 的测试仅保留局部变量，退出该用例后 Qt 全局对象被销毁。首次统一运行记录为 112 项、28 个错误，多数后续界面错误为 `RuntimeError: wrapped C/C++ object of type QConfig has been deleted`。独立运行每组均通过；在测试入口持有 QApplication 至整个测试集结束后，完整 120 项也全部通过。建议提供统一的进程级 QApplication fixture/runner，避免将这类连带错误误判为产品崩溃。本次未修改现有测试。

**复现与证据**

在 `D:/VideoCaptioner` 目录运行：

```powershell
.\runtime\python.exe benchmarks\review-20261112\reproduce_findings.py
.\runtime\python.exe benchmarks\review-20261112\render_ui.py
```

复现脚本使用临时字幕与临时音频路径、模拟外部接口，并屏蔽设置保存和相关数据库服务。脚本将当前观察结果写入 JSON；退出码 0 表示探针执行完毕，并不表示这些产品问题已修复。

- [可复现样例](D:/VideoCaptioner/benchmarks/review-20261112/reproduce_findings.py)
- [六项问题的实际结果](D:/VideoCaptioner/benchmarks/review-20261112/findings.json)
- [复现日志](D:/VideoCaptioner/benchmarks/review-20261112/reproduce.log)
- [完整 120 项通过日志](D:/VideoCaptioner/benchmarks/review-20261112/combined-stable-qapp.log)
- [首次统一运行的 Qt 生命周期错误日志](D:/VideoCaptioner/benchmarks/review-20261112-regression.log)
- [界面尺寸与设置文件检查记录](D:/VideoCaptioner/benchmarks/review-20261112/ui-results.json)
- [字幕页小窗口截图](D:/VideoCaptioner/benchmarks/review-20261112/subtitles-700x450.png)
- [视频合成页截图](D:/VideoCaptioner/benchmarks/review-20261112/export-1050x800.png)

建议先修复合并行数据丢失、手工编辑丢失、批量取消和翻译错误冒充成功，再处理分割开关与 VTT 导出，并把这些场景补入回归测试。
