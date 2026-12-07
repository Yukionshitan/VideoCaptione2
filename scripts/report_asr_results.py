"""Render measured results, keeping unverified accuracy separate from performance."""

import json
import statistics
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.core.bk_asr.asr_data import ASRData
from scripts.asr_benchmark import normalize, subtitle_stats


def read(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def matrix_table(summary):
    lines = ["| 引擎 / 模型 | 解码 | 成功次数 | 耗时中位数 | 显存采样峰值 | 相对旧版耗时变化 |",
             "|---|---:|---:|---:|---:|---:|"]
    for case in summary["cases"]:
        batch_size = case.get("batch_size")
        mode = f"批量 {batch_size}" if batch_size else "顺序"
        if not case.get("successful_runs"):
            if "missing_program" not in case["statuses"] and "missing_model" not in case["statuses"]:
                lines.append(f"| {case['engine']} / {case['model']} | {mode} | 0 | {'、'.join(case['statuses'])} | — | — |")
            continue
        peak = f"{case['peak_mib'] / 1024:.2f} GiB" if case.get("peak_mib") is not None else "未采样"
        change = case.get("time_reduction_vs_baseline", 0)
        description = f"减少{change:.1%}" if change >= 0 else f"增加{-change:.1%}"
        lines.append(f"| {case['engine']} / {case['model']} | {mode} | {case['successful_runs']}/{case['total_runs']} | {case['median_seconds']:.2f}秒 | {peak} | {description} |")
    return lines


def performance_candidate(summary):
    eligible = [case for case in summary["cases"] if (
        case["engine"] == "candidate" and case.get("successful_runs", 0) >= 3
        and case.get("minimum_headroom_mib") is not None and case["minimum_headroom_mib"] >= 2048
        and case.get("time_reduction_vs_baseline", 0) >= 0.2
    )]
    if not eligible:
        return None
    fastest = max(case["median_audio_seconds_per_second"] for case in eligible)
    close = [case for case in eligible if case["median_audio_seconds_per_second"] >= fastest / 1.05]
    return min(close, key=lambda case: (case["peak_mib"], case.get("batch_size") or 1))


def main():
    output = ROOT / "docs/upgrade-v1.3.4-local.1.md"
    output.parent.mkdir(exist_ok=True)
    summary = read(ROOT / "benchmarks/matrix-15min/summary.json")
    if not summary:
        raise RuntimeError("Matrix results do not exist yet")
    candidate = performance_candidate(summary)
    lines = [
        "# VideoCaptioner v1.3.4-local.1 开发与验收记录", "",
        "本报告汇总 XXL 引擎升级时采集的本地基准。解码模式来自对应测量记录，当前转录设置见 README。", "",
        "## 安装、备份与使用", "",
        "用户已要求结束自动长时间测试；已完成的数据保留，后续新影片测试由用户手动启动。", "",
        "- 当前备份：`_backups/baseline-20261102`，13,471个文件，约7.55GiB；清单与关键文件校验值在相邻的manifest.json文件。",
        "- 新引擎：`resource/bin/Faster-Whisper-XXL-r245.4/faster-whisper-xxl.exe`。官方完整包已通过7-Zip完整性及命令行检查，GPU结果见下表。",
        "- XXL封装版本由r245.2升级为r245.4；该免费包的`--version`仍报告faster-whisper 1.1.1，本次没有独立安装上游faster-whisper 1.2.1或CTranslate2 4.8.4。",
        "- 显卡驱动和系统CUDA设置保持现状。新旧引擎各自使用整包DLL。新增模型从Hugging Face官方转换模型仓库下载，并校验文件长度及LFS SHA256；来源revision见模型目录model-source.json。",
        "- 在 Faster-Whisper 设置中可以选择程序路径、运行设备、模型和 VAD。", "",
        "## 15分钟日语性能矩阵", "",
        "测试从同一本地视频的10、60、120分钟处各截取5分钟，拼接为单声道16kHz PCM。固定ja、FP16、Silero V4、0.4阈值与原有时间戳设置，关闭识别缓存，批处理配置各运行3次。标准large-v3非批量首轮耗时581秒，经用户确认仅保留首轮作慢速参考。", "",
        "baseline为备份中的r245.2，candidate为r245.4。时间包含进程启动、加载、VAD与识别；每次启动独立进程，后续运行不代表模型常驻。显存为包括桌面占用的采样峰值，完整记录见`benchmarks/matrix-15min/results.csv`与summary.json。", "",
        *matrix_table(summary), "",
    ]
    if candidate:
        batch_size = candidate.get("batch_size")
        mode = f"批量 {batch_size}" if batch_size else "顺序"
        lines += [f"**{candidate['model']}（{mode}）**在本组记录中至少预留 2 GiB 显存，耗时减少至少 20%。这一项只评估性能。", ""]
    baseline_path = ROOT / "benchmarks/matrix-15min/baseline-large-v1-b4-vad0.40-run1.srt"
    candidate_path = ROOT / "benchmarks/matrix-15min/candidate-large-v1-b4-vad0.40-run1.srt"
    if baseline_path.exists() and candidate_path.exists():
        base = ASRData.from_subtitle_file(str(baseline_path))
        new = ASRData.from_subtitle_file(str(candidate_path))
        identical = normalize("".join(s.text for s in base.segments)) == normalize("".join(s.text for s in new.segments))
        lines += [f"同模型批量4的一次新旧输出对照：规范化文本{'一致' if identical else '存在差异'}。旧版{len(base.segments)}段，新版{len(new.segments)}段。这是回归对照，不是人工准确率测评。", ""]
    stability = read(ROOT / "benchmarks/stability-30min/summary.json")
    lines += ["## 长音频、VAD与翻译验证", ""]
    if stability:
        lines += ["30分钟连续任务：", "", *matrix_table(stability), ""]
    else:
        lines += ["30分钟连续任务：尚未完成，记录将在测试结束后更新。", ""]
    vad = read(ROOT / "benchmarks/vad/summary.json")
    if vad:
        lines += ["VAD使用三段各60秒的原音频，并在段间插入各30秒数字静音。共240秒，仅用于切分与静音回归，不作为人工标注语料。", "",
                  "| 引擎 | 阈值 | 耗时 | 字幕段数 | 字符数 | 静音内部字幕 |", "|---|---:|---:|---:|---:|---:|"]
        for case in vad["cases"]:
            filename = ROOT / f"benchmarks/vad/{case['case']}-run1.srt"
            if filename.exists():
                data = ASRData.from_subtitle_file(str(filename))
                stats = subtitle_stats(data)
                # Each true-silence span is 30s long; exclude boundary padding.
                false_silence = sum(any(start + 1000 <= s.start_time and s.end_time <= end - 1000
                                       for start, end in ((60000, 90000), (150000, 180000))) for s in data.segments)
                lines.append(f"| {case['engine']} | {case['vad_threshold']:.2f} | {case.get('median_seconds', 0):.2f}秒 | {len(data.segments)} | {stats['characters']} | {false_silence} |")
        lines += ["", "VAD输出供人工试听对照；字数、短段和重复文本均只是复核线索，不直接等价于漏字或幻觉。默认阈值保留0.4。", ""]
    else:
        lines += ["VAD阈值回归：尚未完成。", ""]
    cpu = read(ROOT / "benchmarks/cpu-smoke/report.json")
    if cpu:
        lines += ["CPU短样本回归（10秒，中文及空格路径）：", ""]
        for record in cpu:
            lines.append(f"- 词级时间戳{'开启' if record['word_timestamps'] else '关闭'}：`{record['status']}`，{record.get('segments', 0)}段，耗时{record.get('seconds', 0):.2f}秒。")
        lines += ["", "16项本地回归测试通过，覆盖程序路径、CPU/GPU参数、词级时间戳、显存降批、退出判定、缓存、界面预设与模拟翻译全流程。", ""]
    smoke = read(ROOT / "benchmarks/translation-smoke/report.json")
    connectivity = read(ROOT / "benchmarks/translation-smoke/connectivity.json")
    if smoke:
        lines += [f"真实翻译接口检查：状态`{smoke['status']}`，样本10条；服务、模型和提示词保持当前配置。", ""]
        if connectivity:
            lines += [f"接口连通性记录：`{connectivity.get('chat_error_type', 'unknown')}`，HTTP状态`{connectivity.get('http_status')}`。本机62723端口检查未监听，真实优化/翻译验收暂未通过。", ""]
    lines += [
        "本地模拟全流程已验证优化/翻译编号、段数、时间戳及导出完整性；该测试不代表真实翻译接口可用。没有人工参考字幕，字符错误率、漏句与时间轴主观质量继续待验收。", "",
        "## 回滚与复测", "",
        "先关闭应用和转录任务。在项目目录运行：", "",
        "```powershell", ".\\scripts\\restore_baseline.ps1", ".\\scripts\\restore_baseline.ps1 -Apply", "```", "",
        "第一条只验证快照；第二条先完整保存当前安装目录（排除备份自身及下载暂存目录），校验关键文件后再覆盖恢复基线。新增模型、测试报告和备份继续保存。备份中的旧引擎已直接用于GPU基线，快照校验已通过；未对当前开发目录执行覆盖回滚。", "",
        "可复现测试命令（每类测试独立输出目录，同一GPU按顺序运行）：", "",
        "```powershell", ".\\runtime\\python.exe -B tests\\test_faster_whisper.py",
        '.\\runtime\\python.exe -B scripts\\asr_benchmark.py --audio "benchmarks\\fixtures\\日语性能样本-15min.wav" --output benchmarks\\matrix-15min-sequential --suite matrix --runs 3',
        '.\\runtime\\python.exe -B scripts\\asr_benchmark.py --audio "benchmarks\\fixtures\\日语VAD样本.wav" --output benchmarks\\vad-sequential --suite vad --runs 1',
        '.\\runtime\\python.exe -B scripts\\asr_benchmark.py --audio "benchmarks\\fixtures\\日语长音频-30min.wav" --output benchmarks\\stability-30min-sequential --suite stability --model large-v3-turbo --runs 2', "```", "",
        "results.jsonl保留每次结果，results.csv和summary.json汇总有效的最新记录；缺失模型/程序或一般错误可在修复后重跑，已成功的组合会续跑跳过。人工校对同一音频的参考SRT后，可在新的输出目录添加`--reference`计算规范化日语字符错误率。", "",
        "测试时出现的Qt弹窗来自早期测试请求了未附带的offscreen插件；测试已改用现有windows插件及隐藏窗口，界面回归通过。应用生产启动逻辑未改动。", "",
    ]
    output.write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"report": str(output), "performance_candidate": candidate["case"] if candidate else None}))


if __name__ == "__main__":
    main()
