# -*- coding: utf-8 -*-
"""CLI backend discovery, command construction, decision parsing, and subprocess execution."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple
from uuid import uuid4

from app.core.subtitle_processor.agent_review.models import (
    AGENT_BACKEND_ANTIGRAVITY,
    AGENT_BACKEND_CLAUDE,
    AGENT_BACKEND_CODEX,
    AGENT_BACKEND_CUSTOM,
    AGENT_BACKEND_LABELS,
    AGENT_CLI_RESULT_RECEIPT,
    AGENT_DECISIONS_JSON_SCHEMA,
    AGENT_PACK_SCHEMA_VERSION,
    HIDDEN,
    VALID_ACTIONS,
    VALID_CONFIDENCES,
    AgentDecision,
    AgentDecisionBundle,
    AgentReviewPackInfo,
)
from app.core.subtitle_processor.translation_state import atomic_write_json
from app.core.utils.cancellation import check_cancelled, run_process
from app.core.utils.logger import setup_logger

logger = setup_logger("agent_reviewer")


def _candidate_cli_paths(exe_name: str) -> List[Path]:
    """Well-known install locations checked when a CLI is not yet on the current process PATH."""
    home = Path.home()
    local_app = Path(os.environ.get("LOCALAPPDATA") or (home / "AppData" / "Local"))
    roaming_app = Path(os.environ.get("APPDATA") or (home / "AppData" / "Roaming"))
    if exe_name == "agy":
        return [
            local_app / "agy" / "bin" / "agy.exe",
            local_app / "agy" / "bin" / "agy.cmd",
            home / ".local" / "bin" / "agy.exe",
            home / ".local" / "bin" / "agy",
        ]
    if exe_name == "codex":
        found: List[Path] = []
        codex_bin_root = local_app / "OpenAI" / "Codex" / "bin"
        try:
            if codex_bin_root.is_dir():
                bins = sorted(
                    codex_bin_root.glob("*/codex.exe"),
                    key=lambda p: p.stat().st_mtime if p.is_file() else 0,
                    reverse=True,
                )
                found.extend(bins)
        except OSError:
            pass
        found.extend(
            [
                roaming_app / "npm" / "codex.cmd",
                home / ".local" / "bin" / "codex.exe",
                home / ".local" / "bin" / "codex",
            ]
        )
        return found
    if exe_name == "claude":
        return [
            home / ".local" / "bin" / "claude.exe",
            home / ".local" / "bin" / "claude",
            roaming_app / "npm" / "claude.cmd",
        ]
    return []


def _run_cli_process(argv: Sequence[str], *, run_process_fn: Callable = run_process, **kwargs):
    if os.name != "nt" or not argv[0].lower().endswith((".cmd", ".bat")):
        return run_process_fn(argv, **kwargs)

    # CMD consumes its own outer quotes. Pass values via one round of environment
    # expansion so a literal percent or shell punctuation in a path stays data.
    env = dict(os.environ)
    arg_refs = []
    for idx, arg in enumerate(argv):
        if any(char in arg for char in ('"', "\r", "\n")):
            raise ValueError("Windows 批处理命令的单个参数不能包含引号或换行，请改用可执行文件。")
        name = f"VIDEOCAPTIONER_CLI_ARG_{idx}"
        env[name] = arg
        arg_refs.append(f'"%{name}%"')
    command = " ".join(arg_refs)
    interpreter = str(Path(os.environ["SystemRoot"]) / "System32" / "cmd.exe")
    return run_process_fn(
        f'cmd.exe /d /s /v:off /c "{command}"',
        executable=interpreter,
        env=env,
        **kwargs,
    )


def _resolve_agent_cli_with_version(
    exe_name: str,
    *,
    candidate_paths_fn: Callable[[str], List[Path]] = _candidate_cli_paths,
    run_process_fn: Callable = run_process,
) -> Tuple[Optional[str], str]:
    """Find a working CLI executable and capture its `--version` summary in a single probe."""
    check_cancelled()
    paths = [shutil.which(exe_name)]
    if os.name == "nt":
        paths.append(shutil.which(f"{exe_name}.exe"))
    for p in candidate_paths_fn(exe_name):
        check_cancelled()
        try:
            if p.is_file():
                paths.append(str(p))
        except OSError:
            continue
    for executable in dict.fromkeys(p for p in paths if p):
        try:
            result = _run_cli_process(
                [executable, "--version"],
                run_process_fn=run_process_fn,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=4,
                creationflags=HIDDEN,
            )
        except (OSError, ValueError, subprocess.TimeoutExpired):
            continue
        if result.returncode == 0:
            raw_out = getattr(result, "stdout", None) or getattr(result, "stderr", None) or ""
            out = str(raw_out).strip().splitlines()
            first_line = out[0].strip() if out else ""
            return executable, first_line
    return None, ""


def resolve_agent_cli_executable(
    exe_name: str,
    *,
    candidate_paths_fn: Callable[[str], List[Path]] = _candidate_cli_paths,
    run_process_fn: Callable = run_process,
) -> Optional[str]:
    """Find a working CLI, including a native executable shadowed by a broken wrapper."""
    executable, _ = _resolve_agent_cli_with_version(
        exe_name,
        candidate_paths_fn=candidate_paths_fn,
        run_process_fn=run_process_fn,
    )
    return executable


def _split_cli_template(template: str) -> List[str]:
    if os.name != "nt":
        return shlex.split(template)
    import ctypes
    from ctypes import wintypes

    split = ctypes.windll.shell32.CommandLineToArgvW
    split.argtypes = [wintypes.LPCWSTR, ctypes.POINTER(ctypes.c_int)]
    split.restype = ctypes.POINTER(wintypes.LPWSTR)
    count = ctypes.c_int()
    argv = split(template.strip(), ctypes.byref(count))
    if not argv:
        raise ValueError("无法解析自定义命令")
    try:
        return list(argv[: count.value])
    finally:
        free = ctypes.windll.kernel32.LocalFree
        free.argtypes = [wintypes.HLOCAL]
        free.restype = wintypes.HLOCAL
        free(ctypes.cast(argv, ctypes.c_void_p))


def detect_available_agent_clis(
    *,
    resolve_fn: Callable[[str], Optional[str]] = resolve_agent_cli_executable,
) -> Dict[str, Optional[str]]:
    """Detect installed local coding/multimodal agent CLIs on PATH and standard install dirs."""
    return {
        AGENT_BACKEND_CODEX: resolve_fn("codex"),
        AGENT_BACKEND_ANTIGRAVITY: resolve_fn("agy"),
        AGENT_BACKEND_CLAUDE: resolve_fn("claude"),
    }


def probe_agent_cli(
    backend: str,
    *,
    custom_template: str = "",
    resolve_fn: Optional[Callable[[str], Optional[str]]] = None,
    candidate_paths_fn: Callable[[str], List[Path]] = _candidate_cli_paths,
    run_process_fn: Callable = run_process,
) -> Tuple[bool, str]:
    """Quick non-mutating health check (`--version`) for a configured Agent CLI backend."""
    exe_map = {
        AGENT_BACKEND_CODEX: "codex",
        AGENT_BACKEND_ANTIGRAVITY: "agy",
        AGENT_BACKEND_CLAUDE: "claude",
    }
    if backend == AGENT_BACKEND_CUSTOM:
        tmpl = (custom_template or "").strip()
        if not tmpl:
            return False, "请先填写自定义命令模板"
        tokens = _split_cli_template(tmpl)
        if not tokens:
            return False, "自定义命令模板为空"
        found = shutil.which(tokens[0]) or (tokens[0] if Path(tokens[0]).is_file() else None)
        return (True, f"命令已找到：{found}") if found else (False, f"未找到命令：{tokens[0]}")
    exe_name = exe_map.get(backend)
    if not exe_name:
        return False, f"未知后端：{backend}"
    if resolve_fn is None or resolve_fn is resolve_agent_cli_executable:
        resolved, first_line = _resolve_agent_cli_with_version(
            exe_name,
            candidate_paths_fn=candidate_paths_fn,
            run_process_fn=run_process_fn,
        )
        if not resolved:
            return False, f"未检测到 `{exe_name}`，请先安装对应 CLI"
        return True, f"可用：{first_line or resolved}"
    resolved = resolve_fn(exe_name)
    if not resolved:
        return False, f"未检测到 `{exe_name}`，请先安装对应 CLI"
    try:
        proc = _run_cli_process(
            [resolved, "--version"],
            run_process_fn=run_process_fn,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
            creationflags=HIDDEN,
        )
        out = (proc.stdout or proc.stderr or "").strip().splitlines()
        first_line = out[0].strip() if out else ""
        if proc.returncode == 0:
            return True, f"可用：{first_line or resolved}"
        return False, f"执行失败（退出码 {proc.returncode}）：{first_line}"
    except Exception as exc:
        check_cancelled()
        return False, f"检测失败：{exc}"


def _resolve_cli_argv(
    exe_name: str,
    args: Sequence[str],
    *,
    resolve_fn: Callable[[str], Optional[str]] = resolve_agent_cli_executable,
) -> List[str]:
    resolved = resolve_fn(exe_name)
    if not resolved:
        raise FileNotFoundError(
            f"未在系统 PATH 或默认目录中找到 `{exe_name}` 命令，请先安装配置对应 CLI，或改用「导出核查包」交给当前对话里的 Antigravity 裁判。"
        )
    return [resolved, *args]


def _ensure_decisions_schema(pack_dir: Path) -> Path:
    schema_path = pack_dir / "decisions.schema.json"
    if not schema_path.is_file():
        pack_dir.mkdir(parents=True, exist_ok=True)
        schema_path.write_text(
            json.dumps(AGENT_DECISIONS_JSON_SCHEMA, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    return schema_path


def build_agent_cli_command(
    backend: str,
    pack_info: AgentReviewPackInfo,
    *,
    custom_template: str = "",
    timeout: int = 600,
    resolve_fn: Callable[[str], Optional[str]] = resolve_agent_cli_executable,
) -> Tuple[List[str], Optional[Path]]:
    """Build subprocess argv (and optional last-message output path) for a CLI agent backend."""
    pack_dir = Path(pack_info.pack_dir).resolve()
    decisions_path = Path(pack_info.decisions_path)
    last_msg_path = pack_dir / f".agent_last_message-{uuid4().hex}.txt"
    schema_path = _ensure_decisions_schema(pack_dir)

    audio_hint = (
        "请务必逐条用读文件工具试听 clips/*.wav 原声片段，"
        if getattr(pack_info, "audio_clip_count", 0) > 0
        else ""
    )
    concise_prompt = (
        f"请阅读目录 {pack_dir} 中的 PROMPT.md 和 manifest.json，{audio_hint}"
        f"完成全部 {pack_info.item_count} 条字幕核查裁判，原样回传 manifest.json 的 batch_id，"
        f"将严格符合 schema 的 JSON 写入 {decisions_path.name}（同时在最终回复中返回该 JSON）。"
    )

    if backend == AGENT_BACKEND_CODEX:
        (pack_dir / ".agent_codex_prompt.txt").write_text(concise_prompt, encoding="utf-8")
        argv = _resolve_cli_argv(
            "codex",
            [
                "exec",
                "--skip-git-repo-check",
                "--ephemeral",
                "--sandbox",
                "workspace-write",
                "-C",
                str(pack_dir),
                "--output-schema",
                str(schema_path),
                "-o",
                str(last_msg_path),
                "-",
            ],
            resolve_fn=resolve_fn,
        )
        return argv, last_msg_path

    if backend == AGENT_BACKEND_ANTIGRAVITY:
        argv = _resolve_cli_argv(
            "agy",
            [
                "-p",
                concise_prompt,
                "--add-dir",
                str(pack_dir),
                "--mode",
                "accept-edits",
                "--output-format",
                "json",
                "--json-schema",
                str(schema_path),
                "--print-timeout",
                f"{max(60, int(timeout))}s",
            ],
            resolve_fn=resolve_fn,
        )
        return argv, None

    if backend == AGENT_BACKEND_CLAUDE:
        argv = _resolve_cli_argv(
            "claude",
            [
                "-p",
                concise_prompt,
                "--add-dir",
                str(pack_dir),
            ],
            resolve_fn=resolve_fn,
        )
        return argv, None

    if backend == AGENT_BACKEND_CUSTOM:
        tmpl = (custom_template or "").strip()
        if not tmpl:
            raise ValueError("请先在「配置 Agent 后端」中填写自定义命令模板。")
        values = dict(
            pack_dir=str(pack_dir),
            manifest=str(pack_info.manifest_path),
            prompt_file=str(pack_info.prompt_path),
            decisions=str(decisions_path),
            schema=str(schema_path),
            prompt=concise_prompt,
        )
        argv = [token.format(**values) for token in _split_cli_template(tmpl)]
        if not argv:
            raise ValueError("自定义 Agent 命令解析为空。")
        if os.name == "nt":
            resolved = shutil.which(argv[0])
            if resolved and resolved.lower().endswith((".cmd", ".bat")):
                argv[0] = resolved
        return argv, None

    raise ValueError(f"不支持的 Agent 后端：{backend}")


_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")


def _unwrap_decisions_object(obj: Any) -> Optional[dict]:
    """Unwrap either a direct decisions payload or an `agy --output-format json` envelope."""
    if isinstance(obj, list):
        return {"decisions": obj}
    if not isinstance(obj, dict):
        return None
    if str(obj.get("status") or "").upper() in ("ERROR", "FAILED", "CANCELLED"):
        raise ValueError(f"Agent CLI 返回错误：{obj.get('error') or obj['status']}")
    if isinstance(obj.get("decisions"), list):
        return obj
    structured = obj.get("structured_output")
    if isinstance(structured, dict) and isinstance(structured.get("decisions"), list):
        return structured
    if isinstance(structured, str) and structured.strip():
        nested = _extract_decisions_from_text(structured)
        if nested is not None:
            return nested
    for text_key in ("response", "result", "output", "text", "message", "content"):
        val = obj.get(text_key)
        if isinstance(val, dict):
            nested = _unwrap_decisions_object(val)
            if nested is not None:
                return nested
        elif isinstance(val, str) and val.strip():
            nested = _extract_decisions_from_text(val)
            if nested is not None:
                return nested
    return None


def _extract_decisions_from_text(raw_text: str) -> Optional[dict]:
    if not raw_text or not raw_text.strip():
        return None
    text = _ANSI_ESCAPE_RE.sub("", raw_text).strip().lstrip("\ufeff")
    try:
        payload = _unwrap_decisions_object(json.loads(text))
        if payload is not None:
            return payload
    except json.JSONDecodeError:
        pass
    for block in reversed(re.findall(r"```(?:json)?\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)):
        try:
            payload = _unwrap_decisions_object(json.loads(block))
        except json.JSONDecodeError:
            continue
        if payload is not None:
            return payload
    decoder = json.JSONDecoder()
    for match in reversed(list(re.finditer(r"(?m)^\{", text))):
        try:
            obj, _end = decoder.raw_decode(text, match.start())
        except json.JSONDecodeError:
            continue
        payload = _unwrap_decisions_object(obj)
        if payload is not None:
            return payload
    return None


def parse_agent_decisions_dict(payload: Any, *, raw_source: str = "") -> AgentDecisionBundle:
    if not isinstance(payload, dict) or not isinstance(payload.get("decisions"), list):
        raise ValueError("裁决文件缺少有效的 decisions 列表。")
    if (
        payload.get("schema_version") != AGENT_PACK_SCHEMA_VERSION
        or not isinstance(payload.get("batch_id"), str)
        or not payload["batch_id"].strip()
    ):
        raise ValueError("裁决缺少当前协议的批次号。请重新导出核查包并按 PROMPT.md 生成裁决。")
    decisions: List[AgentDecision] = []
    seen_ids: Set[str] = set()
    for entry in payload.get("decisions") or ():
        if not isinstance(entry, dict):
            raise ValueError("裁决列表中的每一项都必须是 JSON 对象。")
        if any(
            not isinstance(entry.get(key, ""), str)
            for key in ("item_id", "action", "confidence", "new_original", "new_translation", "reason")
        ):
            raise ValueError("裁决的标识、动作、置信度和文本必须为字符串。")
        item_id = str(entry.get("item_id") or "").strip()
        if not item_id or item_id in seen_ids:
            raise ValueError("裁决包含空白或重复的 item_id，请检查后重新导入。")
        action = str(entry.get("action") or "needs_human").strip().lower()
        suggestion = entry.get("suggestion") if action == "needs_human" else None
        if not isinstance(suggestion, dict) or suggestion.get("kind") not in ("linked", "split", "retime", "insert"):
            suggestion = {}
        if action not in VALID_ACTIONS:
            action = "needs_human"
        confidence = str(entry.get("confidence") or "medium").strip().lower()
        if confidence not in VALID_CONFIDENCES:
            confidence = "medium"
        decisions.append(
            AgentDecision(
                item_id=item_id,
                action=action,
                suggestion=suggestion,
                confidence=confidence,
                new_original=str(entry.get("new_original") or "").strip(),
                new_translation=str(entry.get("new_translation") or "").strip(),
                reason=str(entry.get("reason") or "").strip(),
            )
        )
        seen_ids.add(item_id)
    return AgentDecisionBundle(
        decisions=decisions,
        agent_name=str(payload.get("agent_name") or "").strip(),
        audio_listened=payload.get("audio_listened") is True,
        batch_id=payload["batch_id"].strip(),
        raw_source=raw_source,
    )


def _canonical_decisions_hash(payload: dict) -> str:
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def load_agent_decisions(path: Path | str, *, require_cli_result: bool = False) -> AgentDecisionBundle:
    p = Path(path)
    receipt = p.parent / AGENT_CLI_RESULT_RECEIPT
    if require_cli_result and not receipt.is_file():
        raise ValueError("此自动裁判批次尚未成功完成，请重新运行 Agent。")
    if not p.is_file():
        raise FileNotFoundError(f"找不到裁决文件：{p}")
    parsed = _unwrap_decisions_object(json.loads(p.read_text(encoding="utf-8-sig")))
    if parsed is None:
        raise ValueError(f"无法解析裁决文件为合法 JSON：{p.name}")
    if require_cli_result and json.loads(receipt.read_text(encoding="utf-8")) != {
        "batch_id": parsed.get("batch_id"),
        "decisions_sha256": _canonical_decisions_hash(parsed),
    }:
        raise ValueError("此裁决与 CLI 成功完成时的结果不同，请重新运行 Agent。")
    return parse_agent_decisions_dict(parsed, raw_source=str(p))


def _publish_agent_cli_result(pack: AgentReviewPackInfo, bundle: AgentDecisionBundle) -> None:
    if bundle.batch_id != pack.batch_id:
        raise ValueError("裁决的批次号与本轮核查包不一致。")
    payload = {
        "schema_version": AGENT_PACK_SCHEMA_VERSION,
        "batch_id": bundle.batch_id,
        "agent_name": bundle.agent_name,
        "audio_listened": bundle.audio_listened,
        "decisions": [decision.to_dict() for decision in bundle.decisions],
    }
    atomic_write_json(pack.decisions_path, payload, keep_backup=False)
    check_cancelled()
    atomic_write_json(
        pack.pack_dir / AGENT_CLI_RESULT_RECEIPT,
        {
            "batch_id": bundle.batch_id,
            "decisions_sha256": _canonical_decisions_hash(payload),
        },
        keep_backup=False,
    )


def _agent_failure_hint(stdout: str, stderr: str, *, pack_dir: Optional[Path] = None) -> str:
    output = f"{stderr[-6000:]}\n{stdout[-6000:]}".casefold()
    if any(marker in output for marker in ("usage limit", "quota exceeded", "resource_exhausted", "too many requests")):
        return "Agent 服务配额或请求频率受限，请等待额度恢复，或在配置中选择其他后端。"
    if any(marker in output for marker in ("headless mode cannot prompt", "permission denied", "auto-denied")):
        dir_hint = f"（核查目录：{pack_dir}）" if pack_dir is not None else ""
        return f"Agent 拒绝读取或写入核查包{dir_hint}。请在对应 CLI 中放行该目录的读写权限。"
    if any(marker in output for marker in ("unexpected eof", "closed network connection", "connection reset", "proxyconnect")):
        return "Agent 与服务端的连接中断，请检查网络或代理后重试。"
    return ""


def run_agent_cli(
    backend: str,
    pack_info: AgentReviewPackInfo,
    *,
    custom_template: str = "",
    timeout: int = 600,
    progress: Optional[Callable[[int, str], None]] = None,
    resolve_fn: Callable[[str], Optional[str]] = resolve_agent_cli_executable,
    run_process_fn: Callable = run_process,
) -> AgentDecisionBundle:
    """Invoke a configured local CLI agent on `pack_info` and capture `decisions.json`."""
    check_cancelled()
    argv, last_msg_path = build_agent_cli_command(
        backend,
        pack_info,
        custom_template=custom_template,
        timeout=timeout,
        resolve_fn=resolve_fn,
    )
    label = AGENT_BACKEND_LABELS.get(backend, backend)
    if progress:
        progress(65, f"正在调用 {label} 裁判 {pack_info.item_count} 条核查项…")
    logger.info("启动 Agent CLI 裁判: backend=%s pack=%s", backend, pack_info.pack_dir)

    def output_stamp():
        try:
            stat = pack_info.decisions_path.stat()
        except FileNotFoundError:
            return None
        return stat.st_ino, stat.st_mtime_ns, stat.st_size

    previous_output = output_stamp()
    codex_prompt_file = Path(pack_info.pack_dir) / ".agent_codex_prompt.txt"
    extra_run_kwargs: Dict[str, Any] = {}
    if progress is not None:
        extra_run_kwargs["heartbeat"] = lambda elapsed: progress(
            65,
            f"正在调用 {label} 裁判 {pack_info.item_count} 条核查项（已耗时 {int(elapsed)} 秒）…",
        )
    try:
        if backend == AGENT_BACKEND_CODEX and codex_prompt_file.is_file():
            with codex_prompt_file.open("rb") as prompt_fh:
                proc = _run_cli_process(
                    argv,
                    run_process_fn=run_process_fn,
                    cwd=str(pack_info.pack_dir),
                    stdin=prompt_fh,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=timeout,
                    creationflags=HIDDEN,
                    **extra_run_kwargs,
                )
        else:
            proc = _run_cli_process(
                argv,
                run_process_fn=run_process_fn,
                cwd=str(pack_info.pack_dir),
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
                creationflags=HIDDEN,
                **extra_run_kwargs,
            )
    except subprocess.TimeoutExpired as exc:
        logger.error(
            "Agent CLI 裁判超时: backend=%s timeout=%ss items=%d pack=%s",
            backend,
            timeout,
            pack_info.item_count,
            pack_info.pack_dir,
        )
        raise RuntimeError(
            f"{label} 执行超时（超过 {timeout} 秒，本批共 {pack_info.item_count} 条）。"
        ) from exc
    check_cancelled()

    if proc.returncode:
        err_tail = (proc.stderr or "").strip()[-400:]
        out_tail = (proc.stdout or "").strip()[-400:]
        tail = (err_tail or out_tail)[-300:]
        logger.error(
            "Agent CLI 裁判返回非零退出码: backend=%s code=%s pack=%s stderr=%s stdout=%s",
            backend,
            proc.returncode,
            pack_info.pack_dir,
            err_tail,
            out_tail,
        )
        hint = _agent_failure_hint(proc.stdout or "", proc.stderr or "", pack_dir=Path(pack_info.pack_dir))
        detail = f"{hint}\n原始输出：{tail}" if (hint and tail) else (hint or tail)
        raise RuntimeError(f"{label} 运行失败（退出码 {proc.returncode}）。{detail}")

    def check_batch(bundle: AgentDecisionBundle) -> AgentDecisionBundle:
        if bundle.batch_id != pack_info.batch_id:
            raise ValueError("裁决的批次号与本轮核查包不一致。")
        return bundle

    invalid_output = ""
    current_output = output_stamp()
    if current_output is not None and current_output != previous_output:
        try:
            return check_batch(load_agent_decisions(pack_info.decisions_path))
        except (OSError, ValueError) as exc:
            invalid_output = str(exc)
            logger.warning("本轮裁决文件无效，尝试读取 CLI 最终回复：%s", exc)

    for source in (last_msg_path, "stdout"):
        if source is None:
            continue
        try:
            candidate_text = source.read_text(encoding="utf-8-sig") if isinstance(source, Path) else proc.stdout
            parsed = _extract_decisions_from_text(candidate_text)
            if parsed is None:
                continue
            source_label = str(source)
            bundle = check_batch(parse_agent_decisions_dict(parsed, raw_source=source_label))
        except FileNotFoundError:
            continue
        except (OSError, ValueError) as exc:
            invalid_output = str(exc)
            continue
        atomic_write_json(pack_info.decisions_path, parsed, keep_backup=False)
        return bundle

    if invalid_output:
        logger.error(
            "Agent CLI 未返回有效裁决: backend=%s pack=%s reason=%s",
            backend,
            pack_info.pack_dir,
            invalid_output,
        )
        raise ValueError(f"{label} 未返回本批次的有效裁决：{invalid_output}")
    stdout_tail = (proc.stdout or "").strip()[-1000:]
    stderr_tail = (proc.stderr or "").strip()[-1000:]
    logger.error(
        "Agent CLI 未生成 decisions.json: backend=%s code=%s pack=%s stderr=%s stdout=%s",
        backend,
        proc.returncode,
        pack_info.pack_dir,
        stderr_tail,
        stdout_tail,
    )
    raw_tail = (stderr_tail or stdout_tail)[-300:]
    hint = _agent_failure_hint(proc.stdout or "", proc.stderr or "", pack_dir=Path(pack_info.pack_dir))
    summary_tail = f"{hint}\n原始输出：{raw_tail}" if (hint and raw_tail) else (hint or raw_tail)
    raise RuntimeError(
        f"{label} 未生成有效的 decisions.json（退出码 {proc.returncode}）。"
        + (f"\n输出摘要：{summary_tail}" if summary_tail else "")
    )
