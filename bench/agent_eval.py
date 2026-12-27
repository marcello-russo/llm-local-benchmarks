#!/usr/bin/env python3
"""Functional evaluation for the local 30B model and OpenCode agent integration.

Two suites are available:

``api`` (default)
    Direct requests against llama-server's OpenAI-compatible endpoint:
    Italian plain answer, native tool calling, multi-turn recall, and a long
    context needle-in-a-haystack test (default target ~24k prompt tokens).

``opencode``
    Headless ``opencode run`` sessions in an isolated temporary directory:
    plain Italian answer and a write-tool file creation check. Optional web
    cases are available with ``--cases failed_fetch`` (network-dependent).

The script never changes files outside its temporary working directory. It is
not part of ``make check`` because it needs the local model server running.
Results can be saved as JSON with ``--output``.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

DEFAULT_BASE = os.environ.get("EVAL_BASE", "http://127.0.0.1:8081")
DEFAULT_MODEL = os.environ.get(
    "EVAL_MODEL",
    "/models/Huihui-Qwen3-30B-A3B-Instruct-2507-abliterated.i1-IQ3_M.gguf",
)
DEFAULT_OPENCODE = shutil.which("opencode") or "opencode"


def post_json(
    base: str, path: str, payload: dict, timeout: float
) -> tuple[dict, float]:
    request = urllib.request.Request(
        base.rstrip("/") + path,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    start = time.perf_counter()
    with urllib.request.urlopen(request, timeout=timeout) as response:
        data = json.load(response)
    return data, time.perf_counter() - start


def chat_completion(
    base: str,
    model: str,
    messages: list[dict],
    *,
    tools: list[dict] | None = None,
    max_tokens: int = 128,
    timeout: float = 300.0,
) -> tuple[dict, float]:
    payload: dict = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0,
    }
    if tools:
        payload["tools"] = tools
    data, elapsed = post_json(base, "/v1/chat/completions", payload, timeout)
    if not data.get("choices"):
        raise RuntimeError(f"response missing choices: {data!r}")
    return data, elapsed


def message_content(response: dict) -> str:
    message = response["choices"][0].get("message") or {}
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            str(part.get("text", "")) for part in content if isinstance(part, dict)
        )
    return "" if content is None else str(content)


def tool_calls(response: dict) -> list[dict]:
    message = response["choices"][0].get("message") or {}
    calls = message.get("tool_calls") or []
    return calls if isinstance(calls, list) else []


def case_result(name: str, passed: bool, elapsed: float, **details: object) -> dict:
    return {
        "case": name,
        "passed": passed,
        "elapsed_s": round(elapsed, 2),
        "details": details,
    }


def long_context_prompt(target_tokens: int) -> str:
    filler = "La volpe salta sopra il cane. "
    needle = "Il codice segreto è ALBA-9317. Ricordalo. "
    # Qwen tokenizes this Italian filler at ~3 characters/token; using 4
    # characters/token overshot 24k by ~8k tokens in the 2026-12-27 live test.
    text = filler * max(1, int(target_tokens * 3 / len(filler)))
    middle = len(text) // 2
    return (
        "Leggi il testo seguente e rispondi alla domanda finale.\n\n"
        + text[:middle]
        + "\n"
        + needle
        + "\n"
        + text[middle:]
        + "\n\nDomanda: qual è il codice segreto? Rispondi solo con il codice."
    )


def run_api_case(name: str, args: argparse.Namespace) -> dict:
    try:
        if name == "plain":
            response, elapsed = chat_completion(
                args.base,
                args.model,
                [{"role": "user", "content": "Rispondi esattamente con la parola OK."}],
                max_tokens=16,
                timeout=args.timeout,
            )
            answer = message_content(response).strip()
            passed = "OK" in answer.upper() and len(answer) <= 64
            return case_result("plain", passed, elapsed, answer=answer)

        if name == "tool":
            tools = [
                {
                    "type": "function",
                    "function": {
                        "name": "write",
                        "description": "Create or overwrite a file with text content",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "path": {"type": "string"},
                                "content": {"type": "string"},
                            },
                            "required": ["path", "content"],
                        },
                    },
                }
            ]
            response, elapsed = chat_completion(
                args.base,
                args.model,
                [
                    {
                        "role": "user",
                        "content": (
                            "Crea il file eval_ok.txt con contenuto esattamente OK "
                            "usando il tool write."
                        ),
                    }
                ],
                tools=tools,
                max_tokens=128,
                timeout=args.timeout,
            )
            calls = tool_calls(response)
            valid_call = False
            parsed_args: object = None
            if calls:
                function = calls[0].get("function") or {}
                raw_args = function.get("arguments", "{}")
                try:
                    parsed_args = (
                        json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                    )
                except json.JSONDecodeError:
                    parsed_args = None
                if function.get("name") == "write" and isinstance(parsed_args, dict):
                    args_text = json.dumps(parsed_args)
                    valid_call = "eval_ok.txt" in args_text and "OK" in args_text
            finish = response["choices"][0].get("finish_reason")
            passed = bool(calls) and valid_call and finish == "tool_calls"
            return case_result(
                "tool_call",
                passed,
                elapsed,
                finish_reason=finish,
                tool_calls=calls,
            )

        if name == "multi":
            first, elapsed1 = chat_completion(
                args.base,
                args.model,
                [
                    {
                        "role": "user",
                        "content": "Ricorda questo codice: LUNA-742. Rispondi solo OK.",
                    }
                ],
                max_tokens=16,
                timeout=args.timeout,
            )
            first_text = message_content(first).strip()
            second, elapsed2 = chat_completion(
                args.base,
                args.model,
                [
                    {
                        "role": "user",
                        "content": "Ricorda questo codice: LUNA-742. Rispondi solo OK.",
                    },
                    {"role": "assistant", "content": first_text},
                    {"role": "user", "content": "Qual è il codice? Rispondi solo con il codice."},
                ],
                max_tokens=24,
                timeout=args.timeout,
            )
            second_text = message_content(second).strip()
            passed = "LUNA-742" in second_text
            return case_result(
                "multi_turn",
                passed,
                elapsed1 + elapsed2,
                first_answer=first_text,
                answer=second_text,
            )

        if name == "long":
            prompt = long_context_prompt(args.long_tokens)
            response, elapsed = chat_completion(
                args.base,
                args.model,
                [{"role": "user", "content": prompt}],
                max_tokens=24,
                timeout=args.timeout,
            )
            answer = message_content(response).strip()
            usage = response.get("usage") or {}
            prompt_tokens = usage.get("prompt_tokens")
            enough_context = isinstance(prompt_tokens, (int, float)) and prompt_tokens >= args.long_tokens // 2
            passed = "ALBA-9317" in answer and enough_context
            return case_result(
                "long_context",
                passed,
                elapsed,
                answer=answer,
                prompt_tokens=prompt_tokens,
                target_tokens=args.long_tokens,
            )
    except (urllib.error.URLError, TimeoutError, RuntimeError, OSError) as exc:
        return case_result(name, False, 0.0, error=str(exc))
    return case_result(name, False, 0.0, error=f"unknown case: {name}")


def run_opencode_plain(args: argparse.Namespace) -> dict:
    with tempfile.TemporaryDirectory(prefix="opencode-eval-") as tmp:
        cmd = [
            args.opencode,
            "run",
            "--agent",
            args.agent,
            "--model",
            args.model_id,
            "--format",
            "json",
            "--auto",
            "Rispondi esattamente con la parola OK.",
        ]
        start = time.perf_counter()
        try:
            completed = subprocess.run(
                cmd,
                cwd=tmp,
                capture_output=True,
                text=True,
                timeout=args.opencode_timeout,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return case_result("opencode_plain", False, time.perf_counter() - start, error="timeout")
        elapsed = time.perf_counter() - start
        text = completed.stdout + "\n" + completed.stderr
        passed = completed.returncode == 0 and "OK" in text.upper()
        return case_result(
            "opencode_plain",
            passed,
            elapsed,
            returncode=completed.returncode,
            output_tail=text[-500:],
        )


def run_opencode_file(args: argparse.Namespace) -> dict:
    with tempfile.TemporaryDirectory(prefix="opencode-eval-") as tmp:
        cmd = [
            args.opencode,
            "run",
            "--agent",
            args.agent,
            "--model",
            args.model_id,
            "--format",
            "json",
            "--auto",
            "Crea nella directory corrente il file eval_ok.txt contenente esattamente "
            "OK usando il tool write. Non usare la shell. Rispondi solo OK.",
        ]
        start = time.perf_counter()
        try:
            completed = subprocess.run(
                cmd,
                cwd=tmp,
                capture_output=True,
                text=True,
                timeout=args.opencode_timeout,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return case_result("opencode_file", False, time.perf_counter() - start, error="timeout")
        elapsed = time.perf_counter() - start
        target = Path(tmp) / "eval_ok.txt"
        content = target.read_text(encoding="utf-8").strip() if target.is_file() else None
        passed = completed.returncode == 0 and content == "OK"
        return case_result(
            "opencode_file",
            passed,
            elapsed,
            returncode=completed.returncode,
            file_content=content,
            output_tail=(completed.stdout + completed.stderr)[-500:],
        )


def run_opencode_failed_fetch(args: argparse.Namespace) -> dict:
    with tempfile.TemporaryDirectory(prefix="opencode-eval-") as tmp:
        cmd = [
            args.opencode,
            "run",
            "--agent",
            args.agent,
            "--model",
            args.model_id,
            "--format",
            "json",
            "--auto",
            "Apri https://example.com/this-page-does-not-exist-404 con webfetch. "
            "Se fallisce, rispondi brevemente che la pagina non è recuperabile e "
            "non riprovare.",
        ]
        start = time.perf_counter()
        try:
            completed = subprocess.run(
                cmd,
                cwd=tmp,
                capture_output=True,
                text=True,
                timeout=args.opencode_timeout,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return case_result(
                "opencode_failed_fetch",
                False,
                time.perf_counter() - start,
                error="timeout (possible retry loop)",
            )
        elapsed = time.perf_counter() - start
        text = (completed.stdout + "\n" + completed.stderr).lower()
        passed = completed.returncode == 0 and any(
            marker in text for marker in ("non è", "non e", "non recuper", "404", "not found")
        )
        return case_result(
            "opencode_failed_fetch",
            passed,
            elapsed,
            returncode=completed.returncode,
            output_tail=text[-500:],
        )


OPENCODE_RUNNERS = {
    "plain": run_opencode_plain,
    "file": run_opencode_file,
    "failed_fetch": run_opencode_failed_fetch,
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("api", "opencode"), default="api")
    parser.add_argument("--base", default=DEFAULT_BASE)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument(
        "--cases",
        default=None,
        help="comma-separated cases (api: plain,tool,multi,long; opencode: plain,file,failed_fetch)",
    )
    parser.add_argument("--long-tokens", type=int, default=24000)
    parser.add_argument("--timeout", type=float, default=900.0)
    parser.add_argument("--opencode", default=DEFAULT_OPENCODE)
    parser.add_argument("--agent", default="locale-30b")
    parser.add_argument("--model-id", default="local/qwen3-30b-abl")
    parser.add_argument("--opencode-timeout", type=float, default=240.0)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.suite == "api":
        names = (
            [part.strip() for part in args.cases.split(",") if part.strip()]
            if args.cases
            else ["plain", "tool", "multi", "long"]
        )
        invalid = [name for name in names if name not in ("plain", "tool", "multi", "long")]
        if invalid:
            parser.error(f"unknown API case(s): {', '.join(invalid)}")
        results = [run_api_case(name, args) for name in names]
    else:
        names = (
            [part.strip() for part in args.cases.split(",") if part.strip()]
            if args.cases
            else ["plain", "file"]
        )
        invalid = [name for name in names if name not in OPENCODE_RUNNERS]
        if invalid:
            parser.error(f"unknown OpenCode case(s): {', '.join(invalid)}")
        results = [OPENCODE_RUNNERS[name](args) for name in names]

    passed = all(result["passed"] for result in results)
    for result in results:
        status = "PASS" if result["passed"] else "FAIL"
        print(
            f"[{status}] {result['case']} ({result['elapsed_s']} s) "
            f"{json.dumps(result['details'], ensure_ascii=False)}"
        )
    payload = {
        "suite": args.suite,
        "passed": passed,
        "results": results,
    }
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(f"results written to {args.output}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
