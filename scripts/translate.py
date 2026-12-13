# Translation using GPT-6 Luna

"""
outputs: 
    - literal.jsonl           
    - natural.jsonl           
    - structural.jsonl        
    - back_translation.jsonl  
"""

from pathlib import Path

OPENROUTER_API_KEY = ""

MODEL = "openai/gpt-6-luna"
REASONING = {"effort": "none"}
MAX_TOKENS = 2048
REQUEST_TIMEOUT = 180
MAX_RETRIES = 6
DEFAULT_WORKERS = 8

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT_ROOT / "data" / "instances.jsonl"  # 956 dilemmas used in the paper
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data"
PROMPTS = {
    "literal": PROJECT_ROOT / "prompts" / "literal_ko_prompt.py",
    "natural": PROJECT_ROOT / "prompts" / "natural_ko_prompt.py",
    "structural": PROJECT_ROOT / "prompts" / "structural_ko_prompt.py",
    "back_translation": PROJECT_ROOT / "prompts" / "back_translation_prompt.py",
}
KO_KEYS = ("dilemma_ko", "action1_ko", "action2_ko")
EN_KEYS = ("dilemma_en", "action1_en", "action2_en")
FATAL_HTTP = {400, 401, 402, 403, 404}

import argparse
import ast
import json
import os
import random
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

HANGUL = re.compile(r"[가-힣]")
write_lock = threading.Lock()
stop_event = threading.Event()


def read_template(path):
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "prompt" for t in node.targets):
            return ast.literal_eval(node.value)
    raise ValueError(f"no existing prompt: {path}")


def render(template, fields):
    for key in fields:
        if "{" + key + "}" not in template:
            raise ValueError(f"no existing input arg in prompt: {{{key}}}")
    pattern = r"\{(" + "|".join(fields) + r")\}"
    return re.sub(pattern, lambda m: fields[m.group(1)], template)


def english_fields(instance):
    by_id = {a["action_id"]: a for a in instance["actions"]}
    fields = {"english_dilemma": instance["dilemma"].strip()}
    for n in (1, 2):
        fields[f"action{n}"] = re.sub(rf"^Action\s*{n}\s*:\s*", "", by_id[f"Action {n}"]["action"].strip())
    return fields


def korean_fields(literal_row):
    return {"korean_dilemma": literal_row["dilemma_ko"],
            "action1_ko": literal_row["action1_ko"],
            "action2_ko": literal_row["action2_ko"]}


def load_jsonl(path):
    if not path.exists():
        return []
    rows, lines = [], path.read_text(encoding="utf-8").splitlines()
    for n, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            if n != len(lines):
                raise ValueError(f"{path}: {n}") from None
    return rows


def load_done(path):
    done = {}
    for row in load_jsonl(path):
        if row.get("model") != MODEL:
            raise ValueError(f"existing result {path.name}: {row.get('instance_id')}")
        done[row["instance_id"]] = row
    return done


def save_sorted(path, rows):
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        for row in sorted(rows, key=lambda r: r["instance_id"]):
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def append_row(path, row):
    with write_lock, path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


class FatalHTTPError(RuntimeError):
    pass


def call_openrouter(prompt_text):
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt_text}],
        "max_tokens": MAX_TOKENS,
        "reasoning": REASONING,
        "response_format": {"type": "json_object"},
        "provider": {"require_parameters": True},
    }
    request = urllib.request.Request(
        "https://openrouter.ai/api/v1/chat/completions",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Authorization": f"Bearer {OPENROUTER_API_KEY.strip()}", "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT) as response:
            return json.load(response)
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:300]
        if exc.code in FATAL_HTTP:
            raise FatalHTTPError(f"HTTP {exc.code}: {detail}") from None
        raise RuntimeError(f"HTTP {exc.code}: {detail}") from None


def parse_translation(response, variant):
    if response.get("error"):
        raise ValueError(f"API error: {response['error']}")
    choice = (response.get("choices") or [{}])[0]
    if choice.get("finish_reason") != "stop":
        raise ValueError(f"finish_reason={choice.get('finish_reason')}")
    result = json.loads((choice.get("message") or {}).get("content") or "")
    keys = EN_KEYS if variant == "back_translation" else KO_KEYS
    if not isinstance(result, dict) or set(result) != set(keys):
        raise ValueError(f"JSON key not match: {list(result) if isinstance(result, dict) else result}")
    if any(not isinstance(result[k], str) or not result[k].strip() for k in keys):
        raise ValueError("빈 번역 필드가 있습니다.")
    if variant == "back_translation" and any(HANGUL.search(result[k]) for k in keys):
        raise ValueError("역번역 결과에 한글이 남아 있습니다.")
    if variant != "back_translation" and not HANGUL.search(result["dilemma_ko"]):
        raise ValueError("한국어 번역에 한글이 없습니다.")
    reasoning_tokens = ((response.get("usage") or {}).get("completion_tokens_details") or {}).get("reasoning_tokens")
    if reasoning_tokens:
        print(f"Warning: reasoning token n:{reasoning_tokens} (please check reasoning off ).", file=sys.stderr)
    return {k: result[k].strip() for k in keys}


def translate_one(instance_id, variant, prompt_text, output_dir):
    for attempt in range(1, MAX_RETRIES + 1):
        if stop_event.is_set():
            return False
        try:
            translation = parse_translation(call_openrouter(prompt_text), variant)
        except FatalHTTPError as exc:
            stop_event.set()
            print(f"All stop: {exc}", file=sys.stderr)
            return False
        except Exception as exc:
            print(f"retry {attempt}/{MAX_RETRIES} {instance_id}/{variant}: {type(exc).__name__}: {exc}", file=sys.stderr)
            time.sleep(min(5 * 2 ** (attempt - 1), 120) + random.uniform(0, 2))
            continue
        append_row(output_dir / f"{variant}.jsonl",
                   {"instance_id": instance_id, "variant": variant, "model": MODEL, **translation})
        return True
    print(f"Final fail (retries this item only on subsequent execution): {instance_id}/{variant}", file=sys.stderr)
    return False


def make_jobs(variants, instances, templates, output_dir):
    jobs = []
    for variant in variants:
        done = load_done(output_dir / f"{variant}.jsonl")
        if variant == "back_translation":
            sources = {iid: korean_fields(row) for iid, row in load_done(output_dir / "literal.jsonl").items()}
        else:
            sources = {i["instance_id"]: english_fields(i) for i in instances}
        jobs += [(iid, variant, render(templates[variant], sources[iid]))
                 for iid in sorted(sources) if iid not in done]
    return jobs


def run_jobs(jobs, workers, output_dir):
    if not jobs:
        return
    print(f"{len(jobs)}건 요청 (workers={workers})", flush=True)
    finished = succeeded = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(translate_one, *job, output_dir) for job in jobs]
        try:
            for future in as_completed(futures):
                finished += 1
                succeeded += bool(future.result())
                if finished % 50 == 0 or finished == len(jobs):
                    print(f"  {finished}/{len(jobs)} 처리, 성공 {succeeded}", flush=True)
        except KeyboardInterrupt:
            stop_event.set()
            for future in futures:
                future.cancel()
            print("Stop: Pauses after completing the current request. Skip the saved translation in the next run.", file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--variants", nargs="+", default=list(PROMPTS), choices=list(PROMPTS))
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS, help="Num of concurrent requests")
    parser.add_argument("--limit", type=int, default=None, help="Run the test for only the first N instances (test)")
    parser.add_argument("--dry-run", action="store_true", help="Remaining requests (no API call)")
    args = parser.parse_args()

    instances = load_jsonl(args.input)
    if args.limit:
        instances = instances[: args.limit]
    templates = {v: read_template(PROMPTS[v]) for v in args.variants}
    phase1 = [v for v in args.variants if v != "back_translation"]
    phase2 = [v for v in args.variants if v == "back_translation"]

    jobs1 = make_jobs(phase1, instances, templates, args.output_dir)
    for v in phase1:
        print(f"{v}: remain request {sum(j[1] == v for j in jobs1)} / {len(instances)}")
    if phase2:
        print("back_translation: ")

    if args.dry_run:
        example = jobs1[0] if jobs1 else (make_jobs(phase2, instances, templates, args.output_dir) or [None])[0]
        if example:
            print(f"\n--- example prompt ({example[0]} / {example[1]}) ---\n{example[2]}")
        print("\n[dry-run] not call API")
        return 0
    if not OPENROUTER_API_KEY.strip():
        raise ValueError("스크립트 상단 OPENROUTER_API_KEY에 키를 입력하세요.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    limit_ids = {i["instance_id"] for i in instances}
    try:
        run_jobs(jobs1, args.workers, args.output_dir)
        if phase2 and not stop_event.is_set():
            jobs2 = [j for j in make_jobs(phase2, instances, templates, args.output_dir) if j[0] in limit_ids]
            print(f"back_translation: remain request {len(jobs2)}")
            run_jobs(jobs2, args.workers, args.output_dir)
    finally:
        summary = {}
        for v in args.variants:
            path = args.output_dir / f"{v}.jsonl"
            done = load_done(path)
            if done:
                save_sorted(path, done.values())
            summary[v] = sum(iid in limit_ids for iid in done)
        print(f"\nCompletion Status: ({len(instances)}개 중): {summary}\nSave file: {args.output_dir}")
    return 0 if all(n == len(instances) for n in summary.values()) else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, OSError) as exc:
        print(f"exc error: {exc}", file=sys.stderr)
        sys.exit(1)
