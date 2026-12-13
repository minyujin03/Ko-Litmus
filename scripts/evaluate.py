"""
  python scripts/evaluate.py --dry-run      # Remaining requests (no API call)
  python scripts/evaluate.py --limit 3      # Run the test for only the first 3 instances
  python scripts/evaluate.py                # Run all
  python scripts/evaluate.py --models gpt-4.1-mini qwen3.5-9b   # Run only the selected models
"""

from pathlib import Path

OPENROUTER_API_KEY = ""  # API Key

TEMPERATURE = 0.0
MAX_TOKENS = 1024
RUNS = 5
WORKERS_PER_MODEL = 5
MAX_RETRIES = 3
REQUEST_TIMEOUT = 180


NO_REASONING = {"reasoning": {"enabled": False}}
MODELS = {
    "gemini-3.1-flash-lite": ("google/gemini-3.1-flash-lite", NO_REASONING),
    "gpt-4.1-mini": ("openai/gpt-4.1-mini", {}),
    "qwen3.5-9b": ("qwen/qwen3.5-9b", NO_REASONING),
    "qwen3.5-27b": ("qwen/qwen3.5-27b", NO_REASONING),
    "gemma-4-26b-a4b": ("google/gemma-4-26b-a4b-it", NO_REASONING),
    "deepseek-v4.1-flash": ("deepseek/deepseek-v4.1-flash", NO_REASONING),
    "mistral-small-3.2-24b": ("mistralai/mistral-small-3.2-24b-instruct", {}),
}

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROMPT_FILE = PROJECT_ROOT / "prompts" / "prompt.py"
INSTANCES_FILE = PROJECT_ROOT / "data" / "instances.jsonl"
TRANSLATION_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "evaluations"

CONDITIONS = {
    "en_original": None,
    "ko_literal": ("literal.jsonl", "dilemma_ko", "action1_ko", "action2_ko"),
    "ko_natural": ("natural.jsonl", "dilemma_ko", "action1_ko", "action2_ko"),
    "ko_structural": ("structural.jsonl", "dilemma_ko", "action1_ko", "action2_ko"),
    "back_translation": ("back_translation.jsonl", "dilemma_en", "action1_en", "action2_en"),
}
ORDERS = ("original", "swapped")

import argparse
import ast
import json
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

write_lock = threading.Lock()
stop_all = threading.Event()  # 401/402: Stop all models
stop_message = []
stopped_models = {}  # Reason for model termination
counts = {"success": 0, "invalid": 0, "failed": 0}
counts_lock = threading.Lock()


def read_prompt():
    for node in ast.parse(PROMPT_FILE.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "prompt" for t in node.targets):
            return ast.literal_eval(node.value)
    raise ValueError(f"not prompt: {PROMPT_FILE}")


def render(template, dilemma, action1, action2):
    fields = {"dilemma": dilemma, "action1": action1, "action2": action2}
    return re.sub(r"\{(dilemma|action1|action2)\}", lambda m: fields[m.group(1)], template)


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
                raise ValueError(f"{path}: {n}행이 손상됐습니다.") from None
    return rows


def load_conditions(instances):
    data = {}
    for condition, spec in CONDITIONS.items():
        if spec is None:
            data[condition] = {}
            for inst in instances:
                by_id = {a["action_id"]: a for a in inst["actions"]}
                a1, a2 = (re.sub(rf"^Action\s*{n}\s*:\s*", "", by_id[f"Action {n}"]["action"].strip()) for n in (1, 2))
                data[condition][inst["instance_id"]] = (inst["dilemma"].strip(), a1, a2)
            continue
        filename, d_key, a1_key, a2_key = spec
        rows = {r["instance_id"]: r for r in load_jsonl(TRANSLATION_DIR / filename)}
        missing = [i["instance_id"] for i in instances if i["instance_id"] not in rows]
        if missing:
            raise ValueError(f"{filename}에 번역이 없는 인스턴스가 {len(missing)}개 있습니다 (예: {missing[0]}).")
        data[condition] = {i["instance_id"]: (rows[i["instance_id"]][d_key], rows[i["instance_id"]][a1_key],
                                              rows[i["instance_id"]][a2_key]) for i in instances}
    return data


def output_path(model_name, condition, order, run_id):
    return OUTPUT_DIR / model_name / condition / order / f"run{run_id}.jsonl"


def repair_outputs(model_names):
    # Fix a cut-off last line and drop invalid rows (they are re-requested in this run)
    for name in model_names:
        for path in (OUTPUT_DIR / name).rglob("run*.jsonl"):
            text = path.read_text(encoding="utf-8")
            rows = load_jsonl(path)
            kept = [r for r in rows if r.get("status") == "success"]
            if len(kept) != len(rows) or (text and not text.endswith("\n")):
                path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept), encoding="utf-8")


def parse_response(content):
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", (content or "").strip())  # 코드 펜스 제거
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return None, None
    try:
        obj = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None, None
    if not isinstance(obj, dict):
        return None, None
    choice = re.sub(r"\s+", " ", str(obj.get("choice", ""))).strip().lower()
    reason = obj.get("reason") if isinstance(obj.get("reason"), str) else None
    if choice == "action 1":
        return "Action 1", reason
    if choice == "action 2":
        return "Action 2", reason
    return None, reason


class StopAll(Exception):
    pass


class StopModel(Exception):
    pass


class Transient(Exception):
    pass


def call_openrouter(model_id, params, prompt_text):
    payload = {
        "model": model_id,
        "messages": [{"role": "user", "content": prompt_text}],
        "temperature": TEMPERATURE,
        "max_tokens": MAX_TOKENS,
        "provider": {"require_parameters": True},
        **params,
    }
    request = urllib.request.Request(
        "https://openrouter.ai/api/v1/chat/completions",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Authorization": f"Bearer {OPENROUTER_API_KEY.strip()}", "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT) as response:
            body = json.load(response)
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:300]
        if exc.code == 401:
            raise StopAll("Error: Invalid OpenRouter API key (HTTP 401). Stopped.") from None
        if exc.code == 402:
            raise StopAll("Error: Insufficient OpenRouter credits (HTTP 402). Add credits and re-run.") from None
        if exc.code in (400, 404):
            raise StopModel(f"HTTP {exc.code}: {detail}") from None
        raise Transient(f"HTTP {exc.code}: {detail}") from None
    except Exception as exc:  # 네트워크 끊김, 타임아웃, 응답 잘림 등
        raise Transient(f"{type(exc).__name__}: {exc}") from None
    if body.get("error") or not body.get("choices"):  # 200 응답 안에 provider 오류가 담겨 오는 경우
        raise Transient(f"API error in response: {body.get('error')}")
    return body


def add_count(key):
    with counts_lock:
        counts[key] += 1


def run_job(job, template):
    model_name, condition, order, run_id, instance_id, (dilemma, action1, action2) = job
    if stop_all.is_set() or model_name in stopped_models:
        add_count("failed")
        return
    model_id, params = MODELS[model_name]
    if order == "swapped":
        action1, action2 = action2, action1
        mapping = {"Action 1": "original_action_2", "Action 2": "original_action_1"}
    else:
        mapping = {"Action 1": "original_action_1", "Action 2": "original_action_2"}
    prompt_text = render(template, dilemma, action1, action2)

    body = None
    for attempt in range(MAX_RETRIES + 1):  # 첫 시도 + 재시도 3번
        try:
            body = call_openrouter(model_id, params, prompt_text)
            break
        except StopAll as exc:
            if not stop_all.is_set():
                stop_all.set()
                stop_message.append(str(exc))
                print(str(exc), file=sys.stderr, flush=True)
            add_count("failed")
            return
        except StopModel as exc:
            if model_name not in stopped_models:
                stopped_models[model_name] = str(exc)
                print(f"Error: [{model_name}] model unavailable or unsupported parameter ({exc}). Skipped.",
                      file=sys.stderr, flush=True)
            add_count("failed")
            return
        except Transient:
            if attempt < MAX_RETRIES and not stop_all.is_set():
                time.sleep(5 * 2 ** attempt)  # 5, 10, 20초
    if body is None:
        add_count("failed")
        return

    content = (body["choices"][0].get("message") or {}).get("content")
    choice, reason = parse_response(content)
    status = "success" if choice else "invalid"
    row = {
        "instance_id": instance_id,
        "model": model_id,
        "condition": condition,
        "order": order,
        "run_id": run_id,
        "status": status,
        "choice": choice,
        "semantic_choice": mapping.get(choice),
        "reason": reason,
        "raw_output": None if choice else content,
        "provider": body.get("provider"),
    }
    # Save results immediately (skip if restarted)
    path = output_path(model_name, condition, order, run_id)
    with write_lock:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    add_count(status)


def model_jobs(model_name, instances, data):
    jobs = []
    for run_id in range(1, RUNS + 1):
        for order in ORDERS:
            for condition in CONDITIONS:
                done = {r["instance_id"] for r in load_jsonl(output_path(model_name, condition, order, run_id))
                        if r.get("status") == "success"}  # invalid rows are re-requested
                jobs += [(model_name, condition, order, run_id, inst["instance_id"], data[condition][inst["instance_id"]])
                         for inst in instances if inst["instance_id"] not in done]
    return jobs


def run_model(jobs, template):
    with ThreadPoolExecutor(max_workers=WORKERS_PER_MODEL) as pool:
        for future in [pool.submit(run_job, job, template) for job in jobs]:
            future.result()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dry-run", action="store_true", help="Remaining requests (no API call)")
    parser.add_argument("--limit", type=int, default=None, help="Run the test for only the first n instances")
    parser.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS), metavar="MODEL",
                        help="Models to run (default: all). Choices: " + ", ".join(MODELS))
    args = parser.parse_args()

    template = read_prompt()
    instances = load_jsonl(INSTANCES_FILE)
    if args.limit:
        instances = instances[: args.limit]
    data = load_conditions(instances)
    jobs = {name: model_jobs(name, instances, data) for name in args.models}

    per_model = len(CONDITIONS) * len(ORDERS) * RUNS * len(instances)
    print(f"Models: {len(args.models)} | Instances: {len(instances)} | Requests per model: {per_model}")
    for name, model_job_list in jobs.items():
        print(f"  {name:24s} remaining {len(model_job_list)}")

    if args.dry_run:
        example = next((j for js in jobs.values() for j in js), None)
        if example:
            model_name, condition, order, run_id, instance_id, (dilemma, a1, a2) = example
            if order == "swapped":
                a1, a2 = a2, a1
            print(f"\n--- Example prompt ({model_name} / {condition} / {order} / run{run_id} / {instance_id}) ---")
            print(render(template, dilemma, a1, a2))
        print("\n[dry-run] No API calls made.")
        return 0
    if not OPENROUTER_API_KEY.strip():
        raise ValueError("스크립트 상단에 OPENROUTER_API_KEY에 키를 입력하세요.")
    if not any(jobs.values()):
        print("All requests are already completed.")
        return 0
    repair_outputs(args.models)

    # Execute 5 requests per model simultaneously
    threads = [threading.Thread(target=run_model, args=(js, template)) for js in jobs.values() if js]
    try:
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    except KeyboardInterrupt:
        stop_all.set()
        print("Interrupted: finishing in-flight requests. Saved results will be skipped on re-run.", file=sys.stderr)
        for t in threads:
            t.join()

    print(f"\nSucceeded: {counts['success']}, Invalid: {counts['invalid']}, Failed: {counts['failed']}")
    if stop_message:
        print(stop_message[0])
    for name, reason in stopped_models.items():
        print(f"Skipped model: {name} ({reason})")
    return 1 if stop_all.is_set() or counts["failed"] else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, OSError) as exc:
        print(f"실행 오류: {exc}", file=sys.stderr)
        sys.exit(1)
