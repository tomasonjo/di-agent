#!/usr/bin/env python3
"""Run a question set against two or more Aura Agents and compare the answers.

Each question lists the facts a correct answer must contain (case-insensitive regexes, verified
against the database by hand) and optionally `forbid` patterns that mark an invented answer. The score of an answer is the share of those facts it contains.

    python evaluate.py --organization-id <org> --project-id <project> \
        --agent full=<agent-id> --agent baseline=<agent-id>

    python evaluate.py --report eval/results-a.json eval/results-b.json   # report on saved results, asks nothing

Every answer is written to --out as soon as it is scored. Running the same command again resumes: answers
already saved for the same agent ids are kept and only the missing (or failed) ones are asked. If the service
keeps reporting a rate limit for longer than --max-wait minutes, the run stops and can be resumed later.

Latency is the wall time of one `neo4j-cli aura agent invoke` call (the last attempt, without rate-limit waits),
so it includes the CLI and network overhead, and depends on how many questions run at once (--workers).
"""
import argparse
import collections
import json
import os
import re
import statistics
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor


RATE_LIMIT_PAUSE = 90  # seconds between retries while the service reports a rate limit


class RateLimited(Exception):
    """The service kept refusing for longer than --max-wait: stop the run, keep what is saved."""


def invoke(agent_id, question, scope, max_wait, stop):
    waited = 0
    attempt = 0
    while attempt < 3:  # the service occasionally returns a transient upstream error; retry those
        if stop.is_set():
            raise RateLimited
        t0 = time.time()
        out = subprocess.run(["neo4j-cli", "aura", "agent", "invoke", agent_id, "--input", question, *scope, "--rw", "--format", "json"],
                             capture_output=True, text=True)
        secs = round(time.time() - t0, 1)
        try:
            r = json.loads(out.stdout)
            r = r.get("data", r)
        except json.JSONDecodeError:
            r = {}
        if r.get("status") == "SUCCESS":
            break
        if "rate limit" in (out.stderr + out.stdout):  # service quota, not the agent: wait, then give up on the whole run
            if waited >= max_wait:
                stop.set()
                raise RateLimited
            time.sleep(RATE_LIMIT_PAUSE)
            waited += RATE_LIMIT_PAUSE
            continue
        attempt += 1
    else:
        return {"status": "ERROR", "answer": (out.stderr or out.stdout).strip()[-300:], "tools": [], "tokens": 0, "seconds": secs, "attempts": 3}
    content = r.get("content") or []
    return {
        "status": r.get("status") or r.get("type"),
        "answer": "\n".join(b.get("text", "") for b in content if b.get("type") == "text") or json.dumps(r.get("error")),
        "tools": [b.get("name") for b in content if "tool_use" in b.get("type", "")],
        "tool_failures": sum(1 for b in content if "tool_result" in b.get("type", "") and "failed and is unavailable" in json.dumps(b.get("output"))),
        "tokens": (r.get("usage") or {}).get("total_tokens", 0), "usage": r.get("usage"), "seconds": secs, "attempts": attempt + 1,
    }


def score(q, label, agent_id, r):
    found = [bool(re.search(f, r["answer"], re.I | re.S)) for f in q["facts"]]
    if any(re.search(f, r["answer"], re.I) for f in q.get("forbid", [])):  # made-up content: no credit
        found = [False] * len(found)
    return {"id": q["id"], "kind": q["kind"], "agent": label, "agent_id": agent_id, "score": sum(found) / len(found),
            "missing": [f for f, ok in zip(q["facts"], found) if not ok], **r}


# --------------------------------------------------------------------------- LLM judge
JUDGE_MODEL = "claude-sonnet-5-5"
JUDGE_SYSTEM = """You grade answers that a question-answering agent gave over a set of documents and the knowledge graph extracted from them.

For each answer you get the question, the key facts a correct answer must state, and the agent's answer. The key facts are case-insensitive regular expressions that were checked against the source data by hand. Read each one as the fact it encodes: `\\b(7|seven)\\b` means the answer is 7; alternatives joined by | are equivalent ways of stating the same fact. You do not have the documents, so the key facts are your only reference.

Grade meaning, not wording:
- A key fact is "correct" when the answer states it as the answer to what the question asks, in any wording.
- It is "wrong" when the answer gives a different value or item for that point, or mentions the fact only to reject it or in another role (for example, the number 7 used for something else).
- It is "missing" when the answer does not address it.

Then list wrong_claims: statements that answer part of the question and contradict the key facts, such as a wrong count, an extra item in a list the key facts define completely, or a fact attributed to the wrong document or study. Leave out claims the key facts cannot settle; extra detail is not wrong.

Verdict:
- "correct": every key fact correct and no wrong claims.
- "partial": at least one key fact correct, but some are wrong or missing, or there are wrong claims.
- "incorrect": no key fact correct.
- "declined": the agent says it cannot answer or that the information is not available.
When the key facts encode that the information is absent (the question cannot be answered from the documents), an answer saying so is "correct".

Keep note and explanation to one sentence each."""
JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "facts": {"type": "array", "items": {"type": "object", "properties": {
            "fact": {"type": "string"},
            "status": {"type": "string", "enum": ["correct", "wrong", "missing"]},
            "note": {"type": "string"}}, "required": ["fact", "status", "note"], "additionalProperties": False}},
        "wrong_claims": {"type": "array", "items": {"type": "string"}},
        "verdict": {"type": "string", "enum": ["correct", "partial", "incorrect", "declined"]},
        "explanation": {"type": "string"},
    },
    "required": ["facts", "wrong_claims", "verdict", "explanation"],
    "additionalProperties": False,
}


def judge_answer(client, q, answer):
    """One judge call. Returns the judge's grading plus `score` (share of key facts stated correctly), or {"error": ...}."""
    import anthropic
    facts = "\n".join(f"{i + 1}. {f}" for i, f in enumerate(q["facts"]))
    forbid = ("\n<invented_answer_patterns>\n" + "\n".join(q["forbid"]) + "\n</invented_answer_patterns>") if q.get("forbid") else ""
    try:
        resp = client.beta.messages.create(
            model=JUDGE_MODEL, max_tokens=16000, system=JUDGE_SYSTEM,
            betas=["server-side-fallback-2026-07-01"], fallbacks="default",  # a declined grading is re-run on the recommended fallback model
            output_config={"effort": "high", "format": {"type": "json_schema", "schema": JUDGE_SCHEMA}},
            messages=[{"role": "user", "content": f"<question>\n{q['q']}\n</question>\n<key_facts>\n{facts}\n</key_facts>{forbid}\n<answer>\n{answer}\n</answer>"}],
        )
    except anthropic.APIStatusError as e:
        return {"error": f"{e.status_code}: {e.message}"[:300]}
    except anthropic.APIConnectionError as e:
        return {"error": f"connection: {e}"[:300]}
    if resp.stop_reason in ("refusal", "max_tokens"):
        return {"error": resp.stop_reason}
    j = json.loads(next(b.text for b in resp.content if b.type == "text"))
    if len(j["facts"]) != len(q["facts"]):
        return {"error": f"judge graded {len(j['facts'])} facts, expected {len(q['facts'])}"}
    j["score"] = sum(f["status"] == "correct" for f in j["facts"]) / len(q["facts"])
    j["model"], j["judge_tokens"] = resp.model, resp.usage.input_tokens + resp.usage.output_tokens
    return j


def load_dotenv(path=".env"):
    """Put KEY=value lines from .env into the environment (existing variables win)."""
    if os.path.exists(path):
        for line in open(path):
            k, sep, v = line.strip().partition("=")
            if sep and not k.startswith("#"):
                os.environ.setdefault(k.removeprefix("export ").strip(), v.strip().strip("'\""))


def run_judge(path, questions, workers):
    """Grade every successful answer in a results file that has no judge grading yet; saves after each one."""
    import anthropic
    load_dotenv()
    qs = {q["id"]: q for q in questions}
    results = json.load(open(path))
    todo = [r for r in results if r["status"] == "SUCCESS" and r["id"] in qs and (not r.get("judge") or "error" in r["judge"])]
    print(f"judging {len(todo)} answers with {JUDGE_MODEL} ({sum(1 for r in results if r.get('judge') and 'error' not in r['judge'])} already graded)", flush=True)
    # gzip only: older Brotli packages (e.g. Anaconda's 1.0.9) can't decode the API's brotli responses with httpx2
    client = anthropic.Anthropic(default_headers={"Accept-Encoding": "gzip, deflate"})
    lock, done = threading.Lock(), [0]

    def work(r):
        j = judge_answer(client, qs[r["id"]], r["answer"])
        with lock:
            r["judge"] = j
            tmp = path + ".tmp"
            json.dump(results, open(tmp, "w"), indent=2, ensure_ascii=False)
            os.replace(tmp, path)
            done[0] += 1
            print(f"  [{done[0]}/{len(todo)}] {r['agent']:<10} {r['id']:<20} regex {r['score']:.2f}  judge "
                  + (f"{j['score']:.2f} {j['verdict']}" if "error" not in j else f"ERROR {j['error']}"), flush=True)

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(work, todo))
    return results


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--agent", action="append", metavar="LABEL=ID")
    ap.add_argument("--report", nargs="+", metavar="RESULTS", help="Print the report for saved result files (merged) instead of running")
    ap.add_argument("--judge", metavar="RESULTS", help=f"Grade the answers in a results file with an LLM judge ({JUDGE_MODEL}), in place and resumable, then report")
    ap.add_argument("--questions", default="eval/questions.json")
    ap.add_argument("--out", default="eval/results.json")
    ap.add_argument("--organization-id")
    ap.add_argument("--project-id")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--only", nargs="+", help="Run only these question ids or kinds")
    ap.add_argument("--repeat", type=int, default=1, help="Ask every question this many times and average the scores")
    ap.add_argument("--max-wait", type=int, default=10, help="Minutes to keep retrying one question through a rate limit before stopping the run")
    a = ap.parse_args()
    questions = json.load(open(a.questions))
    if a.judge:
        results = run_judge(a.judge, questions, a.workers)
        agents = list(dict.fromkeys(r["agent"] for r in results))
        asked = {r["id"] for r in results}
        return report(results, [q for q in questions if q["id"] in asked], agents)
    if a.report:
        results = [r for f in a.report for r in json.load(open(f))]
        agents = list(dict.fromkeys(r["agent"] for r in results))
        asked = {r["id"] for r in results}
        return report(results, [q for q in questions if q["id"] in asked], agents)
    if not (a.agent and a.organization_id and a.project_id):
        ap.error("--agent, --organization-id and --project-id are required unless --report is given")
    agents = dict(x.split("=", 1) for x in a.agent)
    scope = ["--organization-id", a.organization_id, "--project-id", a.project_id]
    if a.only:
        questions = [q for q in questions if q["id"] in a.only or q["kind"] in a.only]

    # resume: keep the successful answers already in --out for these agent ids, ask only what is missing
    saved = json.load(open(a.out)) if os.path.exists(a.out) else []
    keep = [r for r in saved if r["status"] == "SUCCESS" and agents.get(r["agent"]) == r.get("agent_id")]
    other = [r for r in saved if r["agent"] not in agents]  # other agents' results in the same file stay untouched
    done = collections.Counter((r["id"], r["agent"]) for r in keep)
    jobs = [(q, label) for q in questions for label in agents for _ in range(max(0, a.repeat - done[(q["id"], label)]))]
    print(f"{len(keep)} answers already saved in {a.out}, {len(jobs)} to ask", flush=True)

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    results, lock, stop = other + keep, threading.Lock(), threading.Event()

    def save():
        tmp = a.out + ".tmp"
        json.dump(results, open(tmp, "w"), indent=2, ensure_ascii=False)
        os.replace(tmp, a.out)

    def run(job):
        q, label = job
        try:
            r = score(q, label, agents[label], invoke(agents[label], q["q"], scope, a.max_wait * 60, stop))
        except RateLimited:
            return
        with lock:
            results.append(r)
            save()
            print(f"  [{len(results) - len(other) - len(keep)}/{len(jobs)}] {label:<10} {q['id']:<20} {r['status']:<8} score {r['score']:.2f}  {r['seconds']}s", flush=True)

    with ThreadPoolExecutor(a.workers) as pool:
        list(pool.map(run, jobs))
    results = [r for r in results if r["agent"] in agents]
    left = len(jobs) - (len(results) - len(keep))
    if stop.is_set():
        print(f"\nStopped: rate limited for more than {a.max_wait} min. {left} answers still missing; rerun the same command to resume.")
    elif left:
        print(f"\n{left} answers missing")
    report(results, questions, list(agents))


def report(results, questions, agents):
    ids = {q["id"] for q in questions}
    results = [r for r in results if r["id"] in ids]
    if not results:
        return print("no answers to report")
    by = collections.defaultdict(list)
    for r in results:
        by[(r["id"], r["agent"])].append(r)
    mean = lambda rs: sum(r["score"] for r in rs) / len(rs) if rs else None
    cell = lambda x: f"{x:>10.2f}" if x is not None else f"{'-':>10}"  # '-': not answered (yet)
    print(f"{'question':<16}{'kind':<11}" + "".join(f"{l:>10}" for l in agents) + "   tools used by " + next(iter(agents)))
    for q in questions:
        row = [by[(q["id"], l)] for l in agents]
        print(f"{q['id']:<16}{q['kind']:<11}" + "".join(cell(mean(rs)) for rs in row) + "   " + ", ".join(dict.fromkeys(t for r in row[0] for t in r["tools"])))
    print()
    kinds = list(dict.fromkeys(q["kind"] for q in questions)) + ["ALL"]
    for k in kinds:
        line = f"{k:<25}"
        for l in agents:
            rs = [r for r in results if r["agent"] == l and (k == "ALL" or r["kind"] == k)]
            line += cell(mean(rs))
        print(line)
    for l in agents:
        rs = [r for r in results if r["agent"] == l]
        if not rs:
            print(f"{l}: no answers")
            continue
        full = sum(r["score"] == 1 for r in rs)
        print(f"{l}: fully correct {full}/{len(rs)} answers, avg {sum(r['tokens'] for r in rs) // len(rs)} tokens, avg {sum(r['seconds'] for r in rs) / len(rs):.0f}s, "
              f"{sum(len(r['tools']) for r in rs) / len(rs):.1f} tool calls/question, {sum(r.get('tool_failures', 0) for r in rs)} tool failures, "
              f"{sum(r['status'] != 'SUCCESS' for r in rs)} failed runs")
    judge_report(results, agents, kinds, cell)
    metric_report(results, agents, kinds, "tokens", "Tokens per answered question", "{:,.0f}")
    metric_report(results, agents, kinds, "seconds", "Latency per answered question (seconds)", "{:,.1f}")


def judge_report(results, agents, kinds, cell):
    """Judge scores next to the regex scores, verdicts, and the answers where the two disagree most."""
    graded = [r for r in results if r.get("judge") and "error" not in r["judge"]]
    if not graded:
        return
    jm = lambda rs: sum(r["judge"]["score"] for r in rs) / len(rs) if rs else None
    rm = lambda rs: sum(r["score"] for r in rs) / len(rs) if rs else None
    print(f"\nLLM judge ({graded[0]['judge'].get('model', JUDGE_MODEL)}): share of key facts stated correctly, regex score in brackets")
    print(f"{'kind':<25}" + "".join(f"{l:>20}" for l in agents))
    for k in kinds:
        rs = lambda l: [r for r in graded if r["agent"] == l and (k == "ALL" or r["kind"] == k)]
        print(f"{k:<25}" + "".join(f"{cell(jm(rs(l))).strip():>12} ({cell(rm(rs(l))).strip():>5})" for l in agents))
    for l in agents:
        rs = [r for r in graded if r["agent"] == l]
        if rs:
            v = collections.Counter(r["judge"]["verdict"] for r in rs)
            print(f"{l}: {len(rs)} graded, verdicts " + ", ".join(f"{k} {v[k]}" for k in ("correct", "partial", "incorrect", "declined"))
                  + f", {sum(len(r['judge']['wrong_claims']) for r in rs)} wrong claims in {sum(bool(r['judge']['wrong_claims']) for r in rs)} answers")
    errs = sum(1 for r in results if r.get("judge") and "error" in r["judge"])
    if errs:
        print(f"{errs} answers could not be graded")
    off = sorted(graded, key=lambda r: -abs(r["judge"]["score"] - r["score"]))
    off = [r for r in off if abs(r["judge"]["score"] - r["score"]) >= 0.5]
    print(f"\nRegex and judge differ by 0.5 or more on {len(off)} of {len(graded)} answers")
    for r in off[:15]:
        print(f"  {r['agent']:<10} {r['id']:<20} regex {r['score']:.2f} judge {r['judge']['score']:.2f}  {r['judge']['explanation'][:140]}")


def metric_report(results, agents, kinds, key, title, fmt):
    """One metric per answered question (failed runs excluded), plus a like-for-like comparison per question
    of every agent against the first one."""
    pct = lambda xs, p: sorted(xs)[min(len(xs) - 1, int(p * len(xs)))]
    f = lambda x, w: fmt.format(x).rjust(w)
    print(f"\n{title}")
    print(f"{'kind':<16}{'agent':<10}{'answers':>8}{'median':>10}{'mean':>10}{'p90':>10}{'max':>10}{'total':>12}")
    for k in kinds:
        for l in agents:
            t = [r[key] for r in results if r["agent"] == l and (k == "ALL" or r["kind"] == k) and r["status"] == "SUCCESS"]
            if t:
                print(f"{k:<16}{l:<10}{len(t):>8}{f(statistics.median(t), 10)}{f(statistics.mean(t), 10)}{f(pct(t, .9), 10)}{f(max(t), 10)}{f(sum(t), 12)}")
    per = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in results:
        if r["status"] == "SUCCESS":
            per[r["id"]][r["agent"]].append(r[key])
    a = agents[0]
    for b in agents[1:]:
        ratios = [statistics.mean(v[b]) / statistics.mean(v[a]) for v in per.values() if v[a] and v[b] and statistics.mean(v[a])]
        if ratios:
            print(f"Same question, {b} / {a} {key}: median {statistics.median(ratios):.2f}x, "
                  f"{a} lower on {sum(x > 1 for x in ratios)} of {len(ratios)} questions")


if __name__ == "__main__":
    main()
