#!/usr/bin/env python3
"""Run a question set against two or more Aura Agents and compare the answers.

Each question lists the key facts a correct answer must state (checked against the source by hand), and
optionally a reference answer and `forbid` notes describing invented answers. Every answer is graded by an
LLM judge (Claude Sonnet 5.5): the score is the share of key facts the answer states correctly, and a failed
run scores 0. The judge needs Claude API credentials: ANTHROPIC_API_KEY (environment or .env) or `ant auth login`.

    python evaluate.py --organization-id <org> --project-id <project> \
        --agent full=<agent-id> --agent baseline=<agent-id>

    python evaluate.py --report eval/results-a.json eval/results-b.json   # report on saved results, asks nothing
    python evaluate.py --regrade eval/results.json                         # grade saved answers that have no grading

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


# --------------------------------------------------------------------------- LLM judge
JUDGE_MODEL = "claude-sonnet-5-5"
JUDGE_SYSTEM = """You grade answers that a question-answering agent gave over a set of documents and the knowledge graph extracted from them.

For each answer you get the question, the key facts a correct answer must state, and the agent's answer. The key facts were checked against the source data by hand; some questions also come with a reference answer written from the source, and some with notes on what an invented answer looks like. Some key facts are written in a compact pattern notation: read each as the fact it encodes (`\\b(7|seven)\\b` means the answer is 7; alternatives joined by | are equivalent ways of stating the same fact). You do not have the documents, so the key facts (and the reference answer, when given) are your only reference.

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
    forbid = ("\n<invented_answers>\n" + "\n".join(q["forbid"]) + "\n</invented_answers>") if q.get("forbid") else ""
    if q.get("answer"):  # a reference answer, when the question file has one, settles what the key facts leave open
        forbid += f"\n<reference_answer>\n{q['answer']}\n</reference_answer>"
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


def judge_client():
    import anthropic
    load_dotenv()
    # gzip only: older Brotli packages (e.g. Anaconda's 1.0.9) can't decode the API's brotli responses with httpx2
    return anthropic.Anthropic(default_headers={"Accept-Encoding": "gzip, deflate"})


def grade(client, q, r):
    """Attach the judge's grading to a result row and set its score. Failed runs score 0; a grading error leaves score None."""
    if r["status"] != "SUCCESS":
        r["judge"], r["score"] = None, 0.0
        return r
    r["judge"] = judge_answer(client, q, r["answer"])
    r["score"] = r["judge"].get("score")  # None when the judge call failed: --regrade retries it
    r.pop("missing", None)
    return r


def needs_grading(r):
    return r["status"] == "SUCCESS" and (not r.get("judge") or "error" in r["judge"])


def regrade(path, questions, workers):
    """Grade every answer in a results file that has no grading yet (or whose grading failed); saves after each one."""
    qs = {q["id"]: q for q in questions}
    results = json.load(open(path))
    for r in results:  # rows graded earlier: the judge's score is the score
        if r.get("judge") and "error" not in r["judge"]:
            r["score"] = r["judge"]["score"]
        elif r["status"] != "SUCCESS":
            r["score"] = 0.0
        r.pop("missing", None)
    todo = [r for r in results if needs_grading(r) and r["id"] in qs]
    print(f"grading {len(todo)} answers with {JUDGE_MODEL}", flush=True)
    client, lock, done = judge_client(), threading.Lock(), [0]

    def work(r):
        grade(client, qs[r["id"]], r)
        with lock:
            tmp = path + ".tmp"
            json.dump(results, open(tmp, "w"), indent=2, ensure_ascii=False)
            os.replace(tmp, path)
            done[0] += 1
            print(f"  [{done[0]}/{len(todo)}] {r['agent']:<10} {r['id']:<20} " + verdict_line(r), flush=True)

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(work, todo))
    return results


def verdict_line(r):
    j = r.get("judge")
    if not j:
        return f"{r['status']:<8} score 0.00"
    return f"ERROR grading: {j['error']}" if "error" in j else f"score {j['score']:.2f} {j['verdict']}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--agent", action="append", metavar="LABEL=ID")
    ap.add_argument("--report", nargs="+", metavar="RESULTS", help="Print the report for saved result files (merged) instead of running")
    ap.add_argument("--regrade", metavar="RESULTS", help=f"Grade the saved answers in a results file that have no grading yet ({JUDGE_MODEL}), in place, then report")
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
    if a.regrade:
        results = regrade(a.regrade, questions, a.workers)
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
    client = judge_client()
    qs = {q["id"]: q for q in questions}

    def save():
        tmp = a.out + ".tmp"
        json.dump(results, open(tmp, "w"), indent=2, ensure_ascii=False)
        os.replace(tmp, a.out)

    def run(job):
        q, label = job
        try:
            r = invoke(agents[label], q["q"], scope, a.max_wait * 60, stop)
        except RateLimited:
            return
        r = grade(client, q, {"id": q["id"], "kind": q["kind"], "agent": label, "agent_id": agents[label], **r})
        with lock:
            results.append(r)
            save()
            print(f"  [{len(results) - len(other) - len(keep)}/{len(jobs)}] {label:<10} {q['id']:<20} {verdict_line(r)}  {r['seconds']}s", flush=True)

    def regrade_kept(r):  # answers saved by an earlier run whose grading is missing or failed
        grade(client, qs[r["id"]], r)
        with lock:
            save()

    with ThreadPoolExecutor(a.workers) as pool:
        list(pool.map(regrade_kept, [r for r in keep if needs_grading(r) and r["id"] in qs]))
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
    graded = lambda rs: [r for r in rs if r.get("score") is not None]  # None: grading failed, rerun --regrade
    mean = lambda rs: sum(r["score"] for r in graded(rs)) / len(graded(rs)) if graded(rs) else None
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
        full = sum(bool(r.get("judge")) and r["judge"].get("verdict") == "correct" for r in rs)
        print(f"{l}: fully correct {full}/{len(rs)} answers, avg {sum(r['tokens'] for r in rs) // len(rs)} tokens, avg {sum(r['seconds'] for r in rs) / len(rs):.0f}s, "
              f"{sum(len(r['tools']) for r in rs) / len(rs):.1f} tool calls/question, {sum(r.get('tool_failures', 0) for r in rs)} tool failures, "
              f"{sum(r['status'] != 'SUCCESS' for r in rs)} failed runs")
    judge_report(results, agents)
    metric_report(results, agents, kinds, "tokens", "Tokens per answered question", "{:,.0f}")
    metric_report(results, agents, kinds, "seconds", "Latency per answered question (seconds)", "{:,.1f}")


def judge_report(results, agents):
    """Verdicts and wrong claims per agent, and how many answers still lack a grading."""
    graded = [r for r in results if r.get("judge") and "error" not in r["judge"]]
    if graded:
        print(f"\nGraded by {graded[0]['judge'].get('model', JUDGE_MODEL)}")
    for l in agents:
        rs = [r for r in graded if r["agent"] == l]
        if rs:
            v = collections.Counter(r["judge"]["verdict"] for r in rs)
            print(f"{l}: verdicts " + ", ".join(f"{k} {v[k]}" for k in ("correct", "partial", "incorrect", "declined"))
                  + f", {sum(len(r['judge']['wrong_claims']) for r in rs)} wrong claims in {sum(bool(r['judge']['wrong_claims']) for r in rs)} answers")
    ungraded = sum(1 for r in results if needs_grading(r))
    if ungraded:
        print(f"{ungraded} answers have no grading yet; run --regrade on the results file")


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
