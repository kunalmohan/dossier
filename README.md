# dossier

**A research agent built on a hand-written harness.** Ask a question; it searches, reads
pages and returns a report where every claim carries a quote that the harness has
**verified against the page text**. Runs are bounded by budgets, fully traced, and measured
by an eval suite.

The point of the project is the harness: the loop, tool layer, limits, tracing and evals
around the model. It is written directly on the Anthropic Messages API (no agent
framework) so every decision is visible and testable.

![Terminal output of dossier demo](docs/img/dossier-demo.png)

*Output of `dossier demo`, which runs offline. The 'model' is a deterministic baseline, not an LLM; the harness (tools, budgets, tracing, citation checks) is the real one.*

```text
$ dossier demo        # output condensed
model #1  17 in · 60 out · $0.0000 · 0.0s
  → web_search {"query": "When did Voyager 1 launch, and when did it enter interstellar space?"}
  ← 864 chars in 0.00s
model #2  293 in · 60 out · $0.0000 · 0.0s
  → fetch_page {"url": "https://corpus.space/voyager-1"}
  → fetch_page {"url": "https://corpus.space/sputnik-1"}
model #3  652 in · 60 out · $0.0000 · 0.0s
  → submit_report {"summary": "In August 2012 Voyager 1 crossed the heliopause ..."}
completed terminal tool succeeded

 • Voyager 1 is a NASA space probe launched on September 5, 1977, a few weeks after its twin Voyager 2. [S1]
   ▌ "Voyager 1 is a NASA space probe launched on September 5, 1977, a few weeks after its twin Voyager 2."
Evidence: 2 of 2 findings backed by a verified quote
```

> The demo's "model" is a deterministic baseline policy, not an LLM. It exists so the whole
> harness can run offline, reproducibly, with no API key. See [Status](#status) for exactly
> what has and has not been run against a live model.

## Why it exists

Research agents fail in predictable ways. This project is built around not doing them:

| Failure | What dossier does |
|---|---|
| Invented citations | A page is only citable once fetched. Each finding needs a source id **and a verbatim quote**; quotes are checked against the stored page text and bounced if they don't match. |
| Runaway cost or endless loops | Hard budgets for model calls, tool calls, tokens, dollars and wall clock; repeated identical tool calls are refused; a run that hits a limit still returns a partial report. |
| Crashes on a bad tool call | Every tool call gets a result: bad arguments, timeouts, crashes and truncated output all come back as errors the model can act on. |
| Context blow-up | Oversized tool output is cut to a head and parked in an artifact store the model can page through. History is never edited, which keeps prompt caching and thinking blocks valid. |
| "It seemed better" | An eval suite with deterministic graders and a regression comparison between runs. |
| Following a malicious URL | SSRF guard on every fetch and redirect hop, `robots.txt` honoured, size and content-type limits. |

## Quick start

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/kunalmohan/dossier.git && cd dossier
make install

# Offline: deterministic baseline over a bundled corpus. No key, no network.
.venv/bin/dossier demo
.venv/bin/dossier trace runs/<the run folder it prints>

# Live: Claude, searching Wikipedia
ant auth login                  # or: export ANTHROPIC_API_KEY=...
.venv/bin/dossier ask "What is the Antikythera mechanism and when was it found?"
```

`--backend brave` (needs `BRAVE_API_KEY`) searches the open web; `--backend corpus --corpus
DIR` searches your own folder of markdown files.

## Commands

| Command | Purpose |
|---|---|
| `dossier ask QUESTION` | Research a question. Live progress on stderr, report on stdout, run folder on disk. Options: `--backend`, `--model`, `--effort`, `--max-steps`, `--max-cost`, `--max-seconds`. |
| `dossier demo` | The same pipeline, offline, on the bundled corpus. |
| `dossier trace RUN` | Timeline of every model call and tool call, plus tokens, cost and time per tool. |
| `dossier eval` | Run the eval suite (`--agent baseline\|claude`, `--repeats`, `--workers`, `--out`). |
| `dossier eval-compare A B` | Compare two result files; exits 1 if any case regressed. |
| `dossier tools` | Print the tool surface the agent is given. |

Exit codes: `ask` exits 0 only for a complete, finished report, so it composes in scripts.

## How it works

```mermaid
flowchart LR
    Q[question] --> LOOP
    subgraph LOOP[agent loop]
        direction TB
        M[model call] --> T{tool calls?}
        T -- yes --> X["run in parallel<br/>validate · time out · retry · truncate"]
        X --> B[budget check]
        B --> M
        T -- no --> N[nudge to submit_report]
        N --> M
    end
    LOOP --> V["submit_report<br/>verify every quote"]
    V -- bounced --> M
    V -- accepted --> R[report.md + trace + sources]
```

Five tools: `web_search`, `fetch_page`, `read_artifact`, `take_note`, `submit_report`.
Details in [docs/architecture.md](docs/architecture.md); the reasoning behind each choice
is in [docs/harness-design.md](docs/harness-design.md).

A finished run is a folder: `report.md`, `report.json`, `trace.jsonl`, `transcript.json`,
`sources.json`, `meta.json`.

## Evals

`dossier eval` runs ten questions over a bundled corpus through the whole harness and
grades them with deterministic checks (finished, no unverified claims, expected facts,
citations present, right source, abstains when it should). See [docs/evals.md](docs/evals.md).

Committed baseline (`evals/results/baseline.json`), the deterministic non-LLM policy:

| | |
|---|---|
| Pass rate | **4 / 10** |
| Passes | the distractor lookup, one two-fact question, the multi-hop question, the out-of-domain abstain |
| Fails | answer sentence ranked below a neighbour (5 cases); **bluffs on a false premise** |

That is the floor a model has to beat, and CI fails if the baseline moves, which catches
harness regressions. Claude's results are **not** in this table yet (see Status).

## Tests

```bash
make test     # 167 tests, ~6s, no network, no API key
make lint
```

* Unit tests for the loop's every exit (budget, loop guard, refusal, truncation, errors),
  the tool registry, quote verification, the fetcher (SSRF, redirects, robots, limits),
  search backends and the graders.
* **Wire-level end-to-end tests** run the full harness through the *real Anthropic SDK*
  against a local fake Messages API. They assert what is actually sent: thinking blocks
  replayed byte-for-byte, parallel tool results in one message, append-only history, a
  byte-stable system prompt and tools block, and cache/cost accounting.

## Status

Honest accounting of what has been verified:

| Verified | How |
|---|---|
| Harness logic, tools, grounding, evals, CLI | 167 tests, CI-ready |
| Anthropic request/response handling | Real SDK against a local fake API (shape, replay, errors) |
| Offline demo, baseline eval, wheel install | Run, including a clean-venv install of the built wheel |
| **Live Claude runs** | **Not run.** The dev session had no API credentials. The client follows the current SDK docs and is covered by the fake-API tests, but no real-model transcript or eval score is claimed. |
| Docker image | Dockerfile written; **not built** (no daemon available). |
| CI | Workflow written; not run (repo not pushed yet). |

First live run: `ant auth login && dossier ask "..."`, then `dossier eval --agent claude
--repeats 3` and commit the results next to the baseline.

## Layout

```
src/dossier/
  agent.py  budget.py  tracing.py  pricing.py  artifacts.py     the harness
  llm/        base, anthropic_client, baseline, scripted
  tools/      registry
  research/   tools, sources, fetch, search, report, session, prompts
  evals/      cases, graders, runner, render
  data/       space_corpus/ (13 docs), space_evals.yaml
  cli.py  factory.py  trace_view.py
tests/  docs/  evals/results/
```

## Limits and next steps

* One agent loop; no sub-agents. Add fan-out when an eval shows a single loop is the limit.
* No history compaction (deliberate; see harness-design). Very long runs end as
  `context_full`.
* HTML pages only; PDFs and JavaScript-rendered pages are reported as unreadable.
* No server-side refusal fallback; a refusal ends the run as `refused`.
* Quote verification proves a quote exists in a page, not that the claim is true.
* Possible extensions: an LLM-judge grader for open-ended answers, an MCP tool bridge, an
  HTML trace viewer.

## License

MIT
