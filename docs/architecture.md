# Architecture

dossier is a research agent split into a **generic harness** (`agent`, `tools`, `budget`,
`tracing`, `llm`) and a **research application** on top of it (`research`, `evals`). The
harness knows nothing about web pages or citations; the application knows nothing about
the loop.

```mermaid
flowchart TB
    CLI["cli<br/>ask / demo / trace / eval"] --> SESSION

    subgraph Application
        SESSION["research.session<br/>wires one run, writes artifacts"] --> TOOLS
        TOOLS["research.tools<br/>web_search, fetch_page, take_note,<br/>read_artifact, submit_report"]
        TOOLS --> SOURCES["research.sources<br/>source ids + verbatim quote check"]
        TOOLS --> FETCH["research.fetch<br/>SSRF guard, robots.txt, extraction"]
        TOOLS --> SEARCH["research.search<br/>Wikipedia / Brave / local BM25"]
    end

    subgraph Harness
        SESSION --> AGENT
        AGENT["agent<br/>the loop"] --> LLM["llm.LLMClient<br/>(interface)"]
        AGENT --> REG["tools.registry<br/>validate, time out, retry, truncate"]
        AGENT --> BUD["budget<br/>steps, tokens, cost, time"]
        AGENT --> TRACE["tracing<br/>trace.jsonl"]
    end

    LLM --> CLAUDE["AnthropicModel<br/>Messages API"]
    LLM --> BASE["ExtractiveBaseline<br/>deterministic, offline"]
    LLM --> SCRIPT["ScriptedModel<br/>tests"]
    REG --> TOOLS
```

## One turn of the loop

```
          ┌───────────────────────────────────────────────────────────┐
          │ budget left?  no → stop: budget_exhausted                 │
          └───────────────────────────────┬───────────────────────────┘
                                          ▼
                    model call (system + tools + full history)
                                          │
      refusal ──► stop: refused           │
      too much context ──► stop: context_full
                                          ▼
   ┌────────────── stop_reason ──────────────────────────────────────────┐
   │ tool_use              │ end_turn / no tools      │ max_tokens        │
   │ run all calls in      │ nudge to call            │ ask the model to  │
   │ parallel; every       │ submit_report (x2),      │ continue briefly; │
   │ call gets a result    │ then accept the text     │ cut-off tool calls│
   │ (even refusals and    │                          │ get error results │
   │ errors), one message  │                          │                   │
   └───────────┬───────────┴──────────────────────────┴───────────────────┘
               ▼
   terminal tool succeeded? → stop: completed
   repeated calls refused 3 times? → stop: loop_detected
   otherwise loop
```

Every stop condition is a **status on the result**, not an exception, and the caller
always gets a report: if the run did not finish, `salvage_report` builds a partial one from
the notes and the sources collected so far.

## Modules

| Module | Responsibility |
|---|---|
| `agent` | The loop, stop conditions, loop detection, budget nudges. Provider-agnostic. |
| `llm/base` | The `LLMClient` interface: one `complete()` call. |
| `llm/anthropic_client` | Claude via the official SDK: adaptive thinking, effort, prompt caching, error mapping. |
| `llm/baseline`, `llm/scripted` | Deterministic stand-ins for the demo, the evals and the tests. |
| `tools/registry` | Schema validation, timeouts, retries on transient errors, output truncation. |
| `artifacts` | Holds full-size tool output; the model pages through it with `read_artifact`. |
| `budget` | Hard limits and the "wrap up" warning. |
| `tracing`, `trace_view` | Append-only JSONL events; terminal timeline and summary. |
| `pricing` | Per-model token prices and cost arithmetic (cache reads/writes priced separately). |
| `research/tools` | The five tools, bound to one run's state. |
| `research/sources` | Source ids, quote normalisation and verification. |
| `research/fetch` | Safe page fetching and text extraction. |
| `research/search` | Search backends and the offline BM25 corpus. |
| `research/report` | `Report`, markdown rendering, partial-report salvage. |
| `research/session` | Builds one run and writes its folder. |
| `evals/*` | Cases, deterministic graders, runner, comparison. |

## A run on disk

```
runs/20261210-221500-when-did-voyager-1-launch/
  report.md        the answer, with findings, quotes and sources
  report.json      the same, structured
  trace.jsonl      every model call, tool call, result, nudge and budget event
  transcript.json  the full message history as sent to the model
  sources.json     every page the agent read
  meta.json        status, stats, searches
  artifacts/       full text of any tool output that was truncated in context
```
