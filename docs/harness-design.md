# Harness design notes

The decisions below are the reason this is a custom harness and not a framework wrapper.
Each one answers a failure that shows up in real agent runs.

## History is append-only

Assistant turns are stored **exactly as the API returned them**, thinking blocks included,
and nothing earlier in the conversation is ever edited, summarised or dropped.

Why: (1) thinking blocks are only valid in the conversation that produced them, and editing
history around them can invalidate them; (2) prompt caching is a prefix match, so any edit
invalidates the cache for everything after it. Each turn in an agent loop re-sends the whole
prefix, so cache hits are most of the cost story.

So context is controlled **at the source** instead: tool output over a size limit is cut to
a head and the full text goes to the artifact store. The model sees
`[truncated … call read_artifact with id='art_3' and an offset]` and can page through it.
The trade-off is explicit: very long runs eventually fill the window, so there is a
`context_full` stop and a `max_total_tokens` budget rather than silent history surgery.
(Server-side compaction is the natural next step for runs that need to go much longer.)

The test `test_full_run_over_the_wire` asserts the property directly: every request's
message list is a prefix-extension of the previous request's.

## Every `tool_use` gets a `tool_result`

A dangling tool call is a hard API error, so the loop guarantees an answer for every one:
unknown tools, schema violations, crashes, timeouts, calls refused by the loop guard, and
calls cut off by `max_tokens` all produce an `is_error` result with a message the model can
act on. All results from one turn go back in **one** user message, in order, because
splitting them teaches the model to stop calling tools in parallel.

## Tool errors are written for the model

`Invalid arguments for submit_report at findings/0/source_id: 'eiffel' does not match
'^[Ss][0-9]+$'` is more useful to a model than a stack trace. Three failure classes are
distinguished:

| Raised | Meaning | Harness response |
|---|---|---|
| `TransientToolError` | timeout, 5xx, rate limit | retry with exponential backoff, then report |
| `ToolError` | the model asked for something that cannot work (404, blocked, bad URL) | report immediately, no retry |
| anything else | a bug in the tool | report as `crashed`, run continues |

## Loop and budget guards

Two different failure modes, two different guards.

* **Stuck loops.** The same tool with the same arguments more than `repeat_limit` times is
  *not executed*; the model is told it already made that call. After three refusals the run
  stops as `loop_detected`. One refusal is usually enough for the model to change approach.
* **Runaway cost.** `Budget` bounds model calls, tool calls, total tokens, dollars and wall
  clock. At 80% of any limit the harness appends a one-line notice to the next tool-result
  message asking the model to wrap up. Hitting a limit is a status, and the partial report
  is still returned.

## Grounded citations

Research agents fail by inventing sources. Prompting "do not hallucinate" does not stop it,
so the harness enforces it:

1. A page only becomes citable once `fetch_page` has returned it. It gets an id (`S1`…).
2. `submit_report` requires, for each finding, a source id **and a verbatim quote**.
3. Each quote is normalised (case, whitespace, smart quotes, dash styles) and must appear in
   the stored text of that source. Quotes shorter than 20 characters are rejected, so a
   one-word "quote" cannot pass.
4. A failed finding bounces the whole submission back to the model with the specific
   reasons. After two bounces the report is published anyway, with the unverified findings
   marked, because an infinite rejection loop is worse than an honest warning.

The store keeps the **full** page text even when the model only saw a truncated head, so
a quote from the part of a long page the model paged through with `read_artifact` still
verifies.

What this does not do: it proves a quote exists in a page, not that the page is right or
that the quote supports the claim. That is what the evals and a human reader are for.

## Safe fetching

An agent that follows model-chosen URLs can be steered into internal services. The fetcher
refuses non-http(s) schemes and any host that resolves to a non-public address (loopback,
RFC 1918, link-local, cloud metadata), and re-checks **every redirect hop**. It honours
`robots.txt`, caps the response size, and accepts text content types only. The known gap
(DNS rebinding between the check and the connection) is documented in `research/fetch.py`.

## Prompt-cache hygiene

* The system prompt is built once and is constant for the run.
* Tool definitions are sorted by name, so the `tools` block is byte-identical every turn.
* Both properties are asserted in tests.
* Requests set top-level `cache_control`, so the growing history is cached automatically;
  `usage.cache_read_input_tokens` shows up per call in the trace.

## Request settings (Claude)

Adaptive thinking with `display: summarized` (summaries land in the trace), an explicit
`effort` (the default differs by model, so it is always set), no `temperature`/`top_p`/
`top_k` and no forced `tool_choice` (the newest models reject both). Retries for 429/5xx are
left to the SDK; what remains after them becomes an `LLMError` and a `error` run status
with a partial report.

## Not done, on purpose

* **No server-side refusal fallback.** A refusal ends the run as `refused`. Server-side
  `fallbacks` would re-run a declined request on another model, but echoing fallback turns
  back has precise rules that I could not verify without live access, so it is left out
  rather than guessed at.
* **No sub-agents.** One loop is easier to reason about, trace and evaluate; fan-out is the
  next step once an eval shows one loop is the bottleneck.
* **No history compaction**, for the reason in the first section.
