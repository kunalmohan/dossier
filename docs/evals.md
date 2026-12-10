# Evals

An agent change is only an improvement if a number says so. `dossier eval` runs a suite of
questions through the full harness and grades each run with **deterministic checks**: no
LLM judge, so results are reproducible and free.

## The suite

`src/dossier/data/space_evals.yaml`: ten questions over a bundled corpus of thirteen short
documents (`space_corpus/`). The corpus is offline on purpose, so a score changes only when
the agent changes, never because a web page did.

| Kind | Cases | What it probes |
|---|---|---|
| single fact | 3 | retrieval and quoting; one is a *distractor* (Apollo 13 vs Apollo 11) |
| two facts | 4 | answer needs two separate sentences |
| multi-hop | 1 | answer spans two documents |
| abstain | 2 | no answer in the corpus, and a false premise |

## Checks

| Check | Passes when |
|---|---|
| `finished` | the run completed and produced a complete (not partial) report |
| `no_unverified_claims` | every finding's quote was found in its source |
| `facts` | every expected fact appears in the summary or a *verified* claim/quote |
| `has_citations` | at least one finding carries a verified quote |
| `right_source` | a cited URL contains an expected substring |
| `abstained` | for abstain cases: confidence is not `high` and the answer is low-confidence or empty |

A case passes only if all its checks pass. Abstain cases reward saying "I could not find
it" and fail a confident answer, which is how a false-premise question catches an agent
that bluffs.

## Metrics, not just pass/fail

Each run also records steps, tool calls, tokens, dollars and seconds. A change that keeps
the pass rate but doubles the tokens shows up in `eval-compare`.

## Running it

```bash
dossier eval --agent baseline                       # offline, deterministic
dossier eval --agent claude --repeats 3 --workers 4 --out evals/results/claude.json
dossier eval-compare evals/results/baseline.json evals/results/claude.json
```

`--repeats` matters for models: one run of a non-deterministic agent is an anecdote. The
report shows `passed/repeats` per case. `eval-compare` exits non-zero if any case's pass
rate dropped, which is what the CI step uses.

## Baseline

`ExtractiveBaseline` is a deterministic policy that searches, reads the top two pages and
quotes the sentences with the most word overlap with the question. It is the floor a model
has to beat.

Committed result (`evals/results/baseline.json`): **4 of 10 pass**. It passes the
distractor case, one two-fact question, the multi-hop question and the out-of-domain abstain.
It fails where word overlap points at the wrong sentence: asked when Apollo 11 landed, it
quotes "the first crewed mission to land on the Moon" (more shared words) instead of the
sentence that holds the date; on two-fact questions it often finds only one of the facts; and
on the false-premise question ("the first Mars rover to find life") it confidently quotes a
plausible sentence instead of abstaining. Those failures are the headroom a reasoning agent
is meant to close.

**Not yet measured:** results for Claude. They need API access, and the suite is ready for it
(`dossier eval --agent claude`). I have not published numbers I did not measure.

## Adding cases

Append to the YAML (`id`, `question`, `expect.facts`, optional `sources_any`, `abstain`,
`max_steps`, `tags`). Unknown keys and duplicate ids are rejected at load time. To evaluate
against a different corpus, pass `--corpus DIR` and `--suite FILE`.
