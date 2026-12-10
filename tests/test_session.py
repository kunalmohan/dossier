import json

from dossier.budget import Budget
from dossier.llm import ScriptedModel, Turn
from dossier.research.session import run_research


def eiffel_script(quote="It is 330 metres tall including antennas."):
    return [
        Turn(text="Searching.", tool_calls=[("web_search", {"query": "Eiffel Tower height"})]),
        Turn(tool_calls=[("fetch_page", {"url": "https://corpus.test/eiffel"})]),
        Turn(
            tool_calls=[
                (
                    "submit_report",
                    {
                        "summary": "330 m [S1].",
                        "findings": [{"claim": "330 m tall", "source_id": "S1", "quote": quote}],
                        "confidence": "high",
                    },
                )
            ]
        ),
    ]


def go(corpus, script, tmp_path, **kw):
    return run_research(
        "How tall is the Eiffel Tower?",
        ScriptedModel(script),
        corpus,
        corpus,
        runs_dir=tmp_path / "runs",
        sleep=lambda _s: None,
        **kw,
    )


def test_happy_path_writes_a_complete_run_directory(corpus, tmp_path):
    outcome = go(corpus, eiffel_script(), tmp_path)
    assert outcome.result.status == "completed"
    assert outcome.report.status == "complete" and outcome.report.verified_count == 1
    files = {p.name for p in outcome.run_dir.iterdir()}
    assert {"trace.jsonl", "report.md", "report.json", "sources.json", "meta.json"} <= files
    assert "transcript.json" in files
    assert json.loads((outcome.run_dir / "meta.json").read_text())["status"] == "completed"
    assert "330 m tall" in (outcome.run_dir / "report.md").read_text()


def test_trace_file_covers_the_whole_run(corpus, tmp_path):
    outcome = go(corpus, eiffel_script(), tmp_path)
    kinds = [json.loads(line)["type"] for line in (outcome.run_dir / "trace.jsonl").open()]
    assert kinds[0] == "run_start" and kinds[-1] == "run_end"
    assert kinds.count("tool_call") == 3


def test_fabricated_quote_is_bounced_and_the_model_can_fix_it(corpus, tmp_path):
    script = eiffel_script(quote="The tower is roughly four hundred metres tall.")
    fixed = eiffel_script()[-1]
    outcome = go(corpus, script + [fixed], tmp_path)
    assert outcome.result.status == "completed"
    assert outcome.report.verified_count == 1  # second attempt used a real quote


def test_budget_exhaustion_returns_a_partial_report_from_notes(corpus, tmp_path):
    script = [
        Turn(tool_calls=[("take_note", {"text": "Eiffel Tower finished in 1889"})]),
        Turn(tool_calls=[("web_search", {"query": "eiffel"})]),
        Turn(tool_calls=[("web_search", {"query": "paris"})]),
    ]
    outcome = go(corpus, script, tmp_path, budget=Budget(max_steps=2))
    assert outcome.result.status == "budget_exhausted"
    assert outcome.report.status == "partial"
    assert "finished in 1889" in outcome.report.summary
    assert "Partial result" in (outcome.run_dir / "report.md").read_text()


def test_prose_answer_is_kept_but_marked_unverified(corpus, tmp_path):
    outcome = go(corpus, [Turn(text="It is about 330 m.")] * 3, tmp_path)
    assert outcome.report.status == "partial"
    assert "unverified" in outcome.report.note.lower()
    assert outcome.report.summary == "It is about 330 m."


def test_system_prompt_is_identical_on_every_request(corpus, tmp_path):
    model = ScriptedModel(eiffel_script())
    run_research("q", model, corpus, corpus, runs_dir=None, sleep=lambda _s: None)
    assert len({r.system for r in model.requests}) == 1
    assert len({json.dumps(r.tools) for r in model.requests}) == 1  # tools block stable too


def test_runs_without_a_directory_write_nothing(corpus, tmp_path):
    outcome = run_research(
        "q", ScriptedModel(eiffel_script()), corpus, corpus, runs_dir=None, sleep=lambda _s: None
    )
    assert outcome.run_dir is None and outcome.result.ok
