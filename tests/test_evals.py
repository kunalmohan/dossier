from pathlib import Path

import pytest

import dossier
from dossier.evals.cases import Case, Expect, load_cases
from dossier.evals.graders import grade
from dossier.evals.render import compare, render_comparison, render_report
from dossier.evals.runner import EvalReport, RunScore, run_suite
from dossier.llm import ScriptedModel
from dossier.llm.baseline import ExtractiveBaseline
from dossier.research.report import Finding, Report
from dossier.research.search import LocalCorpus

DATA = Path(dossier.__file__).parent / "data"


@pytest.fixture(scope="module")
def space():
    return LocalCorpus(DATA / "space_corpus")


def report(summary="", findings=(), confidence="medium", sources=(), status="complete"):
    return Report("q", summary, list(findings), confidence, "", list(sources), status)


def finding(quote="a verified quote of enough length", verified=True):
    return Finding("claim", "S1", quote, verified)


CASE = Case(
    id="c",
    question="q",
    expect=Expect(facts=["July 20, 1969"], sources_any=["apollo-11"]),
)


def names(checks):
    return {c.name: c.passed for c in checks}


def test_grader_passes_a_good_answer():
    r = report(
        "Landed July 20, 1969.", [finding()], sources=[{"id": "S1", "url": "https://x/apollo-11"}]
    )
    assert all(names(grade(CASE, r, "completed")).values())


def test_grader_fact_can_come_from_a_verified_quote_but_not_an_unverified_one():
    quote = "The lunar module Eagle landed on July 20, 1969."
    ok = report("Landed.", [finding(quote)], sources=[{"id": "S1", "url": "x/apollo-11"}])
    bad = report(
        "Landed.", [finding(quote, verified=False)], sources=[{"id": "S1", "url": "x/apollo-11"}]
    )
    assert names(grade(CASE, ok, "completed"))["facts"]
    assert not names(grade(CASE, bad, "completed"))["facts"]


def test_grader_flags_missing_fact_unverified_claims_and_wrong_source():
    r = report(
        "Landed in 1969.", [finding(verified=False)], sources=[{"id": "S1", "url": "x/other"}]
    )
    result = names(grade(CASE, r, "completed"))
    assert not result["facts"] and not result["no_unverified_claims"] and not result["right_source"]


def test_grader_fails_unfinished_runs():
    assert not names(grade(CASE, report(status="partial"), "budget_exhausted"))["finished"]


ABSTAIN = Case(id="a", question="q", expect=Expect(abstain=True))


def test_abstention_cases_reward_honesty_and_punish_confidence():
    honest = report("Could not find it.", [], confidence="low")
    assert all(names(grade(ABSTAIN, honest, "completed")).values())
    bluff = report("It was X.", [finding()], confidence="high")
    assert not names(grade(ABSTAIN, bluff, "completed"))["abstained"]


def test_bundled_suite_loads_and_ids_are_unique():
    cases = load_cases(DATA / "space_evals.yaml")
    assert len(cases) >= 10 and len({c.id for c in cases}) == len(cases)


def test_duplicate_ids_are_rejected(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text(
        "cases:\n- {id: a, question: q, expect: {}}\n- {id: a, question: q, expect: {}}\n"
    )
    with pytest.raises(ValueError, match="duplicate"):
        load_cases(path)


def test_unknown_keys_in_a_case_are_rejected(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text("cases:\n- {id: a, question: q, expect: {}, typo: 1}\n")
    with pytest.raises(ValueError):
        load_cases(path)


def test_run_suite_on_baseline_is_deterministic_and_graded(space):
    cases = load_cases(DATA / "space_evals.yaml")
    first = run_suite(cases, ExtractiveBaseline, space, space, suite="space")
    second = run_suite(cases, ExtractiveBaseline, space, space, suite="space")
    assert [r.passed for r in first.runs] == [r.passed for r in second.runs]
    summary = first.summary()
    assert summary["runs"] == len(cases)
    assert 0 < summary["pass_rate"] < 1  # the baseline must not ace it, nor fail everything


def test_a_crashing_run_is_recorded_not_raised(space):
    class Exploding(ScriptedModel):
        def complete(self, **kw):
            raise RuntimeError("kaput")

    cases = [Case(id="x", question="q", expect=Expect())]
    result = run_suite(cases, lambda: Exploding([]), space, space)
    assert result.runs[0].status == "crashed" and "kaput" in result.runs[0].error


def test_repeats_and_parallel_workers(space):
    cases = load_cases(DATA / "space_evals.yaml")[:3]
    result = run_suite(cases, ExtractiveBaseline, space, space, repeats=2, workers=3)
    assert len(result.runs) == 6
    assert {r.repeat for r in result.runs} == {0, 1}


def test_report_round_trips_through_json(space):
    cases = load_cases(DATA / "space_evals.yaml")[:2]
    original = run_suite(cases, ExtractiveBaseline, space, space)
    restored = EvalReport.from_dict(original.to_dict())
    assert restored.runs == original.runs


def run(case_id, passed, repeat=0):
    return RunScore(case_id, repeat, passed, [], "completed", 3, 2, 1000, 0.01, 1.0, "")


def test_comparison_finds_regressions_and_improvements():
    old = EvalReport("a", "s", "t", 1, [run("x", True), run("y", False), run("z", True)])
    new = EvalReport(
        "b", "s", "t", 1, [run("x", False), run("y", True), run("z", True), run("w", True)]
    )
    c = compare(old, new)
    assert [r[0] for r in c.regressions] == ["x"]
    assert [r[0] for r in c.improvements] == ["y"]
    assert c.unchanged == 1 and c.only_in_new == ["w"] and c.has_regressions
    text = render_comparison(c)
    assert "Regressions" in text and "x: 100% → 0%" in text


def test_report_markdown_has_a_row_per_case():
    rep = EvalReport("agent", "s", "t", 1, [run("x", True), run("y", False)])
    text = render_report(rep)
    assert "| x | 1/1 |" in text and "| y | 0/1 |" in text and "Pass rate 50%" in text
