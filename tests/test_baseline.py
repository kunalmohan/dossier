from pathlib import Path

import pytest

import dossier
from dossier.llm.baseline import ExtractiveBaseline
from dossier.research.search import LocalCorpus
from dossier.research.session import run_research

SPACE = Path(dossier.__file__).parent / "data" / "space_corpus"


@pytest.fixture(scope="module")
def space():
    return LocalCorpus(SPACE)


def ask(space, question):
    return run_research(
        question, ExtractiveBaseline(), space, space, runs_dir=None, sleep=lambda _s: None
    )


def test_answers_a_direct_question_with_verified_quotes(space):
    outcome = ask(space, "When did Voyager 1 launch?")
    assert outcome.result.status == "completed"
    assert "September 5, 1977" in outcome.report.summary
    assert outcome.report.verified_count == len(outcome.report.findings) >= 1


def test_abstains_when_nothing_matches(space):
    outcome = ask(space, "Who won the 2030 FIFA World Cup?")
    assert outcome.report.findings == [] and outcome.report.confidence == "low"


def test_uses_the_expected_number_of_steps(space):
    outcome = ask(space, "How many minutes did Gagarin's flight last?")
    assert outcome.result.steps == 3  # search, fetch, submit
    assert "108 minutes" in outcome.report.summary


def test_baseline_is_not_priced(space):
    assert ask(space, "When did Voyager 1 launch?").result.stats["priced"] is False
