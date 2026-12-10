import json

import pytest
from typer.testing import CliRunner

from dossier.cli import app

runner = CliRunner()


def invoke(*args):
    return runner.invoke(app, list(args))


def test_version():
    result = invoke("--version")
    assert result.exit_code == 0 and "dossier 0.1.0" in result.output


def test_ask_offline_writes_run_folder_and_prints_a_cited_report(tmp_path):
    result = invoke(
        "ask",
        "When did Voyager 1 launch?",
        "--agent",
        "baseline",
        "--backend",
        "corpus",
        "--runs-dir",
        str(tmp_path),
        "--quiet",
    )
    assert result.exit_code == 0, result.output
    assert "September 5, 1977" in result.output
    [run] = list(tmp_path.iterdir())
    assert json.loads((run / "meta.json").read_text())["status"] == "completed"


def test_ask_with_a_custom_corpus(tmp_path):
    corpus = tmp_path / "docs"
    corpus.mkdir()
    (corpus / "cats.md").write_text(
        "---\ntitle: Cats\nurl: https://x/cats\n---\nCats sleep for about sixteen hours a day.\n"
    )
    result = invoke(
        "ask",
        "How many hours do cats sleep?",
        "--agent",
        "baseline",
        "--backend",
        "corpus",
        "--corpus",
        str(corpus),
        "--runs-dir",
        str(tmp_path / "runs"),
        "-q",
    )
    assert result.exit_code == 0 and "sixteen hours" in result.output


def test_claude_without_credentials_fails_with_a_clear_message(tmp_path, monkeypatch):
    for var in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    result = invoke("ask", "q", "--backend", "corpus", "--runs-dir", str(tmp_path / "r"), "-q")
    assert result.exit_code == 1
    assert "no credentials" in result.output.lower() or "ant auth login" in result.output


def test_unknown_backend_is_a_usage_error(tmp_path):
    result = invoke("ask", "q", "--backend", "nope", "--runs-dir", str(tmp_path))
    assert result.exit_code == 2


def test_brave_backend_requires_a_key(tmp_path, monkeypatch):
    monkeypatch.delenv("BRAVE_API_KEY", raising=False)
    result = invoke("ask", "q", "--backend", "brave", "--runs-dir", str(tmp_path))
    assert result.exit_code == 2


def test_trace_shows_timeline_and_summary(tmp_path):
    invoke("demo", "--runs-dir", str(tmp_path))
    [run] = list(tmp_path.iterdir())
    result = invoke("trace", str(run))
    assert result.exit_code == 0
    assert "web_search" in result.output and "model calls" in result.output


def test_trace_missing_path_is_a_usage_error(tmp_path):
    assert invoke("trace", str(tmp_path / "nope")).exit_code == 2


def test_eval_writes_results_and_compare_detects_regressions(tmp_path):
    good = tmp_path / "good.json"
    result = invoke("eval", "--out", str(good))
    assert result.exit_code == 0 and "Pass rate" in result.output
    data = json.loads(good.read_text())
    assert data["summary"]["runs"] == 10

    worse = json.loads(good.read_text())
    for run in worse["runs"]:
        if run["case_id"] == "apollo-13-explosion":
            run["passed"] = False
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(worse))

    regressed = invoke("eval-compare", str(good), str(bad))
    assert regressed.exit_code == 1 and "apollo-13-explosion" in regressed.output
    assert invoke("eval-compare", str(good), str(good)).exit_code == 0


def test_eval_min_pass_rate_gate_sets_exit_code():
    assert invoke("eval", "--min-pass-rate", "0.99").exit_code == 1


def test_tools_lists_the_tool_surface():
    result = invoke("tools")
    for name in ("web_search", "fetch_page", "submit_report", "take_note", "read_artifact"):
        assert name in result.output


@pytest.mark.parametrize("cmd", ["ask", "demo", "trace", "eval", "eval-compare", "tools"])
def test_every_command_has_help(cmd):
    assert invoke(cmd, "--help").exit_code == 0
