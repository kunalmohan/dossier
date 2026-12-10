from dossier.budget import Budget, BudgetTracker
from dossier.types import Usage


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def tracker(**kw):
    clock = Clock()
    return BudgetTracker(Budget(**kw), clock=clock), clock


def test_fresh_tracker_is_not_exhausted():
    t, _ = tracker()
    assert t.exhausted() is None


def test_step_limit():
    t, _ = tracker(max_steps=2)
    t.record_step(Usage(), 0)
    assert t.exhausted() is None
    t.record_step(Usage(), 0)
    assert t.exhausted().limit == "steps"


def test_cost_limit_reports_detail():
    t, _ = tracker(max_cost_usd=0.10)
    t.record_step(Usage(), 0.11)
    hit = t.exhausted()
    assert hit.limit == "cost" and "$0.11/$0.10" in hit.detail


def test_token_limit_counts_all_token_kinds():
    t, _ = tracker(max_total_tokens=100)
    t.record_step(Usage(10, 10, 40, 40), 0)
    assert t.exhausted().limit == "tokens"


def test_time_limit_uses_the_clock():
    t, clock = tracker(max_seconds=30)
    clock.now = 29
    assert t.exhausted() is None
    clock.now = 31
    assert t.exhausted().limit == "time"


def test_tool_call_limit():
    t, _ = tracker(max_tool_calls=3)
    t.record_tool_calls(3)
    assert t.exhausted().limit == "tool_calls"


def test_warning_fires_once_when_threshold_crossed():
    t, _ = tracker(max_steps=10, warn_at=0.8)
    for _ in range(7):
        t.record_step(Usage(), 0)
    assert t.should_warn() is None
    t.record_step(Usage(), 0)
    assert "steps" in t.should_warn()
    assert t.should_warn() is None
