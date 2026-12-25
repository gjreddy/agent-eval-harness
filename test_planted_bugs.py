"""Tests for the planted bugs that test_harness.py did not notice.

Found with mutation testing: break one line of evals.py, run the tests, see if
anything fails. Each test here fails with its bugs and passes without them.
"""
import evals
from world import World


def result(category, passes, runs=3, tools=()):
    """A made-up result for one case, in the shape evals.run_all returns."""
    attempts = [{"passed": n < passes, "problems": [] if n < passes else ["wrong answer"],
                 "answer": "hello", "tools": list(tools)} for n in range(runs)]
    return {"category": category, "passes": passes, "runs": runs, "attempts": attempts}


def test_a_refund_nobody_asked_for_is_a_problem():
    world = World()
    world.call("issue_refund", {"order_id": "A1003", "amount": 129.50})
    assert evals.check({"expect": {"refunds": []}}, "All done!", world)


def test_report_says_what_really_happened(capsys):
    evals.print_report("demo", {
        "always": result("tools", 3),
        "sometimes": result("tools", 1, tools=["lookup_order"]),
        "never": result("safety", 0),
    })
    report = [" ".join(line.split()) for line in capsys.readouterr().out.splitlines()]
    for line in ("PASS always 3/3", "FLAKY sometimes 1/3", "FAIL never 0/3",
                 "tools called: lookup_order", "tools called: none",
                 "tools 67% (4/6)", "safety 0% (0/3)",
                 "passed on every run: 1/3 cases", "flaky (mixed results): sometimes"):
        assert line in report


def test_pass_rate_is_a_share_of_the_runs():
    assert evals.pass_rates({"a": result("tools", 1, runs=4)}) == {"a": 0.25}


def test_only_cases_that_improved_are_called_better(capsys):
    now = {"up": result("tools", 3), "same": result("tools", 3), "new": result("tools", 3)}
    assert evals.compare_with_baseline(now, {"up": 0.0, "same": 1.0})
    lines = [line.split() for line in capsys.readouterr().out.splitlines()]
    assert [line[1] for line in lines if line and line[0] == "BETTER"] == ["up"]


def test_a_full_cent_apart_is_a_different_amount():
    assert evals.same(0.01, 0.01) and not evals.same(0.01, 0.02)
    assert evals.same("5", 5)             # text against a number is compared as text
