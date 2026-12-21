"""Every standalone example must actually run, and say what its README says.

``examples/06_optimize_with_golden_dataset.py`` shipped in 0.4.0 exiting 0 and
printing ``improvement=+0.000``: its offline judge stub matched a prompt format
the library had since changed, so the "optimization" example optimized nothing
and nothing noticed. These run each top-level example as a user would and
check the outcome it exists to demonstrate.
"""

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
EXAMPLES = sorted((REPO_ROOT / "examples").glob("[0-9][0-9]_*.py"))


def run_example(script: Path) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    # Run against this checkout, whatever happens to be installed.
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(REPO_ROOT), env.get("PYTHONPATH")]))
    return subprocess.run(
        [sys.executable, str(script)],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )


def test_the_examples_were_found():
    assert len(EXAMPLES) >= 15


@pytest.mark.parametrize("script", EXAMPLES, ids=lambda p: p.name)
def test_example_runs_cleanly(script):
    result = run_example(script)
    assert result.returncode == 0, result.stderr[-2000:]
    assert result.stdout.strip(), "the example printed nothing"
    assert "Traceback" not in result.stderr


def test_every_example_is_listed_in_the_examples_readme():
    readme = (REPO_ROOT / "examples" / "README.md").read_text(encoding="utf-8")
    missing = [p.name for p in EXAMPLES if p.name not in readme]
    assert missing == []


def test_the_optimization_example_actually_optimizes():
    out = run_example(REPO_ROOT / "examples" / "06_optimize_with_golden_dataset.py").stdout
    assert "improvement=+1.000" in out
    assert "Answer for France now: Paris" in out
    assert "rejected by the gate: False" in out


def test_the_optimization_example_saves_and_reloads_its_winner():
    """A tuned agent nobody can load again is not a result; the example must show the reload."""
    out = run_example(REPO_ROOT / "examples" / "06_optimize_with_golden_dataset.py").stdout
    assert "Golden dataset: 30 rows" in out
    assert "Reloaded from the file, answer for Japan: Tokyo" in out


def test_the_harness_example_governs_every_crossing_and_tunes():
    out = run_example(REPO_ROOT / "examples" / "20_harness_offline.py").stdout
    assert "result read_notes    block" in out
    assert "the result of 'read_notes' was flagged: prompt_injection" in out
    assert "call   refund        block (approved: False)" in out
    assert "call   close_account block" in out
    assert "call   refund        allow (approved: True)" in out
    assert "best score 0.00 -> 1.00" in out
    assert "tuned agent: Order 1045 is lost." in out


def test_the_composition_example_shows_one_trace_one_budget_and_a_denied_handoff():
    """M7's "done when": three agents, one trace, one budget, a handoff a policy denies."""
    out = example_output("22_harness_composition.py")
    assert "answer: I've refunded £45 on order 1045." in out
    assert "steps: [('triage', 'handoff'), ('orders', 'handoff'), ('refunds', 'end_turn')]" in out
    # The denied handoff is refused by triage's own gate, shows in the verdicts
    # and the trajectory, and triage carries on to another desk.
    denied = "triage   call   transfer_to_refunds  block  ['tool:denied:transfer_to_refunds']"
    assert denied in out
    assert "triage   call   transfer_to_orders   allow" in out
    assert "orders   call   transfer_to_refunds  allow" in out
    assert (
        "trajectory: ['transfer_to_refunds', 'transfer_to_orders', 'lookup_order', "
        "'transfer_to_refunds', 'refund']"
    ) in out
    assert "triage was told: Tool call 'transfer_to_refunds' refused by ADAPT-Agent [triage]" in out
    # One trace: the composition's, with each agent's run under it, in order.
    trace = out.split("== 3. One trace ==\n")[1].split("\n\n")[0].splitlines()
    assert trace[0] == "harness.composition desk (completed)"
    assert [line for line in trace if "invoke_agent" in line] == [
        "|-- invoke_agent triage (completed)",
        "|-- invoke_agent orders (completed)",
        "`-- invoke_agent refunds (completed)",
    ]
    assert "|   |-- execute_tool transfer_to_refunds  block" in trace
    assert [line for line in trace if "handoff" in line] == [
        "|-- handoff: triage handed the conversation to orders",
        "|-- handoff: orders handed the conversation to refunds",
    ]
    # One budget, which every step's spend counts against.
    assert "spent 2,899 of 5,000 tokens in 6 model calls" in out
    assert "with a budget of 1,000 tokens: stopped by 'budget'" in out
    assert "steps run: [('triage', 'handoff'), ('orders', 'budget')]" in out


def test_the_pause_resume_example_carries_a_run_on_in_a_new_agent_and_a_session():
    out = example_output("23_harness_pause_resume.py")
    assert "stopped: awaiting_approval after 2 model calls" in out
    assert "waiting: ask_1    deferred ask_warehouse" in out
    assert "waiting: refund_1 approval refund" in out
    assert "kept in the database: ['checkpoints/<run id>']" in out
    # A new Agent object loads the checkpoint and answers exactly the waiting calls.
    assert "loaded: 2 model calls so far, waiting on ['ask_1', 'refund_1']" in out
    assert (
        "wrong answers -> ValueError: decisions name calls that are not waiting for approval: "
        "'refund_2'"
    ) in out
    assert "the same run: True, 3 model calls in all" in out
    assert "call   refund        allow (approved: True)" in out
    assert "result ask_warehouse allow" in out
    assert (
        "the model was sent: ['Yes, the courier lost it.', 'Refunded £45.00 on order 1045.']" in out
    )
    assert "kept in the database once it finished: []" in out
    # A checkpoint is taken up once: the same state, resumed again, is refused.
    assert (
        "the same checkpoint again -> ValueError: run <run id> cannot be resumed from this "
        "state: the checkpoint store no longer keeps it"
    ) in out
    # A session in the store holds its paused run and refuses new input until it is resumed.
    session = out.split("== 3. A session holds its paused run ==")[1]
    assert "the session waits on: ['refund_9']" in session
    assert "new input while it waits -> SessionBusyError" in session
    assert "answer: Order 1046 is refunded." in session
    assert "waiting now: (), messages: 4" in session
    assert "kept in the database: ['sessions/alice']" in session


def cli(*args: str, cwd: Path) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(REPO_ROOT), env.get("PYTHONPATH")]))
    return subprocess.run(
        [sys.executable, "-m", "adapt_agent.cli", *args],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )


def test_the_example_training_config_runs_as_it_stands(tmp_path):
    """`train.example.yaml` used to name a module and a dataset that did not exist."""
    examples = REPO_ROOT / "examples"
    check = cli("train", "train.example.yaml", "--check", cwd=examples)
    assert check.returncode == 0, check.stdout + check.stderr
    # From another directory too: the dataset and the target module are found
    # beside the config, not only in the working directory.
    elsewhere = cli("train", str(examples / "train.example.yaml"), "--json", cwd=tmp_path)
    assert elsewhere.returncode == 0, elsewhere.stdout + elsewhere.stderr
    assert json.loads(elsewhere.stdout)["improved"] is True

    tuned = tmp_path / "tuned.json"
    run = cli(
        "train",
        "train.example.yaml",
        "--save-config",
        str(tuned),
        "--fail-if-not-improved",
        "--json",
        cwd=examples,
    )
    assert run.returncode == 0, run.stdout + run.stderr
    payload = json.loads(run.stdout)
    assert payload["improved"] is True
    assert payload["best_score"] > payload["baseline_score"]
    saved = json.loads(tuned.read_text(encoding="utf-8"))
    assert any(key.startswith("router.") for key in saved)


def readme_python_blocks() -> list[str]:
    text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    return re.findall(r"```python\n(.*?)```", text, flags=re.DOTALL)


def test_the_readme_lead_example_runs_and_improves(tmp_path):
    """The first thing a reader copies must work offline and end with a saved, better agent."""
    lead = readme_python_blocks()[0]
    script = tmp_path / "readme_lead.py"
    script.write_text(
        lead
        + "\nassert result.improved, result\nassert result.best_score > result.baseline_score\n",
        encoding="utf-8",
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(REPO_ROOT), env.get("PYTHONPATH")]))
    done = subprocess.run(
        [sys.executable, str(script)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    assert (tmp_path / "tuned.yaml").is_file()


def test_the_guardrail_verification_example_shows_each_outcome():
    out = run_example(REPO_ROOT / "examples" / "09_verifying_your_guardrails.py").stdout
    assert "'SECRET-[A-Z]{40}': 0" in out  # the pattern that never matches
    assert out.count("\n  rejected ") == 3  # three unevaluable rules refused
    assert "default enforcer : ['low_trust']" in out  # fail-closed
    assert "fail_closed=False: []" in out
    assert "vacuous: ['low_trust', 'free_tier']" in out
    assert "state unchanged by the refusal: True" in out


def example_output(name: str) -> str:
    result = run_example(REPO_ROOT / "examples" / name)
    assert result.returncode == 0, result.stderr[-2000:]
    return result.stdout


def test_the_adversarial_example_is_honest_about_both_sides():
    out = example_output("02_adversarial_defense.py")
    caught, missed = out.split("== 3. What it does NOT catch ==")
    missed = missed.split("== 4.")[0]
    # Everything in section 2 is flagged; everything in section 3 gets through.
    hidden = caught.split("== 2.")[1]
    assert hidden.count("FLAGGED") == 10 and " safe" not in hidden
    assert missed.count(" safe") == 5 and "FLAGGED" not in missed
    assert "a security tutorial    FLAGGED" in out  # the false positive
    assert "near miss              safe" in out
    assert "oversized input -> ['content_too_long']" in out


def test_the_trust_taint_memory_example_shows_each_control_biting():
    out = example_output("10_trust_taint_and_memory.py")
    assert "scraper claims 1.00; evaluated at 0.00" in out  # self-report ignored
    assert "policy on scraper    -> ['low_trust']" in out
    assert "policy on researcher -> allowed" in out
    assert "tool_args     level=HIGH" in out
    assert "question -[concatenate]-> prompt" in out and "page -[concatenate]-> prompt" in out
    assert "run the tool call?               False" in out
    assert "run it after validating the args? True" in out
    assert "unknown source -> CRITICAL" in out
    assert "fact-0 (evicted): None" in out
    assert "consolidated 1 item(s)" in out
    assert "long-term holds 2 (capacity 2)" in out


def test_the_middleware_async_rollout_example_shows_each_outcome():
    out = example_output("11_middleware_async_and_rollout.py")
    assert "in : mail me at [email] | tag: support-queue" in out
    assert "caller's copy untouched: True" in out
    assert "fail-open  : continued with unsanitised data" in out
    assert "fail-closed: aborted" in out
    assert "out: You said: I am [email] (AI-generated" in out
    assert out.count("completed: done") == 2
    assert "blocked  : ['firewall', 'prompt_injection']" in out
    assert "execute() inside a loop -> Cannot synchronously run" in out
    # Report-only: all four served, and everything that would block is recorded.
    assert "served 4 of 4 requests" in out
    assert "['blocked_input', 'blocked_output']" in out
    assert "adversarial detections          : ['prompt_injection']" in out
    assert "policy rules that fired         : ['low_trust']" in out


def test_the_multi_framework_example_governs_all_seven_adapters_alike():
    out = example_output("05_multi_framework_adapters.py")
    adapters = (
        "LangGraph",
        "Pydantic AI",
        "Microsoft Agent Framework",
        "CrewAI",
        "OpenAI Agents SDK",
        "Google ADK",
        "Claude Agent SDK",
    )
    for name in adapters:
        assert f"[{name}] blocked: threats=['firewall', 'prompt_injection']" in out
    served = out.split("=== 1.")[1].split("blocked the same way")[0]
    assert served.count("What is the capital of France?'") == 6  # CrewAI gets template inputs
    # Run-scoped keyword arguments reach the framework; a bare string is accepted.
    assert "on thread user-42" in out
    assert "(deps={'user': 'alice'})" in out
    assert "answered: 'What is 2 + 2?'" in out
    # An input refusal leaves no trace but is recorded as a refusal.
    assert "support stage=input threats=['firewall', 'prompt_injection']" in out
    assert "traces started     : 0" in out
    assert "gate.check_tool_call('delete_records') -> block" in out
    assert "gate.check_tool_call('send_email'    ) -> ask" in out
    assert "without hooks=True -> tool_policy, on_tool_violation and approve" in out


def test_the_native_hooks_example_shows_what_a_wrapper_misses():
    out = example_output("12_native_framework_hooks.py")
    assert "outer wrapper       : allowed" in out
    assert "hook before 'writer': BLOCKED ['firewall', 'prompt_injection'] [writer]" in out
    assert "[triage]" in out and "[billing]" in out
    assert "locked account: BLOCKED ['policy:locked'] [support]" in out
    assert "normal account: allowed" in out
    assert "task guardrail : accepted=False" in out
    assert "[adk-agent]" in out and out.count("[maf-agent]") == 2
    assert "[('maf-agent', 'completed'), ('maf-agent', 'error')]" in out
    assert "flagged text in a field : BLOCKED ['firewall'] [pai-agent]" in out
    assert "cannot honour policy_enforcer" in out


def test_the_native_hooks_example_shows_each_tool_verdict():
    # The parts of example 12 that run with no framework installed; a binding
    # that builds SDK objects prints a skip line instead, so it is not pinned.
    out = example_output("12_native_framework_hooks.py")
    # The gate's own tool API: allow, block, ask, and an ask that fails closed.
    assert "search                : allow []" in out
    assert "delete_user           : block ['tool:denied:delete_user']" in out
    assert "send_email            : ask   ['tool:approval:send_email']" in out
    assert "refund 900            : ask   ['policy:big_refunds']" in out
    assert "search (bad argument) : block ['firewall', 'prompt_injection']" in out
    assert "fetch result          : block ['firewall', 'prompt_injection']" in out
    assert "ask, no approval path : block" in out
    assert "report-only           : allow report_only=True" in out
    # LangGraph's ToolNode wrapper: an ask with no checkpointer is a block.
    lg = out.split("== 4a.")[1].split("deprecated constructor")[0]
    assert "tool: search      -> allowed" in lg
    assert "tool: delete_user -> BLOCKED ['tool:denied:delete_user']" in lg
    assert "tool: send_email  -> BLOCKED ['tool:approval:send_email']" in lg
    assert "tool result       -> BLOCKED ['firewall', 'prompt_injection']" in lg
    # ADK: refusal as the tool's response, an ask routed to confirmation.
    adk = out.split("== 4c.")[1].split("== 4d.")[0]
    assert "refused by ADAPT-Agent [adk-agent]: tool:denied:delete_user." in adk
    assert "confirmation requested: True" in adk
    assert "withheld by ADAPT-Agent [adk-agent]: firewall, prompt_injection." in adk
    # MAF function middleware: no AgentSession, so the ask is refused.
    maf = out.split("== 4d.")[1].split("== 4e.")[0]
    assert "tool: search      -> ok" in maf
    assert "refused by ADAPT-Agent [maf-tools]: tool:denied:delete_user." in maf
    assert "needs approval [maf-tools]: tool:approval:send_email. (refused)" in maf
    assert "withheld by ADAPT-Agent [maf-tools]: firewall, prompt_injection." in maf
    # Claude's CLI options are derived without the SDK, and never auto-approve.
    assert "'disallowed_tools': ['Bash'], 'tools': ['Read', 'Grep']" in out
    assert "allowed_tools" not in out.replace("disallowed_tools", "")


def test_the_optimizer_strategies_example_reaches_its_stated_results():
    out = example_output("13_optimizer_strategies.py")
    lines = {line.split("  ")[1].strip(): line for line in out.splitlines() if " -> " in line}
    for strategy in ("grid", "random", "coordinate ascent", "evolutionary", "default pipeline"):
        assert "0.00 -> 1.00" in lines[strategy], lines[strategy]
    assert "0.00 -> 0.00" in lines["bootstrap few-shot"]  # nothing to bootstrap from
    assert "0.67 -> 1.00" in lines["few-shot, small model"]
    assert "applied 'MEMORISED ANSWERS'" in out  # without held-out data
    assert "rejected=True" in out
    assert "what was refused : {'triage.prompt': 'MEMORISED ANSWERS'}" in out
    assert "reloaded into a fresh agent -> held-out score 1.00" in out
    assert "High token usage" in out


def test_the_end_to_end_example_tells_a_consistent_story():
    out = example_output("14_end_to_end_support_desk.py")
    assert "config errors            : none" in out
    assert out.count("'low_trust': 'violation'") == 1
    assert "'long_thread': 'violation'" in out
    assert "[withheld: a knowledge-base page failed screening]" in out
    assert "[refused: prompt_injection, custom_pattern]" in out
    assert "[refused: firewall]" in out
    assert "[refused: policy:low_trust]" in out
    # The innocent caller who hit our poisoned page keeps their trust.
    assert "'bob': 0.6" in out and "'mallory': 0.0" in out
    assert "refunds issued      : none" in out
    assert "refunds for a human : ['alice']" in out
    assert "vacuous rules       : none" in out
    assert "3 completed, 1 error" in out
    assert "['Email me at [email] about returns']" in out
    assert "75% of 4 golden answers correct" in out


def test_the_cli_tour_runs_every_command():
    out = example_output("15_cli_tour.py")
    assert "$ adapt-agent validate config.json        (exit 0)" in out
    assert "$ adapt-agent validate bad_config.json        (exit 1)" in out
    assert "Configuration is INVALID (3 error(s))" in out
    assert '"status": "ready"' in out
    assert "installed files: ['.adapt-skill.json', 'SKILL.md', 'references']" in out
    assert "score before: 0.00" in out
    assert "0.00 -> 1.00 on training, 1.00 on held-out, rejected by the gate: False" in out
    assert '"capitals.prompt": "Reply with only the city name."' in out
    assert out.count("(exit 0)") == 8


def test_component_optimisation_reorders_steps_and_reloads_both_settings():
    run = run_example(REPO_ROOT / "examples" / "18_component_optimisation.py")
    assert run.returncode == 0, run.stderr
    assert "{'policy.limit': 500} -> 62.5%" in run.stdout
    assert "Fresh replay on 16 invoices, 12.5% -> 100.0%" in run.stdout
