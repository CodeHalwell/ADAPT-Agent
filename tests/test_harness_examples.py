"""Examples 24 to 35 show what they say they show.

``test_examples_run.py`` runs every numbered example and checks that it exits
cleanly. These tests check the outcome each harness example exists to
demonstrate, which a clean exit does not prove.
"""

import asyncio
import importlib.util
import sys

import pytest

from tests.dotfetch_support import dotfetch_available
from tests.mcp_support import mcp_available
from tests.monty_support import monty_available
from tests.test_examples_run import REPO_ROOT, example_output


def section(output: str, number: int) -> str:
    """The part of an example's output under its ``== number.`` heading."""
    return output.split(f"== {number}. ")[1].split("\n\n")[0]


def test_typed_answers_are_corrected_or_withheld():
    out = example_output("24_harness_typed_answers.py")
    corrected = section(out, 1)
    assert "arguments the model may set: ['chemical']" in corrected
    assert "system prompt ends: The chemist asking is Priya." in corrected
    assert "there is room for 800 g more of sodium chloride" in corrected
    assert "OrderForm(chemical='sodium chloride', grams=800.0" in corrected
    assert "stopped: invalid_output, data: None" in section(out, 2)
    assert "json_subset: 1.00" in section(out, 3)


def test_the_chat_session_streams_persists_forks_and_remembers():
    out = example_output("25_harness_chat_session.py")
    first = section(out, 1)
    refused = first.index("[open_solvent_store refused]")
    signed_in = first.index("[sign_in started]")
    assert refused < signed_in < first.index("[open_solvent_store started]")
    assert "opened with 12 messages, state {'signed_in': True}" in section(out, 2)
    assert "messages: 14 in the original, 16 in the fork" in section(out, 3)
    notes = section(out, 4)
    assert "priya recalls: ['Uses acetone for cleaning glassware.']" in notes
    assert "tom recalls: []" in notes


def test_email_is_held_back_only_once_the_run_is_tainted():
    out = example_output("26_harness_hooks_and_taint.py")
    verdicts = section(out, 1).split("verdicts:\n")[1].splitlines()[:4]
    assert [line.split() for line in verdicts] == [
        ["send_email", "allow"],
        ["fetch_page", "allow"],
        ["send_email", "block"],
        ["send_email", "allow"],
    ]
    assert "approval asked for archive@papers.example: no" in out
    assert "sent to: ['priya@lab.example', 'priya@lab.example']" in out
    assert "tainted: True, by ('fetch_page',)" in out
    assert "the model read: Contact the author on [phone number]" in section(out, 2)


def test_long_runs_are_summarised_budgeted_and_retried():
    out = example_output("27_harness_long_runs.py")
    assert "messages sent with each call: [1, 3, 5, 1, 3]" in section(out, 1)
    budget = section(out, 2)
    assert "stopped: budget after 2 model calls" in budget
    assert "Tool call 'read_log' was not run" in budget
    fallback = section(out, 3)
    assert "tries: 4 on main, 1 on spare" in fallback
    assert "answered by: spare (1 fallback call)" in fallback


def test_the_lead_loads_a_skill_and_pays_for_its_specialists():
    out = example_output("28_harness_sub_agents_and_skills.py")
    assert "in the system prompt: - solvent-changes:" in section(out, 1)
    assert "the instructions, once loaded: True" in section(out, 1)
    assert "Suspected carcinogen; highly flammable." in section(out, 2)
    assert "7 model calls, 2,240 tokens in all" in section(out, 3)


def test_mcp_tools_are_screened_denied_and_untrusted():
    out = example_output("29_harness_mcp_tools.py")
    if not mcp_available():
        assert out.startswith("skipped: ")
        return
    offered = "['mcp__registry__molar_mass', 'mcp__registry__delete_compound']"
    assert f"tools offered: {offered}" in out
    verdicts = [line.split() for line in out.splitlines() if line.startswith("  ")]
    assert ["description", "mcp__registry__sync", "block"] in verdicts
    assert ["call", "mcp__registry__delete_compound", "block"] in verdicts
    assert ["result", "mcp__registry__molar_mass", "allow"] in verdicts
    assert "tainted by: ('mcp__registry__molar_mass',)" in out


def test_the_lab_assistant_puts_the_pieces_together():
    out = example_output("30_harness_lab_assistant.py")
    assert "refused: ['order_chemical']" in out
    assert "[blocked: prompt_injection]" in out
    assert "refused: ['dispose_of_stock']" in out
    assert "orders placed: ['5 litres of acetone']" in out
    assert "conversations kept: ['priya']" in out
    assert "model calls traced: 6" in out
    assert "runs logged: 3" in out
    assert "would call order_chemical {'name': 'acetone', 'litres': 5} (approval)" in out
    assert out.count("  orders placed: []") == 1
    assert "evaluation: {'contains': 1.0, 'tool_called': 1.0}" in out


def test_easy_requests_cost_less_and_an_outage_changes_nothing():
    out = example_output("31_harness_fast_and_slow.py")
    assert "small says: We open at 9.  [$0.000456]" in section(out, 1)
    assert "route: default, confidence 0.55 (low confidence)" in section(out, 1)
    assert "escalate: default (tool calls kept failing)" in section(out, 2)
    assert "ask write_off_fine: 92% likely (ask:hard_to_undo)" in section(out, 3)
    assert "route: default (error: ConnectionError)" in section(out, 4)
    assert "large says: We open at 9." in section(out, 4)
    assert "score: 1.00 -> 1.00" in section(out, 5)
    assert "cost per run: $0.004506 -> $0.002481" in section(out, 5)
    assert "kept: {'desk.router.min_confidence': 0.6}" in section(out, 5)


def test_dotfetch_offers_a_few_tools_the_gate_denies_one_and_the_limit_is_tuned():
    out = example_output("32_harness_dotfetch.py")
    assert out.isascii()
    if not dotfetch_available():
        assert out.startswith("skipped: ")
        return
    chosen = section(out, 1)
    assert "tools in the registry: 60" in chosen
    first, second = chosen.split("Export every invoice\n")
    assert first.count(" dotfetch__") == second.count(" dotfetch__") == 4
    assert "dotfetch__shop__find_order" in first
    assert "dotfetch__money__export_invoice" in second
    verdicts = [line.split() for line in section(out, 2).splitlines() if line.startswith("  ")]
    assert verdicts == [
        ["call", "dotfetch__shop__find_order", "allow"],
        ["result", "dotfetch__shop__find_order", "allow"],
        ["call", "dotfetch__shop__delete_order", "block"],
    ]
    assert "kept: {'backoffice.dotfetch.limit': 2}" in out
    assert "tools_offered: 0.41 -> 0.87" in out


def test_the_code_interpreter_makes_many_calls_and_the_gate_checks_each():
    out = example_output("35_harness_code_interpreter.py")
    assert out.isascii()
    if not monty_available():
        assert out.startswith("skipped: ")
        return
    assert "| 2 expired: R-000, R-025" in section(out, 1)
    assert "turns: 2, calls: 50 to bottle" in section(out, 1)
    checked = section(out, 2)
    assert "| ordered 40 g for R-000" in checked and "ordered 215 g" not in checked
    assert [line.split() for line in checked.splitlines()[-4:]] == [
        ["reorder", "allow"],
        ["dispose", "block"],
        ["reorder", "block"],
        ["dispose", "block"],
    ]
    assert "PermissionError" in section(out, 3) and "restarted" in section(out, 3)


@pytest.fixture
def lab_assistant(monkeypatch):
    """Example 30 as a module, for the terminal chat its plain run does not reach."""
    path = REPO_ROOT / "examples" / "30_harness_lab_assistant.py"
    spec = importlib.util.spec_from_file_location("lab_assistant_example", path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module


def test_the_lab_assistant_chats_at_the_terminal(lab_assistant, monkeypatch, capsys):
    typed = iter(["Please order some acetone.", "n", "y", ""])
    monkeypatch.setattr("builtins.input", lambda prompt: next(typed))
    asyncio.run(lab_assistant.live_chat(lab_assistant.scripted_model()))
    out = capsys.readouterr().out
    assert "[order_chemical {'name': 'acetone', 'litres': 25}]" not in out
    assert "[order_chemical {'name': 'acetone', 'litres': 5}]" in out


def test_a_leaky_reward_is_found_and_the_runs_are_scored():
    out = example_output("33_harness_rewards.py")
    assert "6 problems, such as: only_says_so on 'broken' scored 1, not 0" in out
    assert "every script scored as it should" in out
    assert "3 task(s), 24 run(s): 50% solved" in out
    assert "Always solved, 1 task(s): 'lost'" in out
    assert "Never solved, 1 task(s): 'new card'" in out
    assert "2 model calls in one sequence" in out


def test_the_tinker_example_spends_nothing_unless_it_is_told_to():
    out = example_output("34_harness_train_on_tinker.py")
    assert "192 tasks to train on, 48 kept back." in out
    assert "The reward scored every honest run 1 and every cheat 0." in out
    assert "with a Tinker account: --estimate" in out
