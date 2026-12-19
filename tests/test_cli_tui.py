import json

from adapt_agent.cli import main


def test_tui_preserves_unverified_verdict_and_reads_lab_trials(tmp_path, capsys):
    path = tmp_path / "search.json"
    path.write_text(
        json.dumps(
            {
                "improved": True,
                "significant": True,
                "verified": False,
                "significance_basis": "training",
                "baseline_score": 0.0,
                "best_score": 1.0,
                "best_config": {"prompt": "Answer briefly.\x1b[2J"},
                "trials": [
                    {"strategy": "grid", "score": 1.0, "accepted": True},
                    {"strategy": "grid", "score": 0.0, "complete": False},
                ],
            }
        ),
        encoding="utf-8",
    )

    assert main(["tui", str(path), "--plain"]) == 0
    output = capsys.readouterr().out
    assert "Unverified" in output
    assert "0.0000 -> 1.0000" in output
    assert "Unavailable -> Unavailable" in output
    assert "1. grid  |  Score 1.0000  |  Accepted" in output
    assert "2. grid  |  Incomplete" in output
    assert "\\u001b" in output
    assert "\x1b" not in output


def test_tui_reads_latest_checkpoint_session_with_truncated_tail(tmp_path, capsys):
    path = tmp_path / "trials.jsonl"
    header = {"type": "header", "schema_version": 1, "strategy": "grid"}
    records = [
        header,
        {"type": "trial", "strategy": "grid", "score": 1.0, "accepted": True},
        header,
        {"type": "evaluation", "report": {"ignored": True}},
        {"type": "trial", "strategy": "grid", "score": 0.0, "error": "setter failed"},
    ]
    path.write_text(
        "".join(json.dumps(record) + "\n" for record in records) + '{"type":', encoding="utf-8"
    )

    assert main(["tui", "--checkpoint", str(path), "--plain"]) == 0
    output = capsys.readouterr().out
    assert "2 (latest)" in output
    assert "Trials recorded     1" in output
    assert "1. Failed" in output
    assert "Unreadable records  1" in output
    assert "Run verdict unavailable" in output
    assert "Score 0.0000" not in output and "Score 1.0000" not in output


def test_tui_does_not_report_unmeasured_baseline_as_zero(tmp_path, capsys):
    path = tmp_path / "result.json"
    path.write_text(
        json.dumps(
            {
                "status": "interrupted",
                "baseline_rows": 0,
                "baseline_score": 0.0,
                "best_score": 0.0,
                "best_config": {},
            }
        ),
        encoding="utf-8",
    )

    assert main(["tui", str(path), "--plain"]) == 0
    output = capsys.readouterr().out
    assert "Training scores     Unavailable -> Unavailable" in output
    assert "Verification        Unavailable" in output


def test_tui_reports_malformed_result(tmp_path, capsys):
    path = tmp_path / "result.json"
    path.write_text("{", encoding="utf-8")

    assert main(["tui", str(path), "--plain"]) == 1
    assert "Invalid result JSON" in capsys.readouterr().out
