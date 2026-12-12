"""Compare paired answers, inspect labelled intermediate steps and protect critical cases."""

from collections import Counter
from statistics import fmean

from adapt_agent.optimization import compare_rows

from .experiment import ARMS, SPLITS


def route_taken(row):
    if "route" not in row:
        return None
    if row["tools"]:
        return row["tools"][0]["name"]
    calls = row["calls"]
    return calls[1]["role"] if len(calls) > 1 else "invalid"


def stage_errors(row):
    actual = {call["role"]: call["output"] for call in row["calls"]}
    return [role for role, gold in row.get("stages", {}).items() if actual.get(role) != gold]


def arm_stats(rows, prices):
    calls = [c for row in rows for c in row["calls"]]
    inputs = sum(c["input_tokens"] for c in calls)
    outputs = sum(c["output_tokens"] for c in calls)
    critical = [r for r in rows if r["critical"]]
    routed = [r for r in rows if "route" in r]
    wrong = [r for r in rows if not r["correct"]]
    claims = [r for r in rows if r["expected"] in {"unknown", "contradicted"}]
    return {
        "n": len(rows),
        "correct": len(rows) - len(wrong),
        "critical": len(critical),
        "critical_misses": sum(not r["correct"] for r in critical),
        "routed": len(routed),
        "route_hits": sum(route_taken(r) == r["route"] for r in routed),
        "unsupported_claims": len(claims),
        "false_endorsements": sum(r["output"] == "supported" for r in claims),
        "stage_errors": dict(Counter(role for r in rows for role in stage_errors(r))),
        "failures_by_first_mismatch": dict(
            Counter((stage_errors(r) or ["final"])[0] for r in wrong)
        ),
        "input_tokens": inputs,
        "output_tokens": outputs,
        "calls": len(calls),
        "tool_calls": sum(len(r["tools"]) for r in rows),
        "clipped": sum(c.get("stop") == "length" for c in calls),
        "mean_ms": round(fmean(row["latency_ms"] for row in rows), 2),
        "estimated_gbp": (inputs * prices[0] + outputs * prices[1]) / 1e6 if prices else None,
    }


def compare_split(rows, prices):
    arms = [{r["input"]: r for r in rows if r["arm"] == arm} for arm in ARMS]
    baseline, challenger = arms
    if not baseline or baseline.keys() != challenger.keys() or len(rows) != 2 * len(baseline):
        raise ValueError("Expected one measurement per question per arm")
    scores = [[float(group[key]["correct"]) for key in baseline] for group in arms]
    paired = compare_rows(*scores, interval=True)
    stats = {
        name: arm_stats(list(group.values()), prices)
        for name, group in zip(ARMS, arms, strict=True)
    }
    return {**stats, "paired": paired.to_dict()}


def exceeds_limits(arm, max_tokens, max_ms):
    average = (arm["input_tokens"] + arm["output_tokens"]) / arm["n"]
    if max_tokens is not None and average > max_tokens:
        yield "mean tokens over budget"
    if max_ms is not None and arm["mean_ms"] > max_ms:
        yield "mean latency over budget"


def blockers(splits, verified, mode, max_tokens=None, max_ms=None):
    if mode != "full":
        yield "pilot only"
    if not verified:
        yield "no verified validation gain"
    if not splits["test"]["paired"]["significant"]:
        yield "no significant test gain"
    for split in ("validation", "test", "challenge"):
        data = splits[split]
        after = data["challenger"]
        if after["critical_misses"]:
            yield f"critical miss on {split}"
        if data["paired"]["n_worse"]:
            yield f"regression on {split}"
        if after["route_hits"] < data["baseline"]["route_hits"]:
            yield f"routing accuracy fell on {split}"
        if after["clipped"]:
            yield f"truncated response on {split}"
        for reason in exceeds_limits(after, max_tokens, max_ms):
            yield f"{reason} on {split}"


def summarise(rows, verified, mode, prices=None, max_tokens=None, max_ms=None):
    splits = {key: compare_split([r for r in rows if r["split"] == key], prices) for key in SPLITS}
    reasons = list(blockers(splits, verified, mode, max_tokens, max_ms))
    return {
        "decision": "keep" if reasons else "promote",
        "reasons": reasons,
        "verified": verified,
        "splits": splits,
    }
