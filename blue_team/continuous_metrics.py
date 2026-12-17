"""Service and training progress measured on a common monotonic clock."""

import json
import time
from collections import defaultdict

import numpy as np


def summarize(path, windows, config):
    groups = defaultdict(list)
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            groups["all"].append(row)
            groups[row["phase"]].append(row)

    def stats(rows):
        ok = sorted((r for r in rows if "error" not in r), key=lambda r: r["end_s"])
        latency = [1000 * (r["end_s"] - r["arrival_s"]) for r in ok]
        gaps = np.diff([r["end_s"] for r in ok])
        span = max(r["end_s"] for r in rows) - min(r["arrival_s"] for r in rows)
        return dict(
            submitted=len(rows),
            completed=len(ok),
            errors=len(rows) - len(ok),
            unique_requests=len({r["request_id"] for r in rows}),
            wall_s=span,
            rows_s=len(ok) / span if span else None,
            max_success_gap_s=float(max(gaps, default=0)) if ok else None,
            **{f"p{n}_ms": float(np.percentile(latency, n)) if ok else None for n in (50, 95, 99)},
        )

    service = {name: stats(rows) for name, rows in groups.items()}
    applied = [
        step["time_s"] for window in windows for step in window.get("steps", []) if step["updated"]
    ]
    start = min((w["start_s"] for w in windows if "start_s" in w), default=None)
    end = next(
        (w["training_end_s"] for w in reversed(windows) if "training_end_s" in w), time.monotonic()
    )
    gaps = np.diff([start, *applied, end]) if start is not None else []
    mixed = [
        r
        for r in groups["all"]
        if r["phase"].startswith(("opd_", "canary_")) or r["phase"] == "candidate_validation"
    ]
    baseline = service.get("inference_baseline")
    checks = {}
    if mixed and baseline and baseline["completed"]:
        mixed_stats = stats(mixed)
        checks = dict(
            duration=mixed_stats["wall_s"] >= 1800,
            two_publications=sum("published" in w for w in windows) >= 2,
            request_integrity=mixed_stats["submitted"]
            == mixed_stats["completed"]
            == mixed_stats["unique_requests"],
            latency_p95=mixed_stats["completed"] > 0
            and mixed_stats["p95_ms"] <= 1.5 * baseline["p95_ms"],
            latency_p99=mixed_stats["completed"] > 0 and mixed_stats["p99_ms"] <= 2 * baseline["p99_ms"],
            response_gap=mixed_stats["completed"] > 1
            and mixed_stats["max_success_gap_s"] <= config["max_gap_s"],
            training_progress=bool(applied) and float(max(gaps)) <= 60,
        )
        service["training_and_rollout"] = mixed_stats
    return dict(
        acceptance=checks,
        meets_workload_targets=bool(checks) and all(checks.values()),
        service=service,
        successful_steps=len(applied),
        max_training_gap_s=float(max(gaps)) if len(gaps) else None,
        steps_per_minute=len(applied) * 60 / (end - start)
        if start is not None and end > start
        else None,
        publications=sum("published" in w for w in windows),
        deadline_s=config["deadline"],
        offered_rows_s=config["rate"],
    )
