"""Monthly spending cap for a Modal workspace (runs locally; uses no Modal compute).

    uv run python scripts/modal_budget.py status
    uv run python scripts/modal_budget.py check --job-hours 3.5   # exit 1 if over the cap
    uv run python scripts/modal_budget.py watch                   # stop our app near the cap

Settings come from the environment or a local, gitignored .env: GROUNDEDQA_MODAL_PROFILE (the
Modal profile to use) and GROUNDEDQA_MODAL_CAP_USD (the cap). The cap is on the workspace's
total metered cost this calendar month, all apps included, since they draw on one balance (the
larger of the billing summary and the summed report). The billing report runs about an hour
behind, so:
- projected = reported cost + our running time since the last reported hour, priced at our
  job's hourly rate;
- other apps' unreported usage is unknown, so launches and the watcher keep `MARGIN_USD` dollars
  below the cap.
The watcher stops only this project's app, never another app.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import UTC, datetime, timedelta

from groundedqa.localenv import load_dotenv, required

APP = "vlm-grounded-chart-qa"
MARGIN_USD = 0.5  # for other apps' usage not yet in the report


def cap_usd() -> float:
    return float(required("GROUNDEDQA_MODAL_CAP_USD", "the workspace's monthly spending cap"))


# One t4_job container: T4 $0.54/h + 2 cores x $0.0473/h + 16 GiB x $0.008/h (modal billing rates,
# read 2026-12-21).
JOB_USD_PER_HOUR = 0.54 + 2 * 0.0473 + 16 * 0.008


def _modal(*args: str) -> str:
    profile = required("GROUNDEDQA_MODAL_PROFILE", "the Modal profile this project runs under")
    env = {**os.environ, "MODAL_PROFILE": profile}
    if args[0] == "billing":
        args = (*args, "--profile", profile)
    out = subprocess.run(
        ["modal", *args], capture_output=True, text=True, env=env, check=False, timeout=180
    )
    if out.returncode != 0:
        raise SystemExit(f"modal {' '.join(args)} failed: {out.stderr.strip()[-500:]}")
    return out.stdout


def reported() -> tuple[float, datetime]:
    """Workspace metered cost this month, and the end of the last hour the report covers."""
    # Hourly reports span at most 7 days: days before that come from the daily report.
    now = datetime.now(UTC)
    month = now.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    hourly_from = max(month, now.replace(hour=0, minute=0, second=0, microsecond=0) - timedelta(6))

    def report(start: datetime, resolution: str) -> list[dict]:
        day = start.strftime("%Y-%m-%d")
        return json.loads(_modal("billing", "report", "--start", day, "-r", resolution, "--json"))

    hourly = report(hourly_from, "h")
    daily = [
        r
        for r in report(month, "d")
        if datetime.fromisoformat(r["interval_start"]).replace(tzinfo=UTC) < hourly_from
    ]
    total = sum(float(r["cost"]) for r in hourly + daily)
    # The monthly summary is what credits are charged against and is sometimes ahead of the
    # report; take the larger of the two.
    summary = json.loads(_modal("billing", "summary", "--json"))
    total = max(total, float(summary["metered_cost"]))
    if not hourly:
        return total, hourly_from
    last = max(datetime.fromisoformat(r["interval_start"]) for r in hourly)
    return total, last.replace(tzinfo=UTC) + timedelta(hours=1)


def our_containers() -> list[dict]:
    rows = json.loads(_modal("container", "list", "--json"))
    return [c for c in rows if c.get("app_name") == APP]


def projected() -> dict:
    cost, covered_until = reported()
    now = datetime.now(UTC)
    unreported = 0.0
    for c in our_containers():
        start = datetime.fromisoformat(c["start_time"]).astimezone(UTC)
        hours = (now - max(start, covered_until)).total_seconds() / 3600
        unreported += max(hours, 0) * JOB_USD_PER_HOUR
    return {
        "reported_usd": round(cost, 2),
        "reported_until_utc": covered_until.isoformat(timespec="minutes"),
        "ours_unreported_usd": round(unreported, 2),
        "projected_usd": round(cost + unreported, 2),
        "cap_usd": cap_usd(),
        "margin_usd": MARGIN_USD,
    }


def stop_our_apps() -> None:
    apps = json.loads(_modal("app", "list", "--json"))
    for a in apps:
        if a["description"] == APP and a["state"] != "stopped" and a.get("stopped_at") is None:
            print(f"STOPPING {a['app_id']} ({APP})", flush=True)
            _modal("app", "stop", a["app_id"], "--yes")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status")
    c = sub.add_parser("check")
    c.add_argument("--job-hours", type=float, required=True)
    w = sub.add_parser("watch")
    w.add_argument("--every-min", type=float, default=10)
    args = ap.parse_args()
    load_dotenv()
    cap = cap_usd()

    if args.cmd == "status":
        print(json.dumps(projected(), indent=2))
    elif args.cmd == "check":
        p = projected()
        job = args.job_hours * JOB_USD_PER_HOUR
        after = p["projected_usd"] + job
        print(json.dumps({**p, "job_usd": round(job, 2), "after_job_usd": round(after, 2)}))
        if after > cap - MARGIN_USD:
            print(
                f"BUDGET: launch refused: ${after:.2f} projected after this job, "
                f"cap ${cap:.2f} minus ${MARGIN_USD:.2f} margin",
                file=sys.stderr,
            )
            sys.exit(1)
    else:  # watch: until none of our containers are left
        while True:
            p = projected()
            print(datetime.now().strftime("%H:%M"), json.dumps(p), flush=True)
            if p["projected_usd"] >= cap - MARGIN_USD:
                print("BUDGET: cap reached, stopping our app", file=sys.stderr, flush=True)
                stop_our_apps()
                sys.exit(2)
            if not our_containers():
                print("no containers of ours left; watcher exits", flush=True)
                return
            time.sleep(args.every_min * 60)


if __name__ == "__main__":
    main()
