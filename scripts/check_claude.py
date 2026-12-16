#!/usr/bin/env python3
"""
Is Claude ready to use, and what has it cost this month?

    python scripts/check_claude.py           # settings and spend; sends nothing
    python scripts/check_claude.py --send    # also one tiny test request (well under 1 cent)

The test request contains no document text. No key or token is ever printed.
"""

import argparse
import importlib.util
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils.claude_client import ClaudeClient, ClaudeError
from utils.claude_usage import month_start


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("--send", action="store_true", help="send one tiny test request")
    args = parser.parse_args()

    client = ClaudeClient()
    print(f"switched on:  {'yes' if client.enabled else 'no (URS_CLAUDE_ENABLED is not true)'}")
    print(f"model:        {client.model} (effort {client.effort})")
    installed = importlib.util.find_spec("anthropic") is not None
    print(f"package:      {'installed' if installed else 'NOT installed'}")
    print(f"API key set:  {'yes' if os.getenv('ANTHROPIC_API_KEY') else 'no'}")
    print(f"budget:       ${client.monthly_budget_usd:.2f} a month")

    try:
        print(f"spent:        ${client.spent_this_month():.4f} this month")
        for row in client.usage.by_purpose_since(month_start()):
            print(f"  {row['purpose']}: {row['requests']} requests, ${row['cost_usd']:.4f}")
    except Exception as exc:  # noqa: BLE001 - say what is wrong and stop
        print(f"spent:        unknown ({type(exc).__name__}). "
              "Run scripts/migrate_jobs_schema.py and check the database.")
        return 1

    if args.send:
        try:
            reply = client.ask("connection-test", system="You are a connection test.",
                               prompt="Reply with the single word OK.", max_tokens=1000)
        except ClaudeError as exc:
            print(f"test:         FAILED - {exc}")
            return 1
        print(f"test:         {reply.model} answered, ${reply.cost_usd:.6f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
