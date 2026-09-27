"""Headless handlers for top-level CLI subcommands.

These handlers print directly to stdout and return an exit code so they can be
driven by the harness session flow dispatch without any interactive UI.
"""

from __future__ import annotations

import argparse
import json

from koder_agent.harness.cli.completion import render_completion_script
from koder_agent.harness.diagnostics import (
    collect_doctor_report,
    redact_doctor_report,
    render_doctor_text,
)
from koder_agent.harness.review_flow import ReviewArgumentError, review_options, run_review
from koder_agent.harness.upgrade import detect_upgrade_plan, run_upgrade


async def handle_doctor_command(args: argparse.Namespace) -> int:
    """Handle `koder doctor [--json]`."""
    report = await collect_doctor_report()
    if getattr(args, "json_output", False):
        print(json.dumps(redact_doctor_report(report), ensure_ascii=False, indent=2))
        return 0
    print(render_doctor_text(report))
    return 0


async def handle_review_command(args: argparse.Namespace) -> int:
    """Handle `koder review [--base <ref>] [--uncommitted] [#PR]`.

    Exit 0 means clean/no changes, 1 means findings, and 2 means incomplete or
    failed. An error is never a clean review.
    """
    try:
        options = review_options(args)
    except ReviewArgumentError as exc:
        print(f"review: {exc}")
        return 2
    try:
        result = await run_review(**options)
    except Exception as exc:
        print(f"Review failed: {exc}")
        return 2
    print(result.text)
    return result.exit_code


def handle_completion_command(args: argparse.Namespace) -> int:
    """Handle `koder completion <bash|zsh|fish>`."""
    try:
        script = render_completion_script(args.shell)
    except ValueError as exc:
        print(str(exc))
        return 1
    print(script)
    return 0


async def handle_upgrade_command(args: argparse.Namespace) -> int:
    """Handle `koder upgrade [--dry-run]`."""
    plan = detect_upgrade_plan()
    if getattr(args, "dry_run", False):
        print(f"channel: {plan.channel}")
        print(f"command: {' '.join(plan.command)}")
        return 0
    exit_code, message = run_upgrade(plan)
    print(message)
    return exit_code
