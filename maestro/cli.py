"""CLI entry point for Maestro."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from maestro.models import AgentConfig, RiskLevel
from maestro.llm.client import LLMClient
from maestro.conductor.graph import Conductor
from maestro.approval.gate import ApprovalGate
from maestro.observability.events import EventBus, ConsoleObserver, MetricsCollector


def main():
    parser = argparse.ArgumentParser(description="Maestro - LLM orchestrator")
    parser.add_argument("goal", nargs="?", help="The goal to accomplish")
    parser.add_argument("--model", default="anthropic/claude-sonnet-4-20250514")
    parser.add_argument(
        "--planning-model", default=None, help="Model for task decomposition"
    )
    parser.add_argument("--base-url", default=None, help="LiteLLM proxy URL")
    parser.add_argument("--log-dir", default=".maestro", help="Directory for logs")
    parser.add_argument(
        "--auto-approve", action="store_true", help="Auto-approve all tasks"
    )
    args = parser.parse_args()

    if not args.goal:
        args.goal = input("Goal: ").strip()
        if not args.goal:
            print("No goal provided.", file=sys.stderr)
            sys.exit(1)

    log_dir = Path(args.log_dir)
    log_dir.mkdir(exist_ok=True)

    bus = EventBus(log_path=log_dir / "events.jsonl")
    observer = ConsoleObserver()
    metrics = MetricsCollector()
    bus.on_all(observer)
    bus.on_all(metrics)

    auto_levels = set(RiskLevel) if args.auto_approve else {RiskLevel.LOW}
    gate = ApprovalGate(bus, auto_approve_levels=auto_levels)

    llm = LLMClient(
        base_url=args.base_url,
        default_model=args.model,
    )

    conductor = Conductor(
        llm=llm,
        event_bus=bus,
        approval_gate=gate,
        planning_model=args.planning_model,
    )

    conductor.register_agent(
        AgentConfig(
            name="researcher",
            role="research",
            system_prompt="You research topics thoroughly and provide detailed findings.",
            model=args.model,
        )
    )
    conductor.register_agent(
        AgentConfig(
            name="coder",
            role="coding",
            system_prompt="You write clean, production-quality code.",
            model=args.model,
        )
    )
    conductor.register_agent(
        AgentConfig(
            name="reviewer",
            role="review",
            system_prompt="You review work for correctness, quality, and completeness.",
            model=args.model,
        )
    )

    result = conductor.run(args.goal)

    metrics.print_summary()
    bus.close()


if __name__ == "__main__":
    main()
