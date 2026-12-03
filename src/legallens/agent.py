from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class AgentStepResult:
    status: str
    steps_used: int
    action_taken: str | None
    message: str


def run_triage_agent(
    clause_summary: str,
    requires_escalation: bool,
    human_approved: bool,
    max_steps: int = 3,
) -> AgentStepResult:
    """Run a bounded triage workflow with step caps and human-in-the-loop approval."""
    if max_steps < 1:
        raise ValueError("max_steps must be at least 1.")

    steps_used = 1
    if not requires_escalation:
        return AgentStepResult(
            status="completed",
            steps_used=steps_used,
            action_taken="logged_routine_review",
            message=f"Routine clause logged: {clause_summary[:80]}",
        )

    steps_used += 1
    if steps_used > max_steps:
        return AgentStepResult(
            status="step_limit_reached",
            steps_used=max_steps,
            action_taken=None,
            message="Stopped before escalation because step limit was reached.",
        )

    if not human_approved:
        return AgentStepResult(
            status="awaiting_human_approval",
            steps_used=steps_used,
            action_taken=None,
            message="Escalation drafted; human approval is required before sending.",
        )

    steps_used += 1
    if steps_used > max_steps:
        return AgentStepResult(
            status="step_limit_reached",
            steps_used=max_steps,
            action_taken=None,
            message="Stopped before final dispatch due to max_steps cap.",
        )

    return AgentStepResult(
        status="escalated",
        steps_used=steps_used,
        action_taken="dispatched_compliance_escalation",
        message="Approved and dispatched compliance escalation.",
    )