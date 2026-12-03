import pytest

from legallens.agent import run_triage_agent
from legallens.classifier import predict_category, train_and_evaluate


def test_routine_clause_logs_without_escalation():
    res = run_triage_agent(
        clause_summary="Standard notice period of 30 days.",
        requires_escalation=False,
        human_approved=False,
        max_steps=3,
    )
    assert res.status == "completed"
    assert res.steps_used == 1
    assert res.action_taken == "logged_routine_review"


def test_agent_requires_human_approval_before_escalation():
    blocked = run_triage_agent(
        clause_summary="Data breach outside 72h window",
        requires_escalation=True,
        human_approved=False,
        max_steps=4,
    )
    assert blocked.status == "awaiting_human_approval"
    assert blocked.action_taken is None

    approved = run_triage_agent(
        clause_summary="Data breach outside 72h window",
        requires_escalation=True,
        human_approved=True,
        max_steps=4,
    )
    assert approved.status == "escalated"
    assert approved.action_taken == "dispatched_compliance_escalation"


def test_agent_respects_max_steps_and_rejects_invalid_cap():
    capped = run_triage_agent(
        clause_summary="High-risk termination term",
        requires_escalation=True,
        human_approved=True,
        max_steps=2,
    )
    assert capped.status == "step_limit_reached"
    assert capped.action_taken is None

    with pytest.raises(ValueError, match="max_steps"):
        run_triage_agent("Clause text", requires_escalation=False, human_approved=False, max_steps=0)


@pytest.mark.parametrize(
    "query_text,expected_label",
    [
        ("notice period in contract", "employment"),
        ("data privacy breach rules", "privacy"),
    ],
)
def test_classifier_trains_evaluates_and_predicts_offline(query_text: str, expected_label: str):
    train_x = [
        "termination notice period severance contract",
        "employee probation dismissal notice",
        "personal data encryption privacy breach",
        "user consent privacy policy records",
    ]
    train_y = ["employment", "employment", "privacy", "privacy"]
    test_x = ["notice period in contract", "data privacy breach rules"]
    test_y = ["employment", "privacy"]

    model, acc = train_and_evaluate(train_x, train_y, test_x, test_y)
    assert acc >= 0.5
    assert predict_category(model, query_text) == expected_label


def test_classifier_rejects_invalid_inputs():
    with pytest.raises(ValueError, match="train_texts"):
        train_and_evaluate([], [], ["sample"], ["privacy"])

    with pytest.raises(ValueError, match="at least 2 distinct classes"):
        train_and_evaluate(["contract notice"], ["employment"], ["contract notice"], ["employment"])

    model, _ = train_and_evaluate(
        ["contract notice", "data privacy policy"],
        ["employment", "privacy"],
        ["contract notice", "data privacy policy"],
        ["employment", "privacy"],
    )
    with pytest.raises(ValueError, match="text cannot be empty"):
        predict_category(model, "   ")