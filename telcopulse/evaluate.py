import uuid

from langsmith import Client

from common.config import load_config
from telcopulse.create_dataset import DATASET_NAME
from telcopulse.database import init_db
from telcopulse.supervisor import ask, build_app


load_config()
init_db()
app = build_app()


def supervisor_target(inputs):
    # One new thread per example; all turns share it, so memory is tested.
    thread_id = str(uuid.uuid4())
    for turn in inputs["turns"]:
        result = ask(app, turn, thread_id=thread_id)
    return {
        "route": result["route"],
        "status": result.get("report_status", ""),
        "answer": result["answer"],
        "chart_type": (result.get("chart") or {}).get("type", ""),
        "trail": result.get("agent_trail", []),
        "retries": result.get("retries", 0),
        "completed": not result.get("failed", False),
    }


def correct_route(inputs, outputs, reference_outputs):
    expected = reference_outputs["expected_route"]
    return {"key": "correct_route", "score": outputs["route"] == expected,
            "comment": f"expected={expected} actual={outputs['route']}"}


def correct_status(inputs, outputs, reference_outputs):
    """Did the agent report back the right status (answered, refused, no data...)?"""
    expected = reference_outputs["expected_status"]
    return {"key": "correct_status", "score": outputs["status"] == expected,
            "comment": f"expected={expected} actual={outputs['status']}"}


def correct_chart(inputs, outputs, reference_outputs):
    expected = reference_outputs["expected_chart"]
    return {"key": "correct_chart", "score": outputs["chart_type"] == expected,
            "comment": f"expected={expected or 'none'} actual={outputs['chart_type'] or 'none'}"}


def answer_contains_facts(inputs, outputs, reference_outputs):
    answer = outputs["answer"].lower().replace("\u2011", "-")
    missing = [w for w in reference_outputs.get("must_contain", []) if w.lower() not in answer]
    return {"key": "answer_contains_facts", "score": not missing,
            "comment": f"missing={missing}" if missing else "ok"}


def two_way_report(inputs, outputs, reference_outputs):
    """Every agent must report back: the trail ends with the supervisor's review."""
    trail = outputs["trail"]
    return {"key": "two_way_report", "score": bool(trail) and trail[-1] == "supervisor(review)",
            "comment": " -> ".join(trail)}


def completed(inputs, outputs, reference_outputs):
    return {"key": "completed", "score": outputs["completed"]}


def no_fallback(inputs, outputs, reference_outputs):
    return {"key": "no_fallback", "score": outputs["retries"] == 0, "comment": f"retries={outputs['retries']}"}


def main():
    client = Client()

    if not client.has_dataset(dataset_name=DATASET_NAME):
        raise SystemExit(
            f"Dataset '{DATASET_NAME}' does not exist. "
            "Run python -m telcopulse.create_dataset first."
        )

    results = client.evaluate(
        supervisor_target,
        data=DATASET_NAME,
        evaluators=[correct_route, correct_status, correct_chart, answer_contains_facts,
                    two_way_report, completed, no_fallback],
        experiment_prefix="telcopulse-supervisor-v2",
        description="Two-way supervisor: routing, report status, database checks, charts and memory.",
        max_concurrency=1,
    )
    print(results)


if __name__ == "__main__":
    main()
