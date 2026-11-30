from typing import Annotated, Any, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class TelcoPulseState(TypedDict, total=False):
    # Conversation memory: kept between requests of the same thread.
    messages: Annotated[list[BaseMessage], add_messages]
    # Data memory: the last SQL rows or the last chart, so a follow-up like
    # "show that as a bar chart" or "make it a pie chart" can reuse them.
    last_data: dict[str, Any] | None

    # One request (reset by the supervisor when a new question arrives)
    route: str              # first agent chosen by the supervisor
    next_step: str          # the supervisor's decision: an agent name or "end"
    answer: str
    chart: dict[str, Any] | None
    sources: list[str]
    agent_trail: list[str]
    retries: int
    failed: bool
    elapsed_ms: float

    # Two-way communication: an agent reports back, the supervisor reviews
    awaiting_review: bool   # True when an agent has just reported back
    last_agent: str
    report_status: str      # ok, no_data, not_found, refused, needs_data, db_error, error
    partial_answers: list[str]
    checks: list[str]       # what the supervisor and the agents checked
    visited: list[str]
    agent_calls: int
    then_chart: bool        # the supervisor wants the SQL rows sent to the chart agent
    data_rows: list[dict[str, Any]]
