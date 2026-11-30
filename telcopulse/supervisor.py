"""TelcoPulse supervisor: two-way communication with the agents.

    START -> supervisor -> agent -> supervisor -> (next agent or END)

1. The supervisor sends the request to an agent (routing).
2. The agent does the work and REPORTS BACK with a status
   (ok, no_data, not_found, refused, needs_data, db_error).
3. The supervisor reviews the report: it checks SQL answers against the
   database rows, sends SQL rows on to the chart agent, or asks for data
   when the chart agent has none. Then it decides the next step or ends.
"""

import re
import sys
import time

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langsmith import traceable
from langsmith.run_helpers import get_current_run_tree

from common.config import load_config
from telcopulse import agents
from telcopulse.database import get_backend, init_db
from telcopulse.state import TelcoPulseState


MAX_RETRIES = 2
MAX_AGENT_CALLS = 3  # safety limit for one request
ROUTES = {
    "sql": "questions requiring fictional subscriber, subscription, service, renewal, engagement, complaint, country, or churn-risk database records",
    "research": "requests for current public information or reports about telecom, mobile VAS, retention, mobile gaming, or multilingual engagement",
    "chart": "requests to create a bar, line, or pie chart, including charts of numbers in the message or of the previous result",
    "rag": "questions about internal fictional retention policy, VAS catalog, SMS compliance, customer support rules, or approved offers",
    "conversation": "greetings, capability questions, follow-up conversation, or drafting English or Arabic customer messages",
}
CHART_WORDS = ("chart", "graph", "plot", "visualize", "visualise")
DATA_WORDS = ("subscriber", "subscription", "service", "churn", "country", "renewal", "complaint")


def has_word(text, word):
    # \b = word boundary. Long words only need a boundary at the start so that
    # "subscriber" also matches "subscribers". Short words like "hi" need a
    # boundary at both ends, otherwise they match inside "sushi" or "highest".
    pattern = rf"\b{re.escape(word)}"
    if len(word) <= 3:
        pattern += r"\b"
    return re.search(pattern, text) is not None


def wants_database_chart(lowered):
    """A chart about database data with no numbers in the message.

    Example: "Chart the number of subscribers per country" -> sql, then chart.
    """
    asks_chart = any(has_word(lowered, word) for word in CHART_WORDS)
    has_numbers = re.search(r"\d", lowered) is not None
    about_data = any(has_word(lowered, word) for word in DATA_WORDS)
    refers_to_memory = agents.REFERENCE_WORDS.search(lowered) is not None
    return asks_chart and about_data and not has_numbers and not refers_to_memory


def choose_route(question):
    lowered = question.lower()
    if wants_database_chart(lowered):
        return "sql", True

    # Cheap keyword rules first. The order matters: the first match wins.
    keyword_routes = [
        ("chart", CHART_WORDS),
        ("research", ("research", "latest", "web search", "market trend")),
        ("rag", ("policy", "allowed", "permitted", "compliance", "rule", "approved offer",
                 "approval", "price", "catalog", "playbook")),
        ("sql", ("subscriber", "subscription", "churn risk", "failed renewal", "engagement score")),
        ("conversation", ("draft", "remember", "recall", "hello", "hi", "thank")),
    ]
    choice = next(
        (route for route, words in keyword_routes if any(has_word(lowered, word) for word in words)),
        "",
    )
    if not choice:
        # Only if no keyword matches, ask the model.
        options = "\n".join(f"{name}: {description}" for name, description in ROUTES.items())
        choice = agents.get_llm().invoke([
            SystemMessage(
                "Choose the single TelcoPulse specialist that should handle the request. "
                "Return exactly one route name and nothing else. Personal statements, "
                "remember/recall requests, pronoun-based follow-ups, and message drafting "
                "always use conversation. Use sql only when the user explicitly asks about "
                "fictional subscriber or service records.\n\n"
                f"{options}"
            ),
            HumanMessage(question),
        ]).content.strip().lower()
        choice = "".join(character for character in choice if character.isalpha())
    if choice not in ROUTES:
        choice = "conversation"
    return choice, False


def finish(state, **extra):
    """End the request: the final answer goes into the conversation memory."""
    return {
        "next_step": "end",
        "awaiting_review": False,
        "messages": [AIMessage(extra.get("answer", state.get("answer", "")))],
        **extra,
    }


def review_report(state: TelcoPulseState):
    """The supervisor reads the agent's report and decides what happens next."""
    agent = state.get("last_agent")
    status = state.get("report_status", "ok")
    trail = state.get("agent_trail", []) + ["supervisor(review)"]
    checks = list(state.get("checks", []))
    question = state["messages"][-1].content

    if state.get("failed"):
        return finish(state, agent_trail=trail, checks=checks)

    if state.get("agent_calls", 0) >= MAX_AGENT_CALLS:
        checks.append("Supervisor: stopped after the maximum number of agent calls.")
        return finish(state, agent_trail=trail, checks=checks)

    if agent == "sql" and status == "ok":
        # Check the answer against the database: every ID and number in the
        # explanation must come from the rows. If not, show the rows instead.
        problems = agents.check_answer_against_rows(state["answer"], state["data_rows"], question)
        answer = state["answer"]
        if problems:
            checks.append("Supervisor check FAILED: " + "; ".join(problems) + ". Showing the database rows instead.")
            answer = agents.rows_as_text(state["data_rows"])
        else:
            checks.append(f"Supervisor check passed: the answer matches the {len(state['data_rows'])} database rows.")
        memory = {"kind": "rows", "rows": state["data_rows"]}

        if state.get("then_chart") and "chart" not in state.get("visited", []):
            # Send the rows on to the chart agent. The chart is the final answer.
            return {"next_step": "chart", "agent_trail": trail, "checks": checks,
                    "answer": answer, "last_data": memory, "awaiting_review": False}
        return finish(state, agent_trail=trail, checks=checks, answer=answer, last_data=memory)

    if agent == "chart" and status == "needs_data":
        # The chart agent asked for data. If the question is about the
        # database, get the data from the SQL agent, then chart it.
        lowered = question.lower()
        if "sql" not in state.get("visited", []) and any(has_word(lowered, w) for w in DATA_WORDS):
            checks.append("Supervisor: the chart agent needs data, asking the SQL agent first.")
            return {"next_step": "sql", "then_chart": True, "agent_trail": trail,
                    "checks": checks, "awaiting_review": False}
        return finish(state, agent_trail=trail, checks=checks)

    if agent == "chart" and status == "ok":
        return finish(state, agent_trail=trail, checks=checks, last_data=state.get("last_data"))

    if status in ("no_data", "not_found", "refused", "db_error"):
        checks.append(f"Supervisor: {agent} reported '{status}', answer kept as a safe refusal.")
    return finish(state, agent_trail=trail, checks=checks)


def supervisor_node(state: TelcoPulseState):
    if state.get("awaiting_review"):
        return review_report(state)

    # A new request: reset the fields of the previous one (memory keeps the rest).
    question = state["messages"][-1].content
    route, then_chart = choose_route(question)
    return {
        "route": route,
        "next_step": route,
        "then_chart": then_chart,
        "awaiting_review": False,
        "agent_trail": ["supervisor"],
        "visited": [],
        "agent_calls": 0,
        "checks": [],
        "chart": None,
        "sources": [],
        "data_rows": [],
        "retries": 0,
        "failed": False,
        "answer": "",
        "report_status": "",
    }


def run_with_retries(function, *args):
    # Try once, then retry up to MAX_RETRIES times before giving up.
    last_error = None
    for attempt in range(MAX_RETRIES + 1):
        try:
            return function(*args), attempt
        except Exception as exc:
            last_error = exc
    raise RuntimeError(str(last_error))


def make_agent_node(name, function):
    def node(state: TelcoPulseState):
        question = state["messages"][-1].content
        if name == "conversation":
            arguments = (question, state["messages"])
        elif name == "chart":
            arguments = (question, state.get("data_rows") or None, state.get("last_data"))
        else:
            arguments = (question,)

        common = {
            "awaiting_review": True,   # report back to the supervisor
            "last_agent": name,
            "visited": state.get("visited", []) + [name],
            "agent_calls": state.get("agent_calls", 0) + 1,
        }
        try:
            result, retries = run_with_retries(function, *arguments)
        except RuntimeError as exc:
            return {
                **common,
                "report_status": "error",
                "answer": f"The {name} agent failed after {MAX_RETRIES} retries: {exc}",
                "failed": True,
                "retries": state.get("retries", 0) + MAX_RETRIES,
                "agent_trail": state.get("agent_trail", []) + [name],
            }

        update = {
            **common,
            "report_status": result.get("status", "ok"),
            "answer": result.get("answer", ""),
            "sources": state.get("sources", []) + result.get("sources", []),
            "retries": state.get("retries", 0) + retries,
            "agent_trail": state.get("agent_trail", []) + result.get("trail", [name]),
            "checks": state.get("checks", []) + result.get("checks", []),
        }
        if "rows" in result:
            update["data_rows"] = result["rows"]
        if "chart" in result:
            update["chart"] = result["chart"]
        if result.get("data"):
            update["last_data"] = result["data"]
        return update
    return node


def next_step(state: TelcoPulseState):
    return state["next_step"]


def build_app():
    builder = StateGraph(TelcoPulseState)
    builder.add_node("supervisor", supervisor_node)
    for name, function in [
        ("sql", agents.sql_agent),
        ("research", agents.research_team),
        ("chart", agents.chart_agent),
        ("rag", agents.rag_agent),
        ("conversation", agents.conversation_agent),
    ]:
        builder.add_node(name, make_agent_node(name, function))
        builder.add_edge(name, "supervisor")  # every agent reports back

    builder.add_edge(START, "supervisor")
    builder.add_conditional_edges("supervisor", next_step, {**{r: r for r in ROUTES}, "end": END})
    return builder.compile(checkpointer=MemorySaver())


@traceable(name="TelcoPulse request", run_type="chain")
def ask(app, question, thread_id="default"):
    config = {"configurable": {"thread_id": thread_id}}
    started = time.perf_counter()
    result = app.invoke({"messages": [HumanMessage(question)]}, config)
    result["elapsed_ms"] = round((time.perf_counter() - started) * 1000, 1)

    # Record the request metrics on the LangSmith trace.
    run = get_current_run_tree()
    if run is not None:
        run.add_metadata({
            "route": result.get("route"),
            "agent_trail": " -> ".join(result.get("agent_trail", [])),
            "response_time_ms": result["elapsed_ms"],
            "fallback_count": result.get("retries", 0),
            "completed": not result.get("failed", False),
            "agent_status": result.get("report_status"),
        })
    return result


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    load_config()
    init_db()
    print(f"Database: {get_backend()} | Web search: {agents.search_provider()} | Embeddings: {agents.EMBEDDING_MODEL}")
    app = build_app()
    questions = [
        "Which three fictional subscribers have the highest churn risk scores?",
        "What retention offer is permitted after two failed renewals?",
        "Create a bar chart of at-risk subscribers: Lebanon 2, Jordan 2, Egypt 1, UAE 1",
        "Now show it as a pie chart",
        "Research current mobile VAS retention practices in MENA.",
        "Draft a friendly Arabic message offering a three-day GameBox pass.",
    ]
    for question in questions:
        result = ask(app, question, thread_id="demo")
        print(f"\n{'=' * 72}")
        print(f"Q: {question}")
        print(f"route: {result['route']} | status: {result.get('report_status')}")
        print(f"trail: {' -> '.join(result.get('agent_trail', []))}")
        print(f"A: {result['answer']}")
        if result.get("sources"):
            print(f"sources: {', '.join(result['sources'][:3])}")
        if result.get("chart"):
            print(f"chart: {result['chart']['type']}")
        for check in result.get("checks", []):
            print(f"check: {check}")
        print(
            f"retries: {result.get('retries', 0)} | "
            f"completed: {not result.get('failed', False)} | "
            f"{result['elapsed_ms']} ms"
        )


if __name__ == "__main__":
    main()
