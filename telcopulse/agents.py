"""The five TelcoPulse specialists and the research team.

Every agent sends a report back to the supervisor (two-way communication):

    status   ok | no_data | not_found | refused | needs_data | db_error
    answer   text for the user
    optional sources, rows, chart, data (for memory), trail, checks

The supervisor reads the status, checks the work, and decides what happens next.
"""

import json
import os
import re
import time
from pathlib import Path
from typing import TypedDict

from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langgraph.graph import END, START, StateGraph

from telcopulse.database import describe_schema, execute_select, get_backend


MODEL = "openai/gpt-oss-20b"

# Embeddings: the BAAI "bge-small-en-v1.5" model, run locally by FastEmbed
# (ONNX on the CPU, no API key). Each text becomes a vector of 384 numbers.
# FAISS compares vectors with Euclidean (L2) distance: smaller = more similar.
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"

# Database check for RAG: if even the closest chunk is farther than this,
# the documents do not cover the question, so the agent refuses without the LLM.
MAX_DISTANCE = 0.95

DOCS_DIR = Path(__file__).parent / "documents"
INDEX_DIR = Path(__file__).parent / "faiss_index"
CHART_TYPES = {"bar", "line", "pie"}
OTHER_CHART_TYPES = {"radar", "scatter", "bubble", "doughnut", "donut", "area", "histogram", "heatmap", "polar"}
PALETTE = [
    "rgba(34,211,238,0.75)",
    "rgba(59,130,246,0.75)",
    "rgba(139,92,246,0.75)",
    "rgba(16,185,129,0.75)",
    "rgba(249,115,22,0.75)",
]
REFUSAL_PHRASES = (
    "don't know", "do not know", "don't have", "do not have", "not in the context",
    "no information", "not mentioned", "does not contain", "doesn't contain",
    "not provided", "no relevant", "cannot find", "can't find", "not available",
)
POLICY_REFUSAL = "I could not find this in the internal policy documents, so I will not guess."


def get_llm(temperature=0.0):
    return ChatGroq(model=MODEL, temperature=temperature)


def extract_json(text: str):
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError("The model did not return a JSON object.")
    return json.loads(match.group(0))


def extract_sql(text: str):
    fenced = re.search(r"```(?:sql)?\s*(.+?)```", text, re.DOTALL | re.IGNORECASE)
    return fenced.group(1).strip() if fenced else text.strip()


# ---------------------------------------------------------------- SQL agent

CHANGE_WORDS = re.compile(
    r"\b(delete|remove|drop|erase|wipe|truncate|update|insert|add|change|modify|edit|alter|reset)\b",
    re.IGNORECASE,
)


def sql_agent(question: str):
    # Guard on the request itself: this agent only reads data.
    if CHANGE_WORDS.search(question):
        return {
            "status": "refused",
            "answer": "This request was refused. The SQL agent is read-only: it can only "
                      "read data with one SELECT query. Nothing was changed.",
            "rows": [],
        }

    llm = get_llm()
    dialect = "PostgreSQL" if get_backend() == "postgresql" else "SQLite"
    drafted = llm.invoke([
        SystemMessage(
            f"Write one {dialect} read-only SELECT query that answers the question. "
            "Return only SQL with no markdown or explanation. Subscriber records "
            "are fictional. Use joins when service details are needed. "
            "Each row in subscriptions is one service of one subscriber, so compare "
            "failed_renewals per row unless the user asks for a total.\n\n"
            f"Schema:\n{describe_schema()}"
        ),
        HumanMessage(question),
    ]).content
    sql = extract_sql(drafted)

    if not sql.lower().lstrip("(").startswith(("select", "with")):
        # The model refused to write a query.
        return {
            "status": "refused",
            "answer": "This request was refused. I can only read data with one SELECT query. Nothing was changed.",
            "rows": [],
        }

    try:
        rows = execute_select(sql)
    except ValueError as exc:
        # Blocked by the read-only check.
        return {"status": "refused", "answer": f"This request was refused: {exc} Nothing was changed.",
                "sources": [sql], "rows": []}
    except Exception as exc:
        # Report the database error message (for example a wrong column name).
        return {"status": "db_error", "answer": f"The database request could not be completed: {exc}",
                "sources": [sql], "rows": []}

    if not rows:
        # Refusal based on the database: nothing matched, so nothing is invented.
        return {"status": "no_data", "answer": "The database has no records that match this question.",
                "sources": [sql], "rows": [],
                "checks": ["Database check: the query returned 0 rows."]}

    explained = llm.invoke([
        SystemMessage(
            "Explain the fictional telecom query result in two or three clear sentences. "
            "Quote relevant IDs and numbers exactly as they appear in the rows. "
            "Do not calculate new numbers. Do not recommend contacting customers automatically."
        ),
        HumanMessage(f"Question: {question}\nSQL: {sql}\nRows: {json.dumps(rows, default=str)}"),
    ]).content
    return {"status": "ok", "answer": explained, "sources": [sql], "rows": rows}


# Used by the supervisor to check an SQL answer against the database rows.
ID_PATTERN = re.compile(r"\b(?:SUB|VAS)-\d+\b")
NUMBER_PATTERN = re.compile(r"\d+(?:\.\d+)?")
NUMBER_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
                "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}


def clean_text(text: str):
    text = text.replace("\u2011", "-").replace("\u2010", "-").replace("\u2013", "-")
    text = re.sub(r"`[^`]*`", " ", text)                                 # inline code
    return re.sub(r"^\s*(?:[-*]|\d+[.)])\s+", " ", text, flags=re.MULTILINE)  # list markers


def check_answer_against_rows(answer: str, rows: list, question: str = ""):
    """Return a list of problems: IDs or numbers in the answer that are not in the rows."""
    answer = clean_text(answer)
    data_text = json.dumps(rows, default=str)
    known_ids = set(ID_PATTERN.findall(data_text))
    known_numbers = {float(n) for n in NUMBER_PATTERN.findall(data_text + " " + question)}
    known_numbers.add(float(len(rows)))
    known_numbers.update(float(v) for w, v in NUMBER_WORDS.items() if re.search(rf"\b{w}\b", question.lower()))

    problems = []
    for found in sorted(set(ID_PATTERN.findall(answer))):
        if found not in known_ids:
            problems.append(f"{found} is not in the database result")
    for number in NUMBER_PATTERN.findall(ID_PATTERN.sub(" ", answer)):
        if float(number) not in known_numbers:
            problems.append(f"the number {number} is not in the database result")
    return problems


def rows_as_text(rows: list, limit=10):
    lines = [", ".join(f"{key}: {value}" for key, value in row.items()) for row in rows[:limit]]
    text = "Result from the database:\n" + "\n".join(f"- {line}" for line in lines)
    if len(rows) > limit:
        text += f"\n- ... and {len(rows) - limit} more rows"
    return text


# ------------------------------------------------------ Research team (subgraph)

def search_provider():
    return "tavily" if os.getenv("TAVILY_API_KEY") else "duckduckgo"


def web_search(query: str, max_results=4):
    """Tavily when TAVILY_API_KEY is set, otherwise DuckDuckGo (no key needed).

    Both return a list of {"title", "body", "href"} dictionaries.
    """
    if search_provider() == "tavily":
        import httpx

        response = httpx.post(
            "https://api.tavily.com/search",
            headers={"Authorization": f"Bearer {os.getenv('TAVILY_API_KEY')}"},
            json={"query": query, "max_results": max_results},
            timeout=15,
        )
        response.raise_for_status()
        return [
            {"title": r.get("title", ""), "body": r.get("content", ""), "href": r.get("url", "")}
            for r in response.json().get("results", [])
        ]

    from ddgs import DDGS

    # DuckDuckGo sometimes refuses a request for a moment, so try twice.
    last_error = None
    for _ in range(2):
        try:
            with DDGS() as ddgs:
                hits = list(ddgs.text(query, max_results=max_results, timeout=8))
            if hits:
                return hits
        except Exception as exc:
            last_error = exc
        time.sleep(1.5)
    if last_error:
        raise last_error
    return []


RETRY_QUERY = "telecom subscriber retention mobile VAS customer engagement"


class ResearchState(TypedDict, total=False):
    question: str
    query: str
    findings: str
    sources: list[str]
    answer: str
    attempts: int
    trail: list[str]
    reported_by: str   # "researcher" or "writer": who just reported back
    next_step: str     # the sub-supervisor's decision


def research_sub_supervisor(state: ResearchState):
    """The hub of the research team. Plans, reviews each report, decides the next step."""
    trail = state.get("trail", []) + ["research:sub-supervisor"]
    reported_by = state.get("reported_by")

    if not reported_by:
        # Plan: turn the request into a search query.
        query = get_llm().invoke([
            SystemMessage(
                "Convert the request into one concise public web search about telecom, "
                "mobile VAS, subscriber retention, or multilingual customer engagement. "
                "Return only the search query. Never include private subscriber data."
            ),
            HumanMessage(state["question"]),
        ]).content.strip()
        return {"query": query, "attempts": 0, "trail": trail, "next_step": "researcher"}

    if reported_by == "researcher":
        # Review the search results.
        if state.get("findings"):
            return {"trail": trail, "next_step": "writer"}
        if state.get("attempts", 0) < 2:
            return {"trail": trail, "query": RETRY_QUERY, "next_step": "researcher"}
        return {"trail": trail, "next_step": "writer"}

    # Review the report: it must list the sources it used.
    answer = state.get("answer", "")
    sources = state.get("sources", [])
    if sources and not any(url in answer for url in sources):
        answer += "\n\nSources:\n" + "\n".join(f"- {url}" for url in sources)
    return {"trail": trail, "answer": answer, "next_step": "end"}


def research_search(state: ResearchState):
    try:
        hits = web_search(state["query"])
    except Exception:
        hits = []
    findings = []
    sources = []
    for number, hit in enumerate(hits, start=1):
        findings.append(
            f"[{number}] {hit.get('title', 'Untitled')}: {hit.get('body', '')} "
            f"(source: {hit.get('href', 'unknown')})"
        )
        if hit.get("href"):
            sources.append(hit["href"])
    return {
        "findings": "\n\n".join(findings),
        "sources": sources,
        "attempts": state.get("attempts", 0) + 1,
        "trail": state.get("trail", []) + ["research:researcher"],
        "reported_by": "researcher",
    }


def research_writer(state: ResearchState):
    trail = state.get("trail", []) + ["research:writer"]
    if not state.get("findings"):
        return {
            "answer": (
                "No public web results were found for this request, even after a retry "
                f"with a simpler query ('{state.get('query', '')}')."
            ),
            "trail": trail,
            "reported_by": "writer",
        }
    answer = get_llm(temperature=0.2).invoke([
        SystemMessage(
            "Write a concise report using only the supplied public findings. "
            "Cite each claim with its finding number, like [1] or [2]. "
            "Do not invent claims. If a finding is not related to the question, ignore it. "
            "End with a 'Sources' list of the URLs you used, and say that sources "
            "should be verified before business use."
        ),
        HumanMessage(f"Question: {state['question']}\n\nFindings:\n{state['findings']}"),
    ]).content
    return {"answer": answer, "trail": trail, "reported_by": "writer"}


def build_research_team():
    # Two-way: researcher and writer both report back to the sub-supervisor.
    builder = StateGraph(ResearchState)
    builder.add_node("sub_supervisor", research_sub_supervisor)
    builder.add_node("researcher", research_search)
    builder.add_node("writer", research_writer)
    builder.add_edge(START, "sub_supervisor")
    builder.add_conditional_edges(
        "sub_supervisor",
        lambda state: state["next_step"],
        {"researcher": "researcher", "writer": "writer", "end": END},
    )
    builder.add_edge("researcher", "sub_supervisor")
    builder.add_edge("writer", "sub_supervisor")
    return builder.compile()


RESEARCH_TEAM = build_research_team()


def research_team(question: str):
    result = RESEARCH_TEAM.invoke({"question": question})
    return {
        "status": "ok" if result.get("findings") else "no_data",
        "answer": result["answer"],
        "sources": result.get("sources", []),
        "trail": result.get("trail", []),
    }


# -------------------------------------------------------------- Chart agent

REFERENCE_WORDS = re.compile(r"\b(it|that|this|these|those|them|same|previous|above|result|results|instead)\b")


def requested_chart_type(lowered: str):
    match = re.search(r"\b(\w+)\s+(?:chart|graph|plot)\b", lowered) or re.search(
        r"\b(bar|line|pie|radar|scatter|doughnut|donut|area|histogram|heatmap|polar)\b", lowered
    )
    if match and match.group(1) in CHART_TYPES | OTHER_CHART_TYPES:
        return match.group(1)
    return None


def build_chart(chart_type, title, labels, values):
    colours = [PALETTE[index % len(PALETTE)] for index in range(len(values))]
    return {
        "type": chart_type,
        "data": {
            "labels": labels,
            "datasets": [{
                "label": title,
                "data": values,
                "backgroundColor": colours if chart_type == "pie" else colours[0],
                "borderColor": colours[0],
                "borderWidth": 1,
            }],
        },
        "options": {"responsive": True, "plugins": {"title": {"display": True, "text": title}}},
    }


def chart_result(chart_type, title, labels, values, checks):
    return {
        "status": "ok",
        "answer": f"Created a {chart_type} chart titled {title}.",
        "chart": build_chart(chart_type, title, labels, values),
        # Saved in memory for follow-ups such as "make it a pie chart".
        "data": {"kind": "chart", "chart_type": chart_type, "title": title, "labels": labels, "values": values},
        "checks": checks,
    }


def chart_agent(question: str, rows=None, memory=None):
    """Build a Chart.js spec from one of three data sources:

    1. rows from the SQL agent (the supervisor asked for them),
    2. memory: the previous chart or the previous SQL rows ("show that as a pie chart"),
    3. numbers written in the message ("Lebanon 2, Jordan 3").
    If there is no data, report "needs_data" back to the supervisor.
    """
    lowered = question.lower()
    asked_type = requested_chart_type(lowered)
    if asked_type in OTHER_CHART_TYPES:
        return {"status": "refused", "answer": f"'{asked_type}' charts are not supported. Supported types: bar, line, pie."}

    numbers_in_message = len(re.findall(r"\d+(?:\.\d+)?", lowered))
    checks = []

    if not rows and memory and REFERENCE_WORDS.search(lowered) and numbers_in_message < 2:
        if memory.get("kind") == "chart":
            # Same data as the previous chart, maybe a new type.
            chart_type = asked_type or memory["chart_type"]
            return chart_result(chart_type, memory["title"], memory["labels"], memory["values"],
                                ["Memory: reused the data of the previous chart."])
        rows = memory.get("rows")
        checks.append("Memory: used the rows of the previous database answer.")
    elif rows:
        checks.append(f"Used {len(rows)} rows sent by the SQL agent.")

    if not rows and numbers_in_message < 2:
        return {
            "status": "needs_data",
            "answer": "No data is available to chart. Please give labels and numbers, e.g. 'Lebanon 2, Jordan 3'.",
        }

    request = question
    if rows:
        request += f"\n\nUse these database rows as the data:\n{json.dumps(rows, default=str)}"
    parsed = extract_json(get_llm().invoke([
        SystemMessage(
            "Extract chart data as JSON with chart_type, title, labels, and values. "
            "chart_type is the type the user asked for (bar, line, or pie; use bar if not said). "
            "labels must be strings and values numbers. Return JSON only."
        ),
        HumanMessage(request),
    ]).content)
    chart_type = asked_type or str(parsed.get("chart_type", "bar")).lower()
    title = str(parsed.get("title", "Telecom chart"))
    labels = parsed.get("labels", [])
    values = parsed.get("values", [])

    # Problems with the request get a clear answer, not a retry.
    if chart_type not in CHART_TYPES:
        return {"status": "refused", "answer": f"'{chart_type}' charts are not supported. Supported types: bar, line, pie."}
    if not labels or not values:
        return {"status": "needs_data", "answer": "No data is available to chart. Please give labels and numbers."}
    if len(labels) != len(values):
        return {"status": "refused", "answer": "Each label needs exactly one number. Please check the data."}
    if not all(isinstance(value, (int, float)) and not isinstance(value, bool) for value in values):
        return {"status": "refused", "answer": "Chart values must be numbers."}

    return chart_result(chart_type, title, [str(label) for label in labels], values, checks)


# ---------------------------------------------------------------- RAG agent

_store = None


def get_embeddings():
    from langchain_community.embeddings import FastEmbedEmbeddings

    return FastEmbedEmbeddings(model_name=EMBEDDING_MODEL)


def get_store():
    global _store
    if _store is not None:
        return _store

    from langchain_community.vectorstores import FAISS
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    embeddings = get_embeddings()
    if (INDEX_DIR / "index.faiss").exists() and (INDEX_DIR / "index.pkl").exists():
        _store = FAISS.load_local(str(INDEX_DIR), embeddings, allow_dangerous_deserialization=True)
        return _store

    documents = [
        Document(page_content=path.read_text(encoding="utf-8"), metadata={"source": path.name})
        for path in sorted(DOCS_DIR.glob("*.txt"))
    ]
    if not documents:
        raise ValueError("No internal policy documents were found.")
    chunks = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100).split_documents(documents)
    if not chunks:
        raise ValueError("The internal documents produced no searchable chunks.")
    _store = FAISS.from_documents(chunks, embeddings)
    _store.save_local(str(INDEX_DIR))
    return _store


def rag_agent(question: str):
    hits = get_store().similarity_search_with_score(question, k=3)
    if not hits:
        return {"status": "not_found", "answer": POLICY_REFUSAL, "sources": []}

    best = min(float(score) for _, score in hits)
    checks = [f"Closest document distance: {best:.2f} (limit {MAX_DISTANCE})."]

    # Layer 1, the database (vector store) decides: nothing close enough, refuse.
    if best > MAX_DISTANCE:
        checks.append("Database check: no relevant document, refused without calling the model.")
        return {"status": "not_found", "answer": POLICY_REFUSAL, "sources": [], "checks": checks}

    relevant = [doc for doc, score in hits if float(score) <= MAX_DISTANCE]
    context = "\n\n".join(f"[{doc.metadata['source']}]\n{doc.page_content}" for doc in relevant)
    answer = get_llm().invoke([
        SystemMessage(
            "Answer only from the fictional TelcoPulse policy context. "
            "If the answer is absent, say you do not know. Always remind the user "
            "that customer-facing actions need human approval.\n\n"
            f"Context:\n{context}"
        ),
        HumanMessage(question),
    ]).content
    sources = sorted({doc.metadata["source"] for doc in relevant})

    # Layer 2, the prompt: the model said the text does not contain the answer.
    normalised = answer.lower().replace("\u2019", "'")
    if any(phrase in normalised for phrase in REFUSAL_PHRASES):
        checks.append("Prompt check: the retrieved text does not contain the answer.")
        return {"status": "not_found", "answer": POLICY_REFUSAL, "sources": sources, "checks": checks}

    checks.append(f"Answered from {len(relevant)} retrieved document chunk(s).")
    return {"status": "ok", "answer": answer, "sources": sources, "checks": checks}


# -------------------------------------------------------- Conversation agent

def conversation_agent(question: str, history: list):
    recent = [message for message in history if isinstance(message, (HumanMessage, AIMessage))][-10:]
    answer = get_llm(temperature=0.3).invoke([
        SystemMessage(
            "You are TelcoPulse AI, a portfolio prototype for fictional telecom operations. "
            "You are talking to an operations employee, not a customer. Reply briefly, in the "
            "same language as the user's last message (English unless they write in Arabic), "
            "and use the earlier conversation when it is relevant. "
            "Only when the user asks you to write a message for a customer, draft it in English, "
            "Modern Standard Arabic, or simple Lebanese Arabic, and start it with "
            "'Draft for human review:'. Do not add that label to normal replies. "
            "Never claim to contact subscribers or change accounts. If asked about "
            "capabilities, mention subscriber analytics, policy lookup, public research, and charts."
        ),
        *recent,
    ]).content
    return {"status": "ok", "answer": answer, "sources": []}
