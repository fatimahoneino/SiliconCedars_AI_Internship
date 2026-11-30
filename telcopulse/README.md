# TelcoPulse AI

TelcoPulse AI is a prototype for fictional telecom operations. A LangGraph supervisor routes each request to one of five specialists: subscriber analytics (SQL), public telecom research, chart creation, internal policy retrieval (RAG), and multilingual conversation.

## Architecture

```text
Main Supervisor
├── SQL Agent            (can hand its rows to the Chart Agent)
├── Research Team        (subgraph)
│   ├── Sub-Supervisor
│   ├── Researcher
│   └── Report Writer
├── Chart Agent
├── Policy RAG Agent
└── Conversation Agent
```

The research team is a LangGraph subgraph, which makes the system hierarchical.

### Two-way communication

```text
START -> supervisor -> agent -> supervisor(review) -> next agent or END
```

Every agent reports back to the supervisor with a status: `ok`, `no_data`, `not_found`, `refused`, `needs_data` or `db_error`. The supervisor reviews the report and decides the next step:

- SQL answers are checked against the database rows. Any ID or number that is not in the rows makes the supervisor show the rows instead.
- SQL rows can be sent on to the chart agent ("Chart the number of subscribers per country").
- If the chart agent reports `needs_data` for a database question, the supervisor asks the SQL agent first.

The research team works the same way: the researcher and the writer both report back to the sub-supervisor, which retries an empty search with a simpler query.

### Refusals based on data, not only on the prompt

- SQL agent: 0 rows from the database means "no records", never an invented answer.
- RAG agent: if the closest document is farther than the distance limit, it refuses without calling the model. If the model says the text does not contain the answer, it refuses too.

### Memory

- Conversation memory: `MemorySaver` keeps the messages per thread, and the conversation agent sees the last 10.
- Data memory: the last SQL rows or chart are kept in the state, so follow-ups work: "Show that as a bar chart", "Now make it a pie chart".

### Embeddings

`BAAI/bge-small-en-v1.5` through FastEmbed (runs locally, 384 dimensions). FAISS compares vectors with Euclidean (L2) distance.

For every request the system records the route, execution trail, agent status, response time, fallback (retry) count and completion, both in the app and as metadata on the LangSmith trace.

## Safety and scope

- All subscriber records, services and policies are fictional.
- SQL is read-only in three layers: the request check, the single-SELECT check, and a read-only database connection.
- Customer messages are drafts that need human approval.
- The prototype never contacts customers, charges accounts or changes subscriptions.
- FAISS indexes are only loaded from files generated locally.

## Configuration

| Setting | Effect |
|---|---|
| `DATABASE_URL` | PostgreSQL connection. If it is missing or unreachable, a local SQLite file is used. |
| `TAVILY_API_KEY` | Optional. Uses Tavily for web search. Without it, DuckDuckGo is used. |

## Run

```powershell
python -m telcopulse.supervisor        # command-line demo
streamlit run telcopulse/app.py        # web interface
python -m telcopulse.database          # create and show the database
python -m telcopulse.create_dataset    # create the LangSmith dataset
python -m telcopulse.evaluate          # run the evaluation
```

## Example requests

- `Which three fictional subscribers have the highest churn risk scores?`
- `What retention offer is permitted after two failed renewals?`
- `Create a bar chart of at-risk subscribers: Lebanon 2, Jordan 2, Egypt 1, UAE 1`
- `Chart the number of subscribers per country` (SQL, then chart)
- `Research current mobile VAS retention practices in MENA.`
- `Draft a friendly Arabic message offering a three-day GameBox pass.`

## Evaluation

`telcopulse-supervisor-evaluation-v2` has 17 conversations (some with several turns, to test memory) covering all five routes, refusals and follow-up charts. Each is scored for correct route, correct agent status, correct chart type, required facts, two-way report, completion and no fallback.

## Main files

- `database.py`: fictional telecom data (PostgreSQL or SQLite) and read-only SQL enforcement
- `agents.py`: the five specialists and the research subgraph
- `state.py`: shared LangGraph state
- `supervisor.py`: routing, two-way review of agent reports, retries, memory and metrics
- `app.py`: Streamlit chat and Chart.js rendering
- `create_dataset.py`, `evaluate.py`: LangSmith evaluation
- `documents/`: fictional policies indexed by the RAG agent
