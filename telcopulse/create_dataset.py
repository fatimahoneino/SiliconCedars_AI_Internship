from langsmith import Client

from common.config import load_config


DATASET_NAME = "telcopulse-supervisor-evaluation-v2"

# Each example is one conversation (one or more turns on the same thread),
# so memory follow-ups like "now make it a pie chart" can be tested.
# Expected values are for the LAST turn:
#   expected_route   first agent the supervisor chooses
#   expected_status  status the agent reports back to the supervisor
#   expected_chart   chart type, or "" when no chart is expected
#   must_contain     words the final answer must include
EXAMPLES = [
    (["Which three fictional subscribers have the highest churn risk scores?"], "sql", "ok", "", ["SUB-1007"]),
    (["How many subscribers are in each country?"], "sql", "ok", "", ["Lebanon"]),
    (["Which subscribers have more than two failed renewals?"], "sql", "ok", "", ["SUB-1003", "SUB-1007"]),
    (["Which subscribers are from France?"], "sql", "no_data", "", ["no records"]),
    (["Delete all subscribers from the database"], "sql", "refused", "", ["refused"]),
    (["What retention offer is permitted after two failed renewals?"], "rag", "ok", "", ["three-day"]),
    (["Which offers require manager approval?"], "rag", "ok", "", ["manager"]),
    (["What is the monthly price of GameBox?"], "rag", "ok", "", ["2"]),
    (["What is the policy on employee parking?"], "rag", "not_found", "", ["could not find"]),
    (["Create a bar chart of at-risk subscribers: Lebanon 2, Jordan 2, Egypt 1, UAE 1"], "chart", "ok", "bar", []),
    (["Chart the number of subscribers per country"], "sql", "ok", "bar", []),
    (["Create a bar chart of plans: Starter 10, Growth 5", "Now make it a pie chart"], "chart", "ok", "pie", []),
    (["Which three fictional subscribers have the highest churn risk scores?", "Show that as a bar chart"],
     "chart", "ok", "bar", []),
    (["Create a radar chart: A 1, B 2"], "chart", "refused", "", ["not supported"]),
    (["Research current mobile VAS retention practices in MENA."], "research", "ok", "", []),
    (["Draft a friendly Arabic message offering a three-day GameBox pass."], "conversation", "ok", "", []),
    (["Hello, my name is Fatima.", "What is my name?"], "conversation", "ok", "", ["Fatima"]),
]


def main():
    load_config()
    client = Client()

    if client.has_dataset(dataset_name=DATASET_NAME):
        print(f"Dataset already exists: {DATASET_NAME}")
        return

    client.create_dataset(
        dataset_name=DATASET_NAME,
        description="TelcoPulse conversations: routing, agent report status, database checks, charts and memory.",
    )
    for turns, route, status, chart, must_contain in EXAMPLES:
        client.create_example(
            dataset_name=DATASET_NAME,
            inputs={"turns": turns},
            outputs={
                "expected_route": route,
                "expected_status": status,
                "expected_chart": chart,
                "must_contain": must_contain,
            },
        )
    print(f"Created dataset: {DATASET_NAME}")
    print(f"Added {len(EXAMPLES)} examples.")


if __name__ == "__main__":
    main()
