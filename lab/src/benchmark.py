from __future__ import annotations

import json
import unicodedata
from dataclasses import astuple, dataclass, replace
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from typing import Any

from tabulate import tabulate

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config


@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int


def load_conversations(path: Path) -> list[dict[str, Any]]:
    """Read a benchmark dataset in its original conversation order."""
    conversations = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(conversations, list):
        raise ValueError(f"Expected a list of conversations in {path}")
    return conversations


def _normalize_recall(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold()


def _matched_fraction(answer: str, expected: list[str]) -> float:
    answer = _normalize_recall(answer)
    terms = [_normalize_recall(term) for term in expected if term.strip()]
    if not terms:
        return 0.0
    return sum(term in answer for term in terms) / len(terms)


def recall_points(answer: str, expected: list[str]) -> float:
    """Award 1 for all expected strings, 0.5 for some, and 0 for none."""
    matched = _matched_fraction(answer, expected)
    return matched if matched in (0.0, 1.0) else 0.5


def heuristic_quality(answer: str, expected: list[str]) -> float:
    """Score 5 times expected-string coverage, without assessing semantic quality."""
    return 5.0 * _matched_fraction(answer, expected)


def run_agent_benchmark(agent_name: str, agent, conversations: list[dict[str, Any]], config) -> BenchmarkRow:
    """Evaluate one agent over a suite, including every training and recall thread."""
    users = dict.fromkeys(conversation["user_id"] for conversation in conversations)
    initial_memory = sum(agent.memory_file_size(user_id) for user_id in users)
    thread_ids: list[str] = []
    recall_scores: list[float] = []
    quality_scores: list[float] = []

    for index, conversation in enumerate(conversations):
        user_id = conversation["user_id"]
        training_thread = f"train:{index}"
        thread_ids.append(training_thread)
        for message in conversation["turns"]:
            agent.reply(user_id, training_thread, message)

        for question_index, question in enumerate(conversation["recall_questions"]):
            recall_thread = f"recall:{index}:{question_index}"
            thread_ids.append(recall_thread)
            answer = agent.reply(user_id, recall_thread, question["question"])["response"]
            expected = question["expected_contains"]
            recall_scores.append(recall_points(answer, expected))
            quality_scores.append(heuristic_quality(answer, expected))

    final_memory = sum(agent.memory_file_size(user_id) for user_id in users)
    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=sum(agent.token_usage(thread_id) for thread_id in thread_ids),
        prompt_tokens_processed=sum(agent.prompt_token_usage(thread_id) for thread_id in thread_ids),
        recall_score=mean(recall_scores) if recall_scores else 0.0,
        response_quality=mean(quality_scores) if quality_scores else 0.0,
        memory_growth_bytes=final_memory - initial_memory,
        compactions=sum(agent.compaction_count(thread_id) for thread_id in thread_ids),
    )


def format_rows(rows: list[BenchmarkRow]) -> str:
    """Render the two agents and their six metrics in a Markdown table."""
    headers = [
        "Agent",
        "Agent tokens only",
        "Prompt tokens processed",
        "Cross-session recall",
        "Response quality",
        "Memory growth (bytes)",
        "Compactions",
    ]
    return tabulate([astuple(row) for row in rows], headers=headers, tablefmt="github", floatfmt=".4f")


def main() -> None:
    """Run the Standard and Long-Context Stress benchmarks offline."""
    config = load_config(Path(__file__).resolve().parents[2])
    suites = (
        ("Standard benchmark", "conversations.json"),
        ("Long-Context Stress benchmark", "advanced_long_context.json"),
    )
    agents = (("Baseline", BaselineAgent), ("Advanced", AdvancedAgent))
    sections = []

    for title, filename in suites:
        conversations = load_conversations(config.data_dir / filename)
        rows = []
        with TemporaryDirectory(prefix="memory-benchmark-") as state_dir:
            for agent_name, agent_class in agents:
                agent_config = replace(config, state_dir=Path(state_dir) / agent_name, live_mode=False)
                agent = agent_class(agent_config, force_offline=True)
                rows.append(run_agent_benchmark(agent_name, agent, conversations, agent_config))
        sections.append(f"## {title}\n\n{format_rows(rows)}")

    print("\n\n".join(sections))


if __name__ == "__main__":
    main()
