from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from config import LabConfig, load_config
from memory_store import PROFILE_FIELDS, estimate_tokens, extract_profile_updates
from vi_text import normalize_text


_RECALL_REQUEST = re.compile(
    r"\?|\b(?:nhắc lại|nhớ lại|tóm tắt|cho biết|gì|ở đâu|thế nào|bao nhiêu)\b"
)
_RECALL_FIELDS = {
    "name": r"\b(?:tên|là ai)\b",
    "location": r"\b(?:nơi ở|chỗ ở|ở đâu|sống ở|đang sống|đang ở|còn ở|định cư)\b",
    "profession": r"\b(?:nghề|công việc|làm gì)\b",
    "response_style": r"\b(?:trả lời|giải thích|cách trình bày)\b",
    "interests": r"\b(?:mối quan tâm|sở thích|quan tâm|thích gì)\b",
    "favorite_drink": r"\b(?:đồ uống|thức uống|thích uống)\b",
    "favorite_food": r"\b(?:món ăn|thích ăn)\b",
    "pet": r"\b(?:thú cưng|vật nuôi|nuôi)\b",
}
_GENERAL_RECALL = re.compile(r"\b(?:nhớ gì về|biết gì về|tóm tắt|đã nói những gì)\b")


def answer_offline(message: str, recall_facts: Callable[[], dict[str, str]]) -> str:
    """Answer a recall request using the facts made available by the agent."""
    query = normalize_text(message).casefold()
    if not _RECALL_REQUEST.search(query):
        return "Mình đã nhận được tin nhắn."

    requested = [key for key, pattern in _RECALL_FIELDS.items() if re.search(pattern, query)]
    if not requested and not _GENERAL_RECALL.search(query):
        return "Mình chưa có câu trả lời cho câu hỏi này."

    facts = recall_facts()
    answers = [
        f"{PROFILE_FIELDS[key]}: {facts[key]}"
        for key in (requested or PROFILE_FIELDS)
        if key in facts
    ]
    return ". ".join(answers) + "." if answers else "Mình chưa có thông tin đó trong cuộc trò chuyện này."


@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0


class BaselineAgent:
    """Offline comparison agent with one in-memory history per user and thread."""

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.sessions: dict[str, dict[str, SessionState]] = {}

        # (Tuỳ chọn, bonus) bật live mode khi config cho phép, ví dụ:
        # if not force_offline and self.config.live_mode:
        #     self.langchain_agent = self._maybe_build_langchain_agent()
        self.langchain_agent = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Respond using the history for this user and thread."""
        thread = self.sessions.setdefault(thread_id, {})
        session = thread.get(user_id)
        if session is None:
            session = SessionState()
            thread[user_id] = session
        return self._reply_in_session(session, message)

    def token_usage(self, thread_id: str) -> int:
        return sum(session.token_usage for session in self.sessions.get(thread_id, {}).values())

    def prompt_token_usage(self, thread_id: str) -> int:
        return sum(session.prompt_tokens_processed for session in self.sessions.get(thread_id, {}).values())

    def compaction_count(self, thread_id: str) -> int:
        # Baseline has no compact memory.
        return 0

    def memory_file_size(self, user_id: str) -> int:
        # Baseline has no persistent memory file, so memory growth is always 0.
        return 0

    def _reply_offline(self, thread_id: str, message: str) -> dict[str, Any]:
        return self.reply("", thread_id, message)

    def _reply_in_session(self, session: SessionState, message: str) -> dict[str, Any]:
        # Prior conversation tokens count the complete history once.
        prompt_tokens = session.token_usage + estimate_tokens(message)
        response = self._offline_response(session, message)
        session.messages.extend([
            {"role": "user", "content": message},
            {"role": "assistant", "content": response},
        ])
        session.token_usage = prompt_tokens + estimate_tokens(response)
        session.prompt_tokens_processed += prompt_tokens
        return {"response": response, "prompt_tokens": prompt_tokens, "mode": "offline"}

    def _offline_response(self, session: SessionState, message: str) -> str:
        def recall_facts() -> dict[str, str]:
            facts: dict[str, str] = {}
            for entry in session.messages:
                if entry["role"] == "user":
                    facts.update(extract_profile_updates(entry["content"]))
            facts.update(extract_profile_updates(message))
            return facts

        return answer_offline(message, recall_facts)

    def _maybe_build_langchain_agent(self):
        """TUỲ CHỌN (bonus live mode) — bỏ qua được nếu chỉ làm offline.

        Optionally wire `create_agent` + `InMemorySaver` here.

        Use `build_chat_model(self.config.model)` so the baseline can run with any supported provider.
        """

        raise NotImplementedError
