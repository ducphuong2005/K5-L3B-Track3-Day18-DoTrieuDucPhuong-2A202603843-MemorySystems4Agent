from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from agent_baseline import answer_offline
from config import LabConfig, load_config
from memory_store import (
    CompactMemoryManager,
    UserProfileStore,
    estimate_tokens,
    extract_profile_updates,
    read_profile_facts,
)


def _thread_key(user_id: str, thread_id: str) -> str:
    """Encode both IDs without collisions when users reuse a thread ID."""
    return json.dumps([user_id, thread_id], ensure_ascii=False)


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


class AdvancedAgent:
    """Offline agent with recent messages, compact summaries and durable profiles."""

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.profile_store = UserProfileStore(self.config.state_dir / "profiles")
        self.compact_memory = CompactMemoryManager(
            threshold_tokens=self.config.compact_threshold_tokens,
            keep_messages=self.config.compact_keep_messages,
        )
        self.thread_tokens: dict[str, int] = {}
        self.thread_prompt_tokens: dict[str, int] = {}
        self.thread_compactions: dict[str, int] = {}

        # (Tuỳ chọn, bonus) bật live mode khi config cho phép, ví dụ:
        # if not force_offline and self.config.live_mode:
        #     self.langchain_agent = self._maybe_build_langchain_agent()
        self.langchain_agent = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Respond using the current thread and the user's persistent profile."""
        return self._reply_offline(user_id, thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        return self.thread_tokens.get(thread_id, 0)

    def prompt_token_usage(self, thread_id: str) -> int:
        return self.thread_prompt_tokens.get(thread_id, 0)

    def memory_file_size(self, user_id: str) -> int:
        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        return self.thread_compactions.get(thread_id, 0)

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        updates = extract_profile_updates(message)
        self.profile_store.upsert_facts(user_id, updates)

        key = _thread_key(user_id, thread_id)
        previous_compactions = self.compact_memory.compaction_count(key)
        self.compact_memory.append_current_user(key, message)
        prompt_tokens = self._estimate_prompt_context_tokens(user_id, thread_id)
        response = self._offline_response(user_id, thread_id, message)
        self.compact_memory.append(key, "assistant", response)

        turn_tokens = estimate_tokens(message) + estimate_tokens(response)
        turn_compactions = self.compact_memory.compaction_count(key) - previous_compactions
        self.thread_tokens[thread_id] = self.token_usage(thread_id) + turn_tokens
        self.thread_prompt_tokens[thread_id] = self.prompt_token_usage(thread_id) + prompt_tokens
        self.thread_compactions[thread_id] = self.compaction_count(thread_id) + turn_compactions
        return {"response": response, "prompt_tokens": prompt_tokens, "mode": "offline"}

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str) -> int:
        context = self.compact_memory.context(_thread_key(user_id, thread_id))
        profile = self.profile_store.read_text(user_id)
        recent_tokens = sum(estimate_tokens(entry["content"]) for entry in context["messages"])
        return estimate_tokens(profile) + estimate_tokens(context["summary"]) + recent_tokens

    def _offline_response(self, user_id: str, thread_id: str, message: str) -> str:
        def recall_facts() -> dict[str, str]:
            context = self.compact_memory.context(_thread_key(user_id, thread_id))
            facts = read_profile_facts(context["summary"])
            for entry in context["messages"]:
                if entry["role"] == "user":
                    facts.update(extract_profile_updates(entry["content"]))
            # A correction saved from another thread supersedes older context here.
            facts.update(read_profile_facts(self.profile_store.read_text(user_id)))
            return facts

        return answer_offline(message, recall_facts)

    def _maybe_build_langchain_agent(self):
        """TUỲ CHỌN (bonus live mode) — bỏ qua được nếu chỉ làm offline.

        Wire a live agent with tools and compact middleware.

        High-level design:
        - `build_chat_model(self.config.model)` for the selected provider
        - `InMemorySaver` for short-term thread state
        - tool to read `User.md`
        - tool to write/edit `User.md`
        - dynamic prompt that injects profile memory
        - summarization middleware for long threads
        """

        raise NotImplementedError
