from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TypedDict

from vi_text import normalize_text, split_sentences


PROFILE_FIELDS = {
    "name": "Tên",
    "location": "Nơi ở hiện tại",
    "profession": "Nghề nghiệp hiện tại",
    "response_style": "Style trả lời mong muốn",
    "interests": "Mối quan tâm kỹ thuật",
    "favorite_drink": "Đồ uống yêu thích",
    "favorite_food": "Món ăn yêu thích",
    "pet": "Thú cưng",
}
_FIELD_KEYS = {f"- {label}": key for key, label in PROFILE_FIELDS.items()}


def _parse_fact_line(line: str) -> tuple[str | None, str]:
    label, separator, value = line.partition(": ")
    return _FIELD_KEYS.get(label) if separator else None, value.strip()


def read_profile_facts(markdown: str) -> dict[str, str]:
    """Read structured facts shared by User.md and compact summaries."""
    facts: dict[str, str] = {}
    for line in markdown.splitlines():
        key, value = _parse_fact_line(line)
        if key is not None and value:
            facts[key] = value
    return facts


_SUBJECT = r"(?:mình|tôi|tớ|em)"
_CURRENT = r"(?:(?:hiện(?: tại)?|bây giờ|giờ|đang|vẫn|mới) )*"
_CLAUSE = r"(?:^|(?<=[,:;])|\bvà )\s*"
_RESIDENCE_VERB = r"(?:sinh sống|sống|định cư) (?:ở|tại)"
_LOCATION_CORRECTION = re.compile(
    rf"\b{_SUBJECT} không còn (?:{_RESIDENCE_VERB}|ở) [^,;.!?]+?"
    rf"(?: nữa)?(?:\s*,\s*(?:mà )?| mà ){_CURRENT}(?:{_SUBJECT} )?{_CURRENT}"
    rf"chuyển (?:sang|đến|tới) (?!làm\b|học\b|dùng\b)(?:{_RESIDENCE_VERB} )?",
    re.IGNORECASE,
)
_PATTERN_SOURCES = {
    "name": rf"\b(?:{_SUBJECT} tên(?: là)?|tên (?:của )?{_SUBJECT} là) ",
    "location": (
        rf"{_LOCATION_CORRECTION.pattern}"
        rf"|\b{_SUBJECT} {_CURRENT}(?:(?:chuyển (?:sang|đến|tới) )?{_RESIDENCE_VERB}"
        rf"|chuyển đến|chuyển tới) "
        rf"|\b(?P<bare_stay>{_SUBJECT} {_CURRENT}ở) "
        rf"|\b{_SUBJECT} (?:(?:đã|vừa|mới) )?chuyển từ [^,;.!?]+? (?:sang|đến|tới) "
        rf"|{_CLAUSE}(?:(?:hiện(?: tại)?|giờ|bây giờ) )+(?:(?:sống )?ở|chuyển (?:đến|tới)) "
        r"|\b(?:nữa mà|mà giờ) chuyển (?:sang sống ở|đến|tới) "
        r"|\bnơi ở (?:hiện tại )?(?:đã cập nhật|đã đổi|đã chuyển) từ [^,;]+? sang "
    ),
    "profession": (
        rf"\b{_SUBJECT} {_CURRENT}(?:làm(?: công việc| nghề)?|chuyển sang(?: làm)?) "
        r"|\b(?:nghề(?: nghiệp)?|công việc)(?: hiện tại| của mình| của tôi)? (?:thì )?(?:vẫn )?là "
        rf"|{_CLAUSE}(?:(?:giờ|bây giờ|hiện tại|vẫn|đang) )+(?:chuyển sang(?: làm)?|làm(?: nghề)?) "
        r"|\b(?:nữa mà|mà giờ) chuyển sang làm "
    ),
    "response_style": (
        r"\b(?:muốn|thích) (?:bạn )?(?:trả lời|câu trả lời|style trả lời) "
        r"|\b(?:hãy|nên) trả lời |\bstyle trả lời (?:cũng )?(?:vẫn )?giữ nguyên:\s*"
    ),
    "interests": rf"\b{_SUBJECT} (?:(?:vẫn|đang) )*(?:thích|quan tâm(?: nhiều)? đến) (?!câu trả lời |cách giải thích )",
    "favorite_drink": rf"\b(?:đồ uống yêu thích(?: của {_SUBJECT})? là|{_SUBJECT} thích uống) ",
    "favorite_food": rf"\b(?:món ăn yêu thích(?: của {_SUBJECT})? là|{_SUBJECT} thích ăn) ",
    "pet": rf"\b(?:{_SUBJECT} {_CURRENT}nuôi|thú cưng(?: của {_SUBJECT})? là) ",
}
_PATTERNS = {key: re.compile(pattern, re.IGNORECASE) for key, pattern in _PATTERN_SOURCES.items()}

_QUESTION = re.compile(
    r"\?|\b(?:phải không|đúng không|được không|là gì|tên gì|"
    r"ở đâu|nghề gì|nhắc lại|hỏi lại|nhớ lại)\b"
    r"|\s(?:à|hả|ư|nhỉ|chứ)[.!…]*$",
    re.IGNORECASE,
)
_UNCERTAIN_PREFIX = re.compile(
    r"(?:^|[:,;])\s*(?:nếu|giả sử|có thể|có lúc|tạm thời)\b[^.;]*$"
    r"|\b(?:đùa(?: rằng| là)?|hay là|định|muốn|sẽ|từng|đã từng|không(?: còn)?)\s*$",
    re.IGNORECASE,
)
_VALUE_END = re.compile(
    r"[;!?]|\b(?:chứ|nhưng|mặc dù|dù|trong giai đoạn|mỗi ngày|"
    r"và (?:(?:mình|tôi|tớ|em) |(?:(?:đang|vẫn|hiện) )?(?:làm|sống|ở) ))\b",
    re.IGNORECASE,
)
_CONTEXT_END = re.compile(r"\b(?:để|cho|với) ", re.IGNORECASE)
_NOISE_VALUE = re.compile(
    r"^(?:việc|bài|báo cáo|nghề gì|gì|đâu|đó|đây|nhà)\b"
    r"|\b(?:đi họp|đi công tác|công tác ở|du lịch|chuyến đi|chỉ là (?:câu )?đùa)\b",
    re.IGNORECASE,
)
_JOKE_SUFFIX = re.compile(
    rf"^,?\s*(?:(?:đó )?chỉ là (?:một )?(?:câu )?đùa|(?:{_SUBJECT} )?chỉ đùa)\b",
    re.IGNORECASE,
)
_VISIT = re.compile(
    r"\b(?:đi công tác|ghé thăm|để (?:đi )?(?:họp|thăm|du lịch|gặp (?:khách|đối tác)|"
    r"(?:dự|tham dự|tham gia) (?:hội thảo|hội nghị|sự kiện)))\b",
    re.IGNORECASE,
)
_SHORT_STAY = r"(?:hôm nay|hôm qua|sáng nay|chiều nay|tối nay|cuối tuần này)"
_SHORT_STAY_PREFIX = re.compile(rf"(?:^|[,;])\s*{_SHORT_STAY}\s*$", re.IGNORECASE)
_SHORT_STAY_SUFFIX = re.compile(rf"\b{_SHORT_STAY}[.!…]*$", re.IGNORECASE)
_RESIDENCE = re.compile(r"^(?:(?:sinh )?sống|định cư|chuyển (?:đến|tới))\b", re.IGNORECASE)
_RELATIVE_FEEDBACK = re.compile(r"^còn .+ hơn$", re.IGNORECASE)
_BRIEF_BULLETS = re.compile(r"\bbullet ngắn\b(?! gọn)", re.IGNORECASE)


def estimate_tokens(text: str) -> int:
    """Estimate one token per four normalized characters, rounded up."""
    return (len(normalize_text(text)) + 3) // 4


@dataclass
class UserProfileStore:
    """Store one UTF-8 User.md per user beneath root_dir."""

    root_dir: Path

    def path_for(self, user_id: str) -> Path:
        # A digest also keeps distinct IDs separate on case-insensitive filesystems.
        directory = hashlib.sha256(user_id.encode("utf-8")).hexdigest()
        path = self.root_dir / directory / "User.md"
        expected = self.root_dir.resolve() / directory / "User.md"
        if path.resolve() != expected:
            raise ValueError("Profile path must stay in its dedicated user directory")
        return path

    def read_text(self, user_id: str) -> str:
        try:
            return self.path_for(user_id).read_bytes().decode("utf-8")
        except FileNotFoundError:
            return ""

    def write_text(self, user_id: str, content: str) -> Path:
        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
            pending = Path(temporary.name)
            try:
                temporary.write(content.encode("utf-8"))
                temporary.close()
                pending.replace(path)
            finally:
                pending.unlink(missing_ok=True)
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        if not search_text:
            return False
        current = self.read_text(user_id)
        updated = current.replace(search_text, replacement, 1)
        if updated == current:
            return False
        self.write_text(user_id, updated)
        return True

    def file_size(self, user_id: str) -> int:
        try:
            return self.path_for(user_id).stat().st_size
        except FileNotFoundError:
            return 0

    def upsert_facts(self, user_id: str, updates: dict[str, str]) -> None:
        """Replace updated fields while preserving unrelated Markdown."""
        if not updates:
            return

        original = self.read_text(user_id)
        markdown = original or "# User.md\n\n"
        pending = updates.copy()
        lines: list[str] = []
        for line in markdown.splitlines(keepends=True):
            key, _ = _parse_fact_line(line)
            if key is None or key not in updates:
                lines.append(line)
            elif key in pending:
                ending = line[len(line.rstrip("\r\n")):]
                lines.append(f"- {PROFILE_FIELDS[key]}: {pending.pop(key)}{ending}")

        updated = "".join(lines)
        if pending:
            if not updated.endswith("\n"):
                updated += "\n"
            for key, value in pending.items():
                updated += f"- {PROFILE_FIELDS[key]}: {value}\n"
        if updated != original:
            self.write_text(user_id, updated)


def extract_profile_updates(message: str) -> dict[str, str]:
    """Collect explicit Vietnamese profile facts in order of mention."""
    updates: dict[str, str] = {}
    for sentence in split_sentences(message):
        if _QUESTION.search(sentence):
            continue
        location_correction = _LOCATION_CORRECTION.search(sentence)
        for field_name, pattern in _PATTERNS.items():
            for match in pattern.finditer(sentence):
                prefix = sentence[:match.start()]
                if _UNCERTAIN_PREFIX.search(prefix):
                    continue
                remainder = sentence[match.end():]
                if field_name == "profession":
                    if _RESIDENCE.match(remainder) or (
                        location_correction
                        and location_correction.start() <= match.start() < location_correction.end()
                    ):
                        continue
                if field_name == "location":
                    location_clause = remainder.split(",", 1)[0]
                    if _VISIT.search(location_clause) or (
                        match.lastgroup == "bare_stay"
                        and (_SHORT_STAY_PREFIX.search(prefix) or _SHORT_STAY_SUFFIX.search(location_clause))
                    ):
                        continue
                value = _VALUE_END.split(remainder, maxsplit=1)[0]
                if field_name not in {"interests", "response_style"}:
                    value = value.split(",", 1)[0]
                if _JOKE_SUFFIX.match(remainder[len(value):]):
                    continue
                if field_name in {"location", "profession"}:
                    value = _CONTEXT_END.split(value, maxsplit=1)[0]
                value = value.strip(" .,!?:;\"“”")
                if field_name == "response_style":
                    if _RELATIVE_FEEDBACK.match(value):
                        continue
                    value = _BRIEF_BULLETS.sub(lambda match: match.group() + " gọn", value)
                if value and len(value) <= 140 and not _NOISE_VALUE.search(value):
                    updates[field_name] = value
    return updates


_EXCERPT_PREFIX = "- Bối cảnh: "


def _merge_summary(
    previous: str, messages: list[dict[str, str]], max_items: int
) -> str:
    facts: dict[str, str] = {}
    excerpts: dict[str, None] = {}
    for line in previous.splitlines():
        key, value = _parse_fact_line(line)
        if key is None:
            excerpts[line.removeprefix(_EXCERPT_PREFIX)] = None
        else:
            facts[key] = value

    for message in messages:
        content = message["content"]
        updates = extract_profile_updates(content) if message["role"] == "user" else {}
        if updates:
            facts.update(updates)
            continue
        sentences = split_sentences(content)
        if sentences:
            excerpt = " ".join(sentences[0].split()[:12])
            if len(excerpt) > 72:
                excerpt = excerpt[:71].rstrip() + "…"
            excerpts.pop(excerpt, None)
            excerpts[excerpt] = None

    lines = [f"- {label}: {facts[key]}" for key, label in PROFILE_FIELDS.items() if key in facts]
    if max_items > 0:
        lines.extend(f"{_EXCERPT_PREFIX}{excerpt}" for excerpt in list(excerpts)[-max_items:])
    return "\n".join(lines)


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """Retain structured user facts and up to max_items brief context excerpts."""
    return _merge_summary("", messages, max_items)


class ThreadContext(TypedDict):
    messages: list[dict[str, str]]
    summary: str
    compactions: int


@dataclass
class CompactMemoryManager:
    """Keep recent messages intact and compact older history separately per thread."""

    threshold_tokens: int
    keep_messages: int
    state: dict[str, ThreadContext] = field(default_factory=dict)

    def append(self, thread_id: str, role: str, content: str) -> None:
        self._append(thread_id, role, content, max(0, self.keep_messages))

    def append_current_user(self, thread_id: str, content: str) -> None:
        """Keep the active user message intact until the turn has been measured."""
        self._append(thread_id, "user", content, max(1, self.keep_messages))

    def _append(self, thread_id: str, role: str, content: str, keep: int) -> None:
        thread = self.context(thread_id)
        self.state[thread_id] = thread
        messages = thread["messages"]
        messages.append({"role": role, "content": content})

        older_count = len(messages) - keep
        if older_count <= 0:
            return
        tokens = estimate_tokens(thread["summary"]) + sum(
            estimate_tokens(message["content"]) for message in messages
        )
        if tokens <= self.threshold_tokens:
            return

        thread["summary"] = _merge_summary(thread["summary"], messages[:older_count], max_items=6)
        thread["messages"] = messages[older_count:]
        thread["compactions"] += 1

    def context(self, thread_id: str) -> ThreadContext:
        return self.state.get(thread_id, {"messages": [], "summary": "", "compactions": 0})

    def compaction_count(self, thread_id: str) -> int:
        return self.context(thread_id)["compactions"]
