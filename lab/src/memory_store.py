from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import NamedTemporaryFile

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

_SUBJECT = r"(?:mình|tôi|tớ|em)"
_CURRENT = r"(?:(?:hiện(?: tại)?|bây giờ|giờ|đang|vẫn|mới) )*"
_CLAUSE = r"(?:^|(?<=[,:;])|\bvà )\s*"
_PATTERNS = {
    "name": rf"\b(?:{_SUBJECT} tên(?: là)?|tên (?:của )?{_SUBJECT} là) ",
    "location": (
        rf"\b{_SUBJECT} {_CURRENT}(?:(?:chuyển (?:sang|đến|tới) )?(?:sinh sống|sống|định cư) (?:ở|tại)"
        rf"|chuyển đến|chuyển tới|ở) "
        rf"|{_CLAUSE}(?:(?:hiện(?: tại)?|giờ|bây giờ) )+(?:(?:sống )?ở|chuyển (?:đến|tới)) "
        r"|\b(?:nữa mà|mà giờ) chuyển (?:sang sống ở|đến|tới) "
        r"|\bnơi ở (?:hiện tại )?(?:đã cập nhật|đã đổi|đã chuyển) từ [^,;]+? sang "
    ),
    "profession": (
        rf"\b{_SUBJECT} {_CURRENT}(?:làm(?: công việc| nghề)?|chuyển sang(?: làm)?) "
        r"|\b(?:nghề(?: nghiệp)?|công việc)(?: hiện tại| của mình| của tôi)? (?:thì )?(?:vẫn )?là "
        rf"|{_CLAUSE}(?:(?:giờ|bây giờ|hiện tại|vẫn|đang) )+(?:chuyển sang(?: làm)?|làm(?: nghề)?) "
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
_PATTERNS = {key: re.compile(pattern, re.IGNORECASE) for key, pattern in _PATTERNS.items()}

_QUESTION = re.compile(
    r"\?|\b(?:phải không|đúng không|được không|là gì|tên gì|"
    r"ở đâu|nghề gì|nhắc lại|hỏi lại|nhớ lại)\b",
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
_JOKE_SUFFIX = re.compile(r"^,?\s*(?:đó )?chỉ là (?:một )?(?:câu )?đùa\b", re.IGNORECASE)
_VISIT = re.compile(r"\b(?:để (?:đi )?họp|để gặp (?:khách|đối tác)|đi công tác)\b", re.IGNORECASE)
_RESIDENCE = re.compile(r"^(?:(?:sinh )?sống|định cư|chuyển (?:đến|tới))\b", re.IGNORECASE)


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


def extract_profile_updates(message: str) -> dict[str, str]:
    """Collect explicit Vietnamese profile facts in order of mention."""
    updates: dict[str, str] = {}
    for sentence in split_sentences(message):
        if _QUESTION.search(sentence):
            continue
        for field_name, pattern in _PATTERNS.items():
            for match in pattern.finditer(sentence):
                if _UNCERTAIN_PREFIX.search(sentence[:match.start()]):
                    continue
                remainder = sentence[match.end():]
                if field_name == "profession" and _RESIDENCE.match(remainder):
                    continue
                if field_name == "location" and _VISIT.search(remainder.split(",", 1)[0]):
                    continue
                value = _VALUE_END.split(remainder, maxsplit=1)[0]
                if field_name not in {"interests", "response_style"}:
                    value = value.split(",", 1)[0]
                if _JOKE_SUFFIX.match(remainder[len(value):]):
                    continue
                if field_name in {"location", "profession"}:
                    value = _CONTEXT_END.split(value, maxsplit=1)[0]
                value = value.strip(" .,!?:;\"“”")
                if value and len(value) <= 140 and not _NOISE_VALUE.search(value):
                    updates[field_name] = value
    return updates


_EXCERPT_PREFIX = "- Bối cảnh: "


def _merge_summary(
    previous: str, messages: list[dict[str, str]], max_items: int
) -> str:
    prefixes = {f"- {label}: ": key for key, label in PROFILE_FIELDS.items()}
    facts: dict[str, str] = {}
    excerpts: dict[str, None] = {}
    for line in previous.splitlines():
        label, separator, value = line.partition(": ")
        key = prefixes.get(label + separator)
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


@dataclass
class CompactMemoryManager:
    """Keep recent messages intact and compact older history separately per thread."""

    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)

    def append(self, thread_id: str, role: str, content: str) -> None:
        thread = self.context(thread_id)
        self.state[thread_id] = thread
        messages = thread["messages"]
        messages.append({"role": role, "content": content})

        older_count = len(messages) - max(0, self.keep_messages)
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

    def context(self, thread_id: str) -> dict[str, object]:
        return self.state.get(thread_id, {"messages": [], "summary": "", "compactions": 0})

    def compaction_count(self, thread_id: str) -> int:
        return self.context(thread_id)["compactions"]
