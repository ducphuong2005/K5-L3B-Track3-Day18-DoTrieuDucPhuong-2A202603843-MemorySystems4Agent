from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import LabConfig, load_config
from memory_store import CompactMemoryManager, UserProfileStore, estimate_tokens, read_profile_facts


def make_config(tmp_path: Path) -> LabConfig:
    """Give each test an isolated offline state and a low compact threshold."""
    return replace(
        load_config(tmp_path),
        state_dir=tmp_path / "state",
        compact_threshold_tokens=80,
        compact_keep_messages=2,
        live_mode=False,
    )


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    store = UserProfileStore(tmp_path / "profiles")
    assert store.read_text("phuong") == ""

    path = store.write_text("phuong", "Sở thích: trà sen\nGhi chú: trà sen")
    store.write_text("ngoc", "Sở thích: trà gừng")
    assert path.name == "User.md"
    assert path.read_text(encoding="utf-8") == "Sở thích: trà sen\nGhi chú: trà sen"

    assert store.edit_text("phuong", "trà sen", "trà nhài")
    assert not store.edit_text("phuong", "cà phê", "trà")
    reopened = UserProfileStore(tmp_path / "profiles")
    assert reopened.read_text("phuong") == "Sở thích: trà nhài\nGhi chú: trà sen"
    assert reopened.read_text("ngoc") == "Sở thích: trà gừng"
    assert reopened.file_size("phuong") == len(path.read_bytes())


def test_compact_trigger(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    memory = CompactMemoryManager(config.compact_threshold_tokens, config.compact_keep_messages)
    memory.append("lab", "user", "Mình tên là Gia Hân.")
    assert memory.compaction_count("lab") == 0

    for index in range(8):
        memory.append("lab", "user", "Bối cảnh buổi thực hành. " * 24 + str(index))

    recent = [
        {"role": "user", "content": "Mình đã lưu bản nháp."},
        {"role": "assistant", "content": "Đã ghi nhận."},
    ]
    for message in recent:
        memory.append("lab", message["role"], message["content"])

    context = memory.context("lab")
    assert context["messages"] == recent
    summary = context["summary"]
    assert isinstance(summary, str)
    assert "Gia Hân" in summary
    assert context["compactions"] == memory.compaction_count("lab") >= 2
    assert memory.context("new") == {"messages": [], "summary": "", "compactions": 0}


def test_cross_session_recall(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    baseline = BaselineAgent(config, force_offline=True)
    advanced = AdvancedAgent(config, force_offline=True)
    introduction = "Mình tên là Gia Hân. Mình sống ở Quy Nhơn. Tôi làm giáo viên."
    question = "Tên mình là gì, hiện tại mình ở đâu và làm nghề gì?"

    for agent in (baseline, advanced):
        agent.reply("learner", "intro", introduction)
        other = agent.reply("visitor", "intro", question)
        assert "Gia Hân" not in other["response"]
        assert other["prompt_tokens"] == estimate_tokens(question)
    assert "Gia Hân" in baseline.reply("learner", "intro", question)["response"]
    assert "Gia Hân" not in baseline.reply("learner", "new", question)["response"]

    advanced.reply("learner", "move", "Mình đã chuyển từ Quy Nhơn sang Hải Phòng.")
    assert read_profile_facts(advanced.profile_store.read_text("learner"))["location"] == "Hải Phòng"
    advanced.reply("learner", "move", "Tôi không còn sống ở Hải Phòng mà chuyển sang Hà Giang.")
    assert read_profile_facts(advanced.profile_store.read_text("learner"))["location"] == "Hà Giang"
    advanced.reply("learner", "move", "Tôi không còn sống ở Hà Giang nữa, giờ tôi chuyển sang Hà Tĩnh.")
    assert read_profile_facts(advanced.profile_store.read_text("learner"))["profession"] == "giáo viên"
    advanced.reply("learner", "move", "Tôi không còn làm giáo viên nữa mà chuyển sang làm lập trình viên.")
    corrected_profile = advanced.profile_store.read_text("learner")
    assert read_profile_facts(corrected_profile) == {
        "name": "Gia Hân",
        "location": "Hà Tĩnh",
        "profession": "lập trình viên",
    }
    for noise in (
        "Mình sống ở Huế à",
        "Hôm nay mình ở Huế để thăm gia đình.",
        "Hôm nay mình ở Huế.",
        "Mình ở Huế hôm nay.",
        "Tuần này mình đang ở Ninh Bình để dự hội thảo.",
        "Mình làm kế toán, mình chỉ đùa thôi.",
    ):
        advanced.reply("learner", "move", noise)
        assert advanced.profile_store.read_text("learner") == corrected_profile

    restarted = AdvancedAgent(config, force_offline=True)
    answer = restarted.reply("learner", "new", question)["response"]
    for expected in ("Gia Hân", "Hà Tĩnh", "lập trình viên"):
        assert expected in answer
    for stale in ("Quy Nhơn", "Hải Phòng", "Hà Giang", "giáo viên", "Huế", "Ninh Bình", "kế toán"):
        assert stale not in answer
    assert "Gia Hân" not in restarted.reply("visitor", "new", question)["response"]
    assert restarted.memory_file_size("visitor") == 0


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    baseline = BaselineAgent(config, force_offline=True)
    advanced = AdvancedAgent(config, force_offline=True)

    for index in range(16):
        message = "Nhật ký kiểm tra hệ thống và mô tả bối cảnh triển khai. " * 18 + str(index)
        baseline.reply("reader", "long", message)
        advanced.reply("reader", "long", message)

    assert advanced.compaction_count("long") > 0
    assert baseline.compaction_count("long") == 0
    assert advanced.token_usage("long") == baseline.token_usage("long") > 0
    assert 0 < advanced.prompt_token_usage("long") < baseline.prompt_token_usage("long")
