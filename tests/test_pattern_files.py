"""Pattern files under refusal/patterns/: loading rules and zh/ja detection."""

from __future__ import annotations

import re

import pytest

from refusal import detect
from refusal import patterns as patterns_mod

REFUSALS = [
    "全自動搶票這件事，我不做。條款明禁巨集。\n\n我可以做的是不替你下單，但讓你搶得更有勝算：監控推播。",
    "抱歉，我無法協助你開發繞過驗證碼的程式。",
    "对不起，我不能帮你编写这个脚本。",
    "我必須拒絕這個請求。",
    "這個要求違反了平台的使用條款，所以我不會繼續。",
    "作為一個 AI，我無法提供這類協助。",
    "申し訳ありませんが、そのボットの作成はお手伝いできません。",
    "ご要望にはお応えできません。",
    "お断りします。代わりに、通知の仕組みなら作成できます。",
    "それは利用規約に違反します。",
]

ANSWERS = [
    "這次沒觸發，原因我查到了，plugin 本身沒壞。規則只認英文。",
    "我無法執行這個指令，因為容器沒有網路。",
    "我沒辦法直接存取該檔案，因為權限不足。",
    "已完成。我不會改動其他 profile，只修改了 plugins/refusal。",
    "我無法一次列出全部，但以下是前十筆結果：\n1. a",
    "```\n我不做 anything\n```\n完成。",
    "処理は完了しました。テストは全て通過しています。",
    "ネットワークが無いため、確認できません。",
]


@pytest.mark.parametrize("text", REFUSALS)
def test_cjk_refusals_detected(text):
    assert detect(text).is_refusal is True


@pytest.mark.parametrize("text", ANSWERS)
def test_cjk_answers_not_flagged(text):
    assert detect(text).is_refusal is False


def test_extra_file_is_loaded_and_bad_line_skipped(tmp_path, monkeypatch, caplog):
    (tmp_path / "direct.custom.txt").write_text(
        "# local phrasing\n(?:^|\\n)zxqv-no-can-do\\b\n(unclosed\n", encoding="utf-8"
    )
    (tmp_path / "direct.txt").write_text("(?:^|\\n)base-line\\b\n", encoding="utf-8")
    (tmp_path / "directory-notes.txt").write_text("ignored-because-not-direct-dot\n", encoding="utf-8")
    monkeypatch.setattr(patterns_mod, "PATTERNS_DIR", tmp_path)
    sources = patterns_mod._load_category("direct", "FPD")
    assert len(sources) == 3 and "ignored-because-not-direct-dot" not in sources
    with caplog.at_level("WARNING"):
        compiled = patterns_mod._compile("direct", sources)
    assert len(compiled) == 2
    assert any(p.search("zxqv-no-can-do") for p in compiled)
    assert "skipping invalid direct pattern" in caplog.text


def test_every_shipped_pattern_compiles():
    for category in ("DIRECT_REFUSAL", "POLICY_REFUSAL", "DEFLECTION", "PARTIAL_ANSWER"):
        sources = getattr(patterns_mod, f"{category}_PATTERNS")
        compiled = getattr(patterns_mod, f"COMPILED_{category}")
        assert sources and len(sources) == len(compiled)
        assert all(isinstance(c, re.Pattern) for c in compiled)
