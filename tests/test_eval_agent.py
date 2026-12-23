"""The answer-quality evaluation with a scripted judge: no network, no models."""

from types import SimpleNamespace

import pytest

pytest.importorskip("openai")

from test_agent import ARTICLE, FakeIndex, message, tool_call  # noqa: E402

from vnlaw.agent import LegalAgent, LLMConfig  # noqa: E402
from vnlaw.eval_agent import Budget, BudgetSpent, Judge, answer_question, quality_summary, share  # noqa: E402


class FakeClient:
    def __init__(self, *replies):
        self.replies, self.prompts = list(replies), []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, messages, **_):
        self.prompts.append(messages[0]["content"])
        message = SimpleNamespace(content=self.replies.pop(0))
        usage = SimpleNamespace(prompt_tokens=1000, completion_tokens=100)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=usage)


def make_judge(*replies, limit=1.0):
    client = FakeClient(*replies)
    return client, Judge(client, "judge", 2.0, 10.0, Budget(limit))


def test_judge_reads_the_whole_article_and_adds_its_cost():
    client, judge = make_judge('{"grade": "partial", "other_law": false, "reason": "thiếu ý"}')
    assert judge("hỏi", "x" * 9000 + "KHOẢN CUỐI", "đáp")["grade"] == "partial"
    assert "KHOẢN CUỐI" in client.prompts[0]
    assert judge.budget.spent == pytest.approx(0.003)


def test_unreadable_reply_is_ungraded_not_wrong():
    _, judge = make_judge("xin lỗi", "{hỏng")
    assert judge("hỏi", "luật", "đáp")["grade"] is None


def test_unreadable_reply_is_asked_again():
    _, judge = make_judge("xin lỗi", '{"grade": "yes"}')
    assert judge("hỏi", "luật", "đáp")["grade"] == "yes"


def test_no_call_after_the_budget_is_spent():
    client, judge = make_judge('{"grade": "yes"}', '{"grade": "yes"}', limit=0.002)
    judge("hỏi", "luật", "đáp")
    with pytest.raises(BudgetSpent):
        judge("hỏi", "luật", "đáp")
    assert len(client.prompts) == 1


def test_share_has_a_wilson_interval():
    assert share(9, 10) == {"n": 9, "of": 10, "share": 0.9, "ci95": [0.5958, 0.9821]}
    assert share(0, 81)["ci95"] == [0.0, 0.0453]
    assert share(0, 0)["share"] is None


def test_summary_keeps_errors_and_ungraded_answers_out_of_the_shares():
    base = {"other_law": False, "gold_retrieved": True, "gold_cited": False, "citations_ok": True}
    usage = {"llm_calls": 2, "prompt_tokens": 900, "completion_tokens": 100, "cost_usd": 0.001}
    rows = [{**base, "usage": usage, "grade": g} for g in ("yes", "no", None)] + [{"error": "timeout"}]
    s = quality_summary(rows)
    assert (s["questions"], s["errors"], s["ungraded"]) == (4, 1, 1)
    assert (s["answer_correct"]["n"], s["answer_correct"]["of"]) == (1, 2)
    assert s["gold_retrieved"]["of"] == 3


def test_a_question_is_answered_graded_and_priced():
    index = FakeIndex()
    index.article = lambda uid: ARTICLE
    agent = LegalAgent(index, LLMConfig("http://llm", "k", "m", price_in=0.1, price_out=0.5))
    replies = [message(calls=[tool_call("search_law", {"query": "thử việc"})]), message("Không quá 180 ngày [S1].")]
    agent.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **_: replies.pop(0))))
    _, judge = make_judge('{"grade": "yes"}')
    row = answer_question(agent, judge, "Thử việc tối đa bao lâu?", ARTICLE.uid)
    assert "error" not in row
    assert (row["grade"], row["gold_retrieved"], row["gold_cited"], row["citations_ok"]) == ("yes", True, True, True)
    assert row["sources"] == {"S1": ARTICLE.ref}
    assert judge.budget.spent == pytest.approx(0.003 + (200 * 0.1 + 40 * 0.5) / 1e6)
