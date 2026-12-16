"""Tests for agents/planner.py. Run: python -m pytest -q"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents.planner import MAX_SUBQUESTIONS, Planner
from core.contracts import Complexity, Message, Plan, Status
from core.fakes import sample_state
from core.llm import FakeLLM, LLMError


def plan_json(complexity, texts, plan="search", summary="ok"):
    return json.dumps({"complexity": complexity, "retrieval_plan": plan, "summary": summary,
                       "subquestions": [{"id": f"x{i}", "text": t} for i, t in enumerate(texts)]})


def run_planner(reply, question="Can you stack Draw Two in UNO?", history=None):
    llm = FakeLLM([reply])
    result = Planner(llm=llm).run(sample_state(question, history))
    return result, llm


def test_simple_question():
    result, _ = run_planner(plan_json("simple", ["Can you stack Draw Two in UNO?"]))
    assert result.status == Status.OK
    plan = result.output
    assert isinstance(plan, Plan)
    assert plan.complexity == Complexity.SIMPLE
    assert [s.id for s in plan.subquestions] == ["sq1"]


def test_simple_always_uses_the_question_itself():
    result, _ = run_planner(plan_json("simple", ["something the LLM invented"]),
                            question="How do I win Connect 4?")
    assert result.output.subquestions[0].text == "How do I win Connect 4?"


def test_complex_question_is_split():
    q = "Compare going to jail in Monopoly with the penalties in UNO"
    result, _ = run_planner(plan_json("complex", ["How does jail work in Monopoly?",
                                                  "What penalties exist in UNO?"]), question=q)
    plan = result.output
    assert plan.complexity == Complexity.COMPLEX
    assert [s.id for s in plan.subquestions] == ["sq1", "sq2"]
    assert not any(s.answered for s in plan.subquestions)


def test_complex_with_one_subquestion_becomes_simple():
    result, _ = run_planner(plan_json("complex", ["only one part"]), question="the question")
    assert result.output.complexity == Complexity.SIMPLE
    assert result.output.subquestions[0].text == "the question"


def test_duplicates_and_empty_subquestions_removed():
    result, _ = run_planner(plan_json("complex", ["A rule", "a rule", "  ", "B rule"]))
    assert [s.text for s in result.output.subquestions] == ["A rule", "B rule"]


def test_subquestions_are_capped():
    texts = [f"part {i}" for i in range(10)]
    result, _ = run_planner(plan_json("complex", texts))
    assert len(result.output.subquestions) == MAX_SUBQUESTIONS


def test_missing_summary_and_plan_get_defaults():
    reply = json.dumps({"complexity": "simple", "retrieval_plan": "", "summary": "",
                        "subquestions": [{"id": "a", "text": "q"}]})
    result, _ = run_planner(reply)
    assert result.output.summary
    assert result.output.retrieval_plan


def test_invalid_json_falls_back_to_simple_plan():
    result, _ = run_planner("not json", question="How many cards in UNO?")
    assert result.status == Status.OK
    assert result.output.complexity == Complexity.SIMPLE
    assert result.output.subquestions[0].text == "How many cards in UNO?"
    assert "fallback" in result.output.summary.lower()


def test_uses_resolved_question_and_history():
    state = sample_state("and diagonally?", [Message(role="user", content="How do I win Connect 4?")])
    state.resolved_question = "Can you win Connect 4 diagonally?"
    llm = FakeLLM([plan_json("simple", ["x"])])
    result = Planner(llm=llm).run(state)
    prompt = llm.prompts[0][-1]["content"]
    assert "Connect 4" in prompt and "diagonally" in prompt
    assert result.output.subquestions[0].text == "Can you win Connect 4 diagonally?"


def test_empty_question_is_an_error():
    result, llm = run_planner("{}", question="   ")
    assert result.status == Status.ERROR
    assert llm.calls == 0


def test_llm_failure_becomes_error_result():
    class Broken(FakeLLM):
        def _chat(self, *a, **k):
            raise LLMError("HTTP 429")

    result = Planner(llm=Broken()).run(sample_state("hi"))
    assert result.status == Status.ERROR
    assert "429" in result.error
