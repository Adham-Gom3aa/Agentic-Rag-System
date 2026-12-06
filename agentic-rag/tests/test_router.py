"""Tests for agents/router.py. Run: python -m pytest -q"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents.router import DEFAULT_CLARIFICATION, Router
from core.contracts import Message, Route, RouteDecision, Status
from core.fakes import sample_state
from core.llm import FakeLLM


def run_router(reply: str, question: str = "Can you stack Draw Two in UNO?", history=None):
    llm = FakeLLM([reply])
    result = Router(llm=llm).run(sample_state(question, history))
    return result, llm


def test_knowledge_route():
    result, _ = run_router('{"route": "knowledge", "summary": "Asks about UNO rules"}')
    assert result.status == Status.OK
    assert isinstance(result.output, RouteDecision)
    assert result.output.route == Route.KNOWLEDGE
    assert result.output.clarification_question is None


def test_general_route():
    result, _ = run_router('{"route": "general", "summary": "Not about game rules"}',
                           question="What is the capital of France?")
    assert result.output.route == Route.GENERAL


def test_clarify_keeps_question():
    result, _ = run_router('{"route": "clarify", "summary": "Too vague", '
                           '"clarification_question": "Which game do you mean?"}',
                           question="Can I do that?")
    assert result.output.route == Route.CLARIFY
    assert result.output.clarification_question == "Which game do you mean?"


def test_clarify_without_question_gets_default():
    result, _ = run_router('{"route": "clarify", "summary": "Too vague"}', question="how many?")
    assert result.output.clarification_question == DEFAULT_CLARIFICATION


def test_non_clarify_drops_clarification_question():
    result, _ = run_router('{"route": "knowledge", "summary": "ok", "clarification_question": "why?"}')
    assert result.output.clarification_question is None


def test_empty_question_does_not_call_llm():
    result, llm = run_router("{}", question="   ")
    assert result.output.route == Route.CLARIFY
    assert result.output.clarification_question
    assert llm.calls == 0


def test_invalid_json_falls_back_to_knowledge():
    result, _ = run_router("this is not json at all")
    assert result.status == Status.OK
    assert result.output.route == Route.KNOWLEDGE
    assert "fallback" in result.output.summary.lower()


def test_invalid_route_value_falls_back_to_knowledge():
    result, _ = run_router('{"route": "maybe", "summary": "x"}')
    assert result.output.route == Route.KNOWLEDGE


def test_history_is_sent_to_llm():
    history = [Message(role="user", content="How do I win at Connect 4?"),
               Message(role="assistant", content="Get four in a row.")]
    _, llm = run_router('{"route": "knowledge", "summary": "follow-up"}',
                        question="and diagonally?", history=history)
    prompt = llm.prompts[0][-1]["content"]
    assert "Connect 4" in prompt and "and diagonally?" in prompt


def test_llm_failure_becomes_error_result():
    from core.llm import LLMError

    class Broken(FakeLLM):
        def _chat(self, *a, **k):
            raise LLMError("HTTP 429")

    result = Router(llm=Broken()).run(sample_state("hi"))
    assert result.status == Status.ERROR
    assert "429" in result.error
