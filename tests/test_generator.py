"""Tests for agents/generator.py (M6).  Run:  python -m pytest tests/test_generator.py -q"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents.generator import (GENERAL_NOTE, Generator, build_citations, claim_for, clean_citations)
from core.contracts import (AgentName, Answer, Complexity, Grade, Message, Plan, Route,
                            RouteDecision, Status, SubQuestion, Verdict, Verification)
from core.fakes import sample_chunks, sample_scored_chunks, sample_state
from core.llm import FakeLLM, LLMError
from core.state import apply_result

CH = {c.chunk_id: c for c in sample_chunks()}
IDS = list(CH)                       # doc_uno_c0000 (Draw Two), doc_uno_c0001 (Wild Draw Four), ...


def knowledge_state(question="Can you stack Draw Two cards in UNO?", accepted=None, history=None):
    state = sample_state(question, history)
    state.route = RouteDecision(Route.KNOWLEDGE, "rules question")
    state.evidence = sample_scored_chunks("draw two")
    ids = IDS[:2] if accepted is None else accepted
    state.grade = Grade(True, ids, [])
    return state


def gen(*replies):
    llm = FakeLLM(list(replies))
    return Generator(llm=llm), llm


# ---- knowledge path ---------------------------------------------------------------

def test_grounded_answer_with_citations():
    g, _ = gen(f"The next player draws 2 cards and misses a turn [{IDS[0]}].")
    result = g.run(knowledge_state())
    assert result.status == Status.OK and result.agent == AgentName.GENERATOR
    ans = result.output
    assert isinstance(ans, Answer) and ans.grounded and ans.revision == 0
    assert [c.chunk_id for c in ans.citations] == [IDS[0]]
    c = ans.citations[0]
    assert (c.doc_name, c.page) == ("uno.pdf", 1) and "Draw Two" in c.excerpt


def test_output_is_accepted_by_apply_result():
    g, _ = gen(f"Yes [{IDS[0]}].")
    state = knowledge_state()
    assert apply_result(state, g.run(state)) and state.answer.grounded


def test_only_accepted_chunks_reach_the_prompt():
    g, llm = gen(f"Draw 2 [{IDS[0]}].")
    g.run(knowledge_state(accepted=[IDS[0]]))
    prompt = llm.prompts[0][-1]["content"]
    assert f"[{IDS[0]}]" in prompt
    assert f"[{IDS[1]}]" not in prompt and "monopoly" not in prompt.lower()


def test_invented_and_unaccepted_ids_are_removed():
    g, _ = gen(f"Draw 2 [{IDS[0]}]. Also jail [doc_fake_c0099] and Catan [{IDS[5]}].")
    ans = g.run(knowledge_state(accepted=[IDS[0]])).output
    assert [c.chunk_id for c in ans.citations] == [IDS[0]]
    assert "doc_fake_c0099" not in ans.text and IDS[5] not in ans.text


def test_multi_id_brackets_and_prefix_are_normalised():
    g, _ = gen(f"Both rules apply [{IDS[0]}, {IDS[1]}]. More [chunk_id: {IDS[1]}].")
    ans = g.run(knowledge_state()).output
    assert [c.chunk_id for c in ans.citations] == [IDS[0], IDS[1]]
    assert f"[{IDS[0]}] [{IDS[1]}]" in ans.text


def test_retry_once_when_first_answer_has_no_citation():
    g, llm = gen("The next player draws 2.", f"The next player draws 2 [{IDS[0]}].")
    ans = g.run(knowledge_state()).output
    assert llm.calls == 2 and ans.citations
    assert "no valid citation" in llm.prompts[1][-1]["content"]


def test_uncited_answer_is_an_error_not_a_grounded_answer():
    g, _ = gen("The next player draws 2.")
    result = g.run(knowledge_state())
    assert result.status == Status.ERROR and "citation" in result.error


def test_explicit_abstention_without_citations_is_allowed():
    g, llm = gen("The documents do not say what happens with three players.")
    result = g.run(knowledge_state())
    assert result.status == Status.OK and result.output.citations == [] and llm.calls == 1


def test_no_accepted_evidence_is_an_error():
    for accepted in ([], ["ghost"]):
        g, llm = gen("x")
        result = g.run(knowledge_state(accepted=accepted))
        assert result.status == Status.ERROR and llm.calls == 0


def test_accepted_chunk_can_come_from_candidates():
    state = knowledge_state(accepted=[IDS[3]])             # not in evidence list
    state.candidates, state.evidence = state.evidence, state.evidence[:1]
    state.evidence = [s for s in state.evidence if s.chunk.chunk_id != IDS[3]]
    g, _ = gen(f"Buy it or auction [{IDS[3]}].")
    assert g.run(state).output.citations[0].chunk_id == IDS[3]


def test_context_budget_limits_prompt():
    state = knowledge_state(accepted=IDS)
    state.settings.context_budget_tokens = 100
    g, llm = gen(f"Draw 2 [{IDS[0]}].")
    g.run(state)
    assert llm.prompts[0][-1]["content"].count("EVIDENCE") == 1
    assert sum(llm.prompts[0][-1]["content"].count(f"[{i}]") > 0 for i in IDS) < len(IDS)


def test_duplicate_evidence_is_merged():
    state = knowledge_state(accepted=[IDS[0]])
    dup = sample_scored_chunks("draw two")[0]
    state.evidence = state.evidence + [dup, dup]
    g, llm = gen(f"Draw 2 [{IDS[0]}].")
    g.run(state)
    assert llm.prompts[0][-1]["content"].count(f"[{IDS[0]}]") == 1


# ---- follow-ups and plans --------------------------------------------------------------

def test_follow_up_uses_resolved_question_and_history():
    history = [Message("user", "How do I leave jail in Monopoly?"), Message("assistant", "Pay $50.")]
    state = knowledge_state("and how much?", accepted=[IDS[4]], history=history)
    state.resolved_question = "How much does it cost to leave jail in Monopoly?"
    g, llm = gen(f"[{IDS[4]}] covers jail.")
    g.run(state)
    messages = llm.prompts[0]
    assert "How much does it cost to leave jail" in messages[-1]["content"]
    assert [m["role"] for m in messages[1:-1]] == ["user", "assistant"]      # history passed


def test_complex_plan_lists_all_subquestions():
    state = knowledge_state(accepted=IDS[:2])
    state.plan = Plan(Complexity.COMPLEX, [SubQuestion("sq1", "What does Draw Two do?"),
                                           SubQuestion("sq2", "What does Wild Draw Four do?")], "x", "x")
    g, llm = gen(f"A [{IDS[0]}] B [{IDS[1]}]")
    g.run(state)
    prompt = llm.prompts[0][-1]["content"]
    assert "What does Draw Two do?" in prompt and "What does Wild Draw Four do?" in prompt


# ---- revision -------------------------------------------------------------------------

def test_revision_gets_feedback_and_bumps_counter():
    state = knowledge_state()
    state.answer = Answer(f"Wrong claim [{IDS[0]}].", [], True, revision=0)
    state.verification = Verification(Verdict.REVISE, "claim not supported",
                                      unsupported_claims=["Wrong claim"], invalid_citations=["x_c1"],
                                      missing_parts=["Wild Draw Four"])
    g, llm = gen(f"Draw 2 and miss a turn [{IDS[0]}].")
    ans = g.run(state).output
    prompt = llm.prompts[0][-1]["content"]
    for needle in ("REJECTED", "Wrong claim", "claim not supported", "x_c1", "Wild Draw Four"):
        assert needle in prompt
    assert ans.revision == 1


def test_stale_answer_after_retrieve_more_is_not_a_revision():
    state = knowledge_state()
    state.answer = Answer("old [x]", [], True, revision=2)
    state.verification = None                    # Supervisor resets it after RETRIEVE_MORE
    g, llm = gen(f"Draw 2 [{IDS[0]}].")
    ans = g.run(state).output
    assert "REJECTED" not in llm.prompts[0][-1]["content"] and ans.revision == 0


# ---- general path ---------------------------------------------------------------------

def test_general_answer_is_labelled_and_has_no_citations():
    state = sample_state("hello!")
    state.route = RouteDecision(Route.GENERAL, "greeting")
    g, llm = gen("Hi! How can I help? [doc_uno_c0000]")
    ans = g.run(state).output
    assert ans.grounded is False and ans.citations == []
    assert GENERAL_NOTE in ans.text and "doc_uno_c0000" not in ans.text
    assert "Do not cite documents" in llm.prompts[0][0]["content"]


def test_general_path_ignores_evidence():
    state = knowledge_state()
    state.route = RouteDecision(Route.GENERAL, "x")
    g, llm = gen("Sure.")
    g.run(state)
    assert "EVIDENCE" not in llm.prompts[0][-1]["content"]


# ---- failures ------------------------------------------------------------------------

def test_llm_failure_becomes_error_result():
    def boom(_):
        raise LLMError("HTTP 429")
    g = Generator(llm=FakeLLM(responder=boom))
    result = g.run(knowledge_state())
    assert result.status == Status.ERROR and "429" in result.error


def test_empty_reply_is_an_error():
    g, _ = gen("   ")
    assert g.run(knowledge_state()).status == Status.ERROR


def test_generator_does_not_write_to_state():
    state = knowledge_state()
    before = (state.answer, state.verification, state.evidence, state.grade)
    gen(f"x [{IDS[0]}]")[0].run(state)
    assert (state.answer, state.verification, state.evidence, state.grade) == before


# ---- pure helpers ---------------------------------------------------------------------

def test_clean_citations_leaves_ordinary_brackets():
    text, valid, removed = clean_citations("See step [1] and [note] [a_c0001].", {"a_c0001"})
    assert "[1]" in text and "[note]" in text and valid == ["a_c0001"] and removed == []


def test_clean_citations_tidies_spacing_after_removed_id():
    text, _, removed = clean_citations("Fact [zz_c0042].", {"a_c0001"})
    assert text == "Fact." and removed == ["zz_c0042"]


def test_claim_for_and_excerpt_choice():
    text = "Setup is easy. Draw Two forces the next player to draw 2 cards [doc_uno_c0000]. Done."
    assert claim_for(text, "doc_uno_c0000") == "Draw Two forces the next player to draw 2 cards"
    cites = build_citations(text, ["doc_uno_c0000", "missing"], CH)
    assert len(cites) == 1 and cites[0].page == 1
