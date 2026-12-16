"""Tests for core/memory.py (M6).  Run:  python -m pytest tests/test_memory.py -q"""

import os
import sys
import threading

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.contracts import (Chunk, Citation, ChatResponse, Message, RunOutcome, ScoredChunk)
from core.fakes import sample_scored_chunks
from core.memory import (ConversationMemory, best_excerpt, dedup_evidence, estimate_tokens,
                         format_history, history_to_messages, make_citation, prepare_evidence,
                         select_within_budget, truncate_to_tokens)


def sc(chunk_id, text, score=1.0, doc="d1", page=1):
    return ScoredChunk(Chunk(chunk_id, doc, f"{doc}.pdf", text, page), score)


def response(text="ok", citations=None, outcome=RunOutcome.ANSWERED):
    return ChatResponse("s", "r", outcome, text, citations or [], True, [], 1.0, 1, 1)


# ---- sessions ---------------------------------------------------------------

def test_sessions_never_mix():
    m = ConversationMemory()
    a, b = m.new_session().session_id, m.new_session().session_id
    m.add_turn(a, "question A", response("answer A"))
    assert [x.content for x in m.get_history(a)] == ["question A", "answer A"]
    assert m.get_history(b) == []


def test_history_is_a_copy():
    m = ConversationMemory()
    sid = m.new_session().session_id
    m.add_turn(sid, "q", response("a"))
    m.get_history(sid).clear()
    m.get_session(sid).messages.clear()
    assert len(m.get_history(sid)) == 2


def test_clear_history_keeps_session_and_other_sessions():
    m = ConversationMemory()
    a, b = m.new_session().session_id, m.new_session().session_id
    m.add_turn(a, "q", response("a"))
    m.add_turn(b, "q2", response("a2"))
    m.clear_history(a)
    assert m.get_history(a) == [] and m.has_session(a)
    assert len(m.get_history(b)) == 2


def test_unknown_session_and_auto_create():
    m = ConversationMemory()
    assert m.get_history("nope") == [] and m.get_session("nope") is None
    m.add_message("s_new", Message("user", "hi"))
    assert m.has_session("s_new")


def test_assistant_message_keeps_citations_and_outcome():
    m = ConversationMemory()
    cite = Citation("c1", "d", "uno.pdf", 2, "excerpt")
    m.add_turn("s", "q", response("a", [cite], RunOutcome.ANSWERED))
    last = m.get_history("s")[-1]
    assert last.citations == [cite] and last.outcome == RunOutcome.ANSWERED


def test_max_history_messages_and_cap():
    m = ConversationMemory(max_messages=4)
    for i in range(5):
        m.add_turn("s", f"q{i}", response(f"a{i}"))
    hist = m.get_history("s")
    assert [x.content for x in hist] == ["q3", "a3", "q4", "a4"]      # oldest dropped
    assert [x.content for x in m.get_history("s", max_messages=1)] == ["a4"]
    assert m.get_history("s", max_messages=0) == []


def test_delete_and_list_sessions():
    m = ConversationMemory()
    a = m.new_session().session_id
    b = m.new_session().session_id
    assert {s.session_id for s in m.list_sessions()} == {a, b}
    assert m.delete_session(a) and not m.delete_session(a)
    assert not m.has_session(a)


def test_persistence_roundtrip(tmp_path):
    m = ConversationMemory(tmp_path)
    sid = m.new_session().session_id
    cite = Citation("c1", "d", "uno.pdf", None, "text")
    m.add_turn(sid, "q", response("a", [cite]))
    again = ConversationMemory(tmp_path)                 # a fresh start-up
    hist = again.get_history(sid)
    assert [x.content for x in hist] == ["q", "a"]
    assert hist[1].citations == [cite] and hist[1].outcome == RunOutcome.ANSWERED
    again.delete_session(sid)
    assert ConversationMemory(tmp_path).get_history(sid) == []


def test_corrupt_session_file_is_skipped(tmp_path):
    (tmp_path / "bad.json").write_text("{not json", encoding="utf-8")
    ConversationMemory(tmp_path)                         # must not raise


def test_session_id_cannot_escape_folder(tmp_path):
    m = ConversationMemory(tmp_path / "sessions")
    m.add_message("../../evil", Message("user", "x"))
    assert not (tmp_path / "evil.json").exists()


def test_thread_safety():
    m = ConversationMemory()
    sid = m.new_session().session_id
    def work():
        for _ in range(50):
            m.add_turn(sid, "q", response("a"))
    threads = [threading.Thread(target=work) for _ in range(4)]
    [t.start() for t in threads]; [t.join() for t in threads]
    assert len(m.get_history(sid)) == 200


# ---- history -> prompt ---------------------------------------------------------

def test_history_to_messages_keeps_newest_within_budget():
    hist = [Message("user", "old " * 200), Message("assistant", "mid " * 200),
            Message("user", "latest question")]
    out = history_to_messages(hist, max_messages=6, budget_tokens=60)
    assert out[-1] == {"role": "user", "content": "latest question"}
    assert sum(estimate_tokens(m["content"]) for m in out) <= 60 + 5
    assert history_to_messages([], 6, 100) == []
    assert history_to_messages(hist, max_messages=0) == []


def test_format_history():
    text = format_history([Message("user", "How do I leave jail?"), Message("assistant", "Pay $50.")])
    assert text == "User: How do I leave jail?\nAssistant: Pay $50."
    assert format_history([]) == ""


# ---- dedup ---------------------------------------------------------------------

def test_dedup_same_id_same_text_and_containment():
    a = sc("c1", "If a 7 is rolled every player with more than 7 cards must discard half of them.")
    same_id = sc("c1", "completely different text here")
    same_text = sc("c2", "  IF a 7 is rolled every player with more than 7 cards must discard half of them. ")
    inside = sc("c3", "every player with more than 7 cards must discard half of them")
    other = sc("c4", "The robber blocks the hex it stands on and its resource production.")
    out = dedup_evidence([a, same_id, same_text, inside, other])
    assert [x.chunk.chunk_id for x in out] == ["c1", "c4"]


def test_dedup_keeps_overlapping_neighbours():
    first = sc("c1", "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron")
    second = sc("c2", "xi omicron pi rho sigma tau upsilon phi chi psi omega one two three four five")
    assert len(dedup_evidence([first, second])) == 2


def test_dedup_empty_and_blank():
    assert dedup_evidence([]) == []
    assert dedup_evidence([sc("c1", "   ")]) == []


# ---- budget --------------------------------------------------------------------

def test_budget_is_respected_and_ranked_order_kept():
    chunks = [sc(f"c{i}", f"word{i} " * 100, score=1 - i / 10) for i in range(6)]
    out = select_within_budget(chunks, 300)
    assert [x.chunk.chunk_id for x in out] == [f"c{i}" for i in range(len(out))]
    assert 0 < len(out) < 6
    ctx = prepare_evidence(chunks, [c.chunk.chunk_id for c in chunks], 300)
    assert ctx.tokens <= 300 and ctx.dropped_for_budget == 6 - len(ctx.chunks)


def test_budget_shortens_a_single_huge_chunk_instead_of_dropping_it():
    huge = sc("c1", "token " * 5000)
    out = select_within_budget([huge], 200)
    assert len(out) == 1 and out[0].chunk.chunk_id == "c1"
    assert estimate_tokens(out[0].chunk.text) <= 200
    assert len(huge.chunk.text) == 30000                 # the original is untouched


def test_budget_skips_big_chunk_but_keeps_smaller_later_one():
    big, small = sc("big", "w " * 400), sc("small", "short text")
    first = sc("first", "w2 " * 60)
    out = select_within_budget([first, big, small], 150)
    assert [x.chunk.chunk_id for x in out] == ["first", "small"]


def test_prepare_evidence_uses_only_accepted_and_reports_missing():
    pool = sample_scored_chunks("draw two")
    ids = [p.chunk.chunk_id for p in pool]
    ctx = prepare_evidence(pool, [ids[2], ids[0], "ghost"], 3000)
    assert set(ctx.chunk_ids) == {ids[0], ids[2]}
    assert ctx.chunk_ids == [i for i in ids if i in ctx.chunk_ids]    # pool ranking, not input order
    assert ctx.missing_ids == ["ghost"]
    assert ctx.block.count("[") == 2
    empty = prepare_evidence(pool, [], 3000)
    assert empty.chunks == [] and empty.block == ""
    assert prepare_evidence(pool, None, 3000).chunks == []


def test_truncate_to_tokens():
    assert truncate_to_tokens("short", 50) == "short"
    cut = truncate_to_tokens("word " * 100, 10)
    assert cut.endswith("…") and estimate_tokens(cut) <= 12
    assert truncate_to_tokens("x", 0) == ""


# ---- excerpts --------------------------------------------------------------------

def test_best_excerpt_picks_matching_sentence():
    text = "Setup uses 108 cards. Draw Two makes the next player draw 2 cards. Cards are shuffled."
    assert best_excerpt(text, "next player must draw 2 cards").startswith("Draw Two makes")
    assert best_excerpt(text).startswith("Setup uses")           # no claim -> start
    assert best_excerpt("") == ""


def test_best_excerpt_is_bounded():
    assert len(best_excerpt("word " * 500, max_chars=120)) <= 125


def test_make_citation_copies_metadata():
    chunk = Chunk("c9", "d9", "risk.pdf", "Attackers roll up to three dice.", 4)
    c = make_citation(chunk, "dice")
    assert (c.chunk_id, c.doc_id, c.doc_name, c.page) == ("c9", "d9", "risk.pdf", 4)
    assert c.excerpt == "Attackers roll up to three dice."
