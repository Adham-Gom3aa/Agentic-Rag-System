"""
gui/style.py  -  Owner: M1
Shared visual identity ("Referee" theme) for every screen.
app.py calls apply_style() once. Other screens can reuse:
    chip(text, kind)        small label
    card(html)              white panel
    section(title)          small uppercase heading
    stepper(events)         agent progress line
"""

from __future__ import annotations

import html

import streamlit as st

_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,500;9..144,650&family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@500&display=swap');

:root{
  --felt:#0F4C3A; --felt-dark:#0A3428; --brass:#C9A227; --brass-soft:#F3E6B8;
  --paper:#FAF7F0; --card:#FFFFFF; --line:#E6DFCF; --ink:#1C2420; --muted:#6B7268;
  --red:#A23B2A;
}
html, body, [class*="css"], .stMarkdown, button, input, textarea {font-family:'Inter',sans-serif;}

/* Always use the Referee colours, even if the browser/Streamlit is in dark mode */
.stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"], [data-testid="stBottom"],
[data-testid="stBottom"] > div {background:var(--paper)!important; color:var(--ink);}
[data-testid="stMain"] p, [data-testid="stMain"] li, [data-testid="stMain"] span,
[data-testid="stMain"] label, [data-testid="stMain"] h1, [data-testid="stMain"] h2,
[data-testid="stMain"] h3, [data-testid="stMain"] summary, [data-testid="stMain"] td,
[data-testid="stMain"] th {color:var(--ink);}
[data-testid="stMain"] details, [data-testid="stMain"] [data-testid="stExpander"] details
  {background:#fff; border-color:var(--line)!important;}
[data-testid="stMain"] [data-testid="stStatusWidget"], [data-testid="stMain"] div[data-testid="stExpander"]
  {background:#fff;}
[data-testid="stMain"] div[data-testid="stButton"] button, [data-testid="stMain"] div[data-testid="stButton"] button p
  {background:#fff; color:var(--ink)!important;}
[data-testid="stMain"] button[kind="pills"], [data-testid="stMain"] button[kind="pillsActive"]
  {background:#fff; color:var(--ink); border-color:var(--line);}
[data-testid="stMain"] button[kind="pillsActive"] {background:var(--felt); color:#fff; border-color:var(--felt);}
[data-testid="stMain"] button[kind="pillsActive"] p {color:#fff!important;}
[data-testid="stChatInput"], [data-testid="stChatInput"] textarea
  {background:#fff!important; color:var(--ink)!important;}
[data-testid="stChatInput"] textarea::placeholder {color:var(--muted)!important;}
[data-testid="stMain"] [data-testid="stChatMessageAvatarCustom"],
[data-testid="stMain"] [data-testid*="Avatar"] {background:#fff; color:var(--felt); border:1px solid var(--line);}
.ref-header *, .ref-header .ref-title {color:#fff!important;}
.ref-header .ref-stat span, .ref-header .ref-sub {color:rgba(255,255,255,.78)!important;}
.ref-header .ref-stat b, .ref-header .ref-badge {color:var(--brass)!important;}
.chip-src {color:#6B5410!important;} .chip-ok {color:var(--felt)!important;}
.chip-err {color:var(--red)!important;} .ruling-label {color:var(--felt)!important;}
.ruling-label.warn {color:#8A6D12!important;} .ruling-label.err {color:var(--red)!important;}
.cite-num {color:#6B5410!important;} .mono {color:#9AA096!important;}
section[data-testid="stSidebar"] .chip-ok {color:#F3E6B8!important;}
section[data-testid="stSidebar"] .chip, section[data-testid="stSidebar"] .chip-muted {color:#D8D2C2!important;}
.block-container{padding-top:1.4rem; max-width:1060px;}
h1,h2,h3,.serif{font-family:'Fraunces',Georgia,serif; letter-spacing:-.01em;}

/* ---------- header ---------- */
.ref-header{display:flex; align-items:center; justify-content:space-between;
  background:var(--felt); background-image:radial-gradient(circle at 20% -20%, #1B6B53 0%, transparent 60%);
  color:#fff; border-radius:14px; padding:18px 24px; margin-bottom:18px;
  box-shadow:0 10px 24px -14px rgba(10,52,40,.7);}
.ref-brand{display:flex; align-items:center; gap:14px;}
.ref-badge{width:44px; height:44px; border-radius:50%; border:2px solid var(--brass);
  display:flex; align-items:center; justify-content:center; font-family:'Fraunces',serif;
  font-weight:650; color:var(--brass); font-size:18px;}
.ref-title{font-family:'Fraunces',serif; font-size:1.55rem; font-weight:650; line-height:1.1;}
.ref-sub{font-size:.84rem; opacity:.78; margin-top:2px;}
.ref-stats{display:flex; gap:22px; text-align:right;}
.ref-stat b{display:block; font-family:'Fraunces',serif; font-size:1.25rem; color:var(--brass);}
.ref-stat span{font-size:.7rem; letter-spacing:.08em; text-transform:uppercase; opacity:.75;}

/* ---------- tabs ---------- */
button[data-baseweb="tab"]{font-weight:500;}
div[data-baseweb="tab-highlight"]{background:var(--brass)!important; height:3px;}

/* ---------- labels ---------- */
.section{font-size:.7rem; font-weight:600; letter-spacing:.1em; text-transform:uppercase;
  color:var(--muted); margin:16px 0 8px;}
.chip{display:inline-block; padding:2px 9px; margin:2px 5px 2px 0; border-radius:6px;
  font-size:.74rem; font-weight:500; border:1px solid var(--line); background:#F4F0E6; color:#3E463F;}
.chip-src{background:#fff; border-color:var(--brass); color:#6B5410;}
.chip-ok{background:#E6F2EC; border-color:#B9DACA; color:var(--felt);}
.chip-err{background:#F8E7E3; border-color:#E9C2B9; color:var(--red);}
.chip-muted{background:#F4F0E6; border-color:var(--line); color:var(--muted);}
.mono{font-family:'JetBrains Mono',monospace; font-size:.75rem;}

/* ---------- cards ---------- */
.card{background:var(--card); border:1px solid var(--line); border-radius:12px; padding:16px 18px;}
.welcome{padding:30px 4px 6px;}
.welcome h2{margin:0 0 6px; font-size:1.9rem;}
.welcome p{color:var(--muted); margin:0; max-width:560px;}

/* ruling card = any st.container(key="ruling_...") */
div[class*="st-key-ruling"]{background:var(--card); border:1px solid var(--line);
  border-left:4px solid var(--felt); border-radius:12px; padding:16px 20px 10px;
  box-shadow:0 6px 18px -12px rgba(28,36,32,.35);}
.ruling-head{display:flex; justify-content:space-between; align-items:center; margin-bottom:6px;}
.ruling-label{font-size:.68rem; font-weight:600; letter-spacing:.14em; color:var(--felt);}
.ruling-label.warn{color:#8A6D12;} .ruling-label.err{color:var(--red);}
.ruling-meta{font-size:.72rem; color:var(--muted);}

/* citation footnotes */
.cite{display:flex; gap:10px; padding:10px 0; border-top:1px dashed var(--line);}
.cite-num{min-width:22px; height:22px; border-radius:50%; background:var(--brass-soft);
  color:#6B5410; font-size:.72rem; font-weight:600; display:flex; align-items:center; justify-content:center;}
.cite-doc{font-weight:600; font-size:.86rem;}
.cite-text{font-size:.84rem; color:#3E463F; margin-top:2px; font-family:'Fraunces',serif; font-style:italic;}

/* agent stepper */
.stepper{display:flex; align-items:flex-start; margin:6px 0 4px; overflow-x:auto;}
.step{flex:1; min-width:78px; text-align:center; position:relative; font-size:.7rem; color:var(--muted);}
.step:before{content:''; position:absolute; top:7px; left:-50%; width:100%; height:2px; background:var(--line);}
.step:first-child:before{display:none;}
.step.ok:before{background:var(--felt);}
.dot{width:16px; height:16px; border-radius:50%; margin:0 auto 5px; position:relative; z-index:1;
  background:var(--felt); box-shadow:0 0 0 3px #E6F2EC;}
.step.err .dot{background:var(--red); box-shadow:0 0 0 3px #F8E7E3;}
.step b{display:block; color:var(--ink); font-weight:600;}

/* ---------- buttons ---------- */
div[data-testid="stButton"] button{border-radius:10px; border:1px solid var(--line); background:#fff;}
div[data-testid="stButton"] button:hover{border-color:var(--felt); color:var(--felt);}
div[class*="st-key-ex_"] button{min-height:86px; text-align:left; justify-content:flex-start;
  align-items:flex-start; padding:12px 14px; transition:transform .15s ease, box-shadow .15s ease;}
div[class*="st-key-ex_"] button:hover{transform:translateY(-2px); box-shadow:0 8px 18px -12px rgba(15,76,58,.6);}
div[class*="st-key-ex_"] button p{font-size:.9rem; line-height:1.4; text-align:left; margin:0;}
div[class*="st-key-ex_"] button > div{justify-content:flex-start; width:100%;}
div[class*="st-key-ex_"] button div[data-testid="stMarkdownContainer"]{width:100%;}
div[class*="st-key-ex_"] button strong{display:block; color:var(--felt); font-size:.68rem;
  font-weight:600; letter-spacing:.12em; text-transform:uppercase; margin-bottom:6px;}

/* ---------- chat ---------- */
div[data-testid="stChatMessage"]{background:transparent; padding:6px 0;}
div[data-testid="stChatInput"] textarea{font-size:.95rem;}
div[data-testid="stChatInput"]{border-radius:12px; border:1px solid var(--line);}
section[data-testid="stSidebar"]{background:var(--felt-dark);}
section[data-testid="stSidebar"] *{color:#E9E4D6;}
section[data-testid="stSidebar"] .section{color:var(--brass);}
section[data-testid="stSidebar"] .chip{background:rgba(255,255,255,.06); border-color:rgba(255,255,255,.14); color:#D8D2C2;}
section[data-testid="stSidebar"] .chip-ok{background:rgba(201,162,39,.16); border-color:var(--brass); color:#F3E6B8;}
section[data-testid="stSidebar"] div[data-testid="stButton"] button{background:rgba(255,255,255,.05);
  border-color:rgba(255,255,255,.18);}
section[data-testid="stSidebar"] div[data-testid="stButton"] button:hover{border-color:var(--brass);}
section[data-testid="stSidebar"] details{background:rgba(255,255,255,.04); border-color:rgba(255,255,255,.14);}
</style>
"""


def apply_style() -> None:
    st.markdown(_CSS, unsafe_allow_html=True)


def chip(text: str, kind: str = "muted") -> str:
    """HTML for a small label. kind: src | ok | err | muted"""
    return f'<span class="chip chip-{kind}">{html.escape(text)}</span>'


def section(title: str) -> None:
    st.markdown(f'<div class="section">{html.escape(title)}</div>', unsafe_allow_html=True)


def card(inner_html: str, extra_class: str = "") -> None:
    st.markdown(f'<div class="card {extra_class}">{inner_html}</div>', unsafe_allow_html=True)


def stepper(events) -> str:
    """HTML progress line for a list of core.contracts.Event."""
    parts = []
    for e in events:
        ok = e.status.value == "ok"
        parts.append(f'<div class="step {"ok" if ok else "err"}"><div class="dot"></div>'
                     f'<b>{html.escape(e.agent.value.capitalize())}</b>'
                     f'{round(e.duration_ms)} ms</div>')
    return f'<div class="stepper">{"".join(parts)}</div>'