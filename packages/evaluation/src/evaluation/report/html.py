"""한 페이지 보고서 (report_{stage}.html): 비교표(report_{stage}.md)의 집계와 문항별 답 · 판정 · RAGAS 를 한 파일에 담는다.

비교표를 만들 때(report.build_report) 함께 쓴다. 외부 라이브러리 · 네트워크 없이 열리고, 브라우저 인쇄로 PDF 를 만든다.
"""

from __future__ import annotations

import html
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from common.types import Stage
from evaluation.criteria import CRITERIA
from evaluation.files import now, report_html_path
from evaluation.report.tally import EXCLUDED, FOUR_WAY

_RAGAS_NAMES = {"context_recall": "문맥 재현율", "context_precision": "문맥 정밀도"}
_OUTCOME_CLASS = {
    FOUR_WAY[0]: "both-ok",
    FOUR_WAY[1]: "better",
    FOUR_WAY[2]: "worse",
    FOUR_WAY[3]: "both-bad",
}
"""4칸 → 배지 색. 제외 사유는 모두 회색."""


@dataclass(frozen=True)
class AnswerView:
    """한 실행이 한 문항에 낸 답 (페이지에 보이는 모양)."""

    status: str
    text: str
    """답. 호출에 실패했으면 오류 코드와 내용."""
    verdicts: Mapping[str, str]
    """기준 → Y / N / - (해당 없음) / 빈칸 (판정 미완료). 판정 전 문항이면 빈 dict."""
    cause: str
    """실패 원인. 충족했거나 판정 전이면 빈칸."""
    ragas: Mapping[str, float | None] | None
    """입력 지문 RAGAS 점수. 매기지 않았으면 None."""


@dataclass(frozen=True)
class ItemView:
    """문항 하나 (페이지의 카드 하나)."""

    qid: str
    question: str
    reference: str
    gold: str
    """근거 위치 (문서 · 쪽)."""
    judged_by: str
    """판정 출처 (심판 모델 · 심판 모델 + 검수 · 판정자 이름). 직접 판정하지 않은 문항이면 빈칸."""
    outcomes: Mapping[str, str]
    """비교 제목 → 4칸 또는 제외 사유. 직접 판정하지 않은 문항이면 빈 dict."""
    answers: Mapping[str, AnswerView]
    """실행 이름 → 답 (비교표의 실행 순서)."""
    evidence_sentence: str
    note: str


def write_html(stage: Stage, report_md: str, items: Sequence[ItemView], titles: Sequence[str]) -> Path:
    """비교표 본문과 문항 카드를 한 HTML 파일로 쓰고 경로를 돌려준다. titles 는 비교 제목 (4칸 필터에 쓴다)."""
    judged = any(i.outcomes for i in items)
    page = _PAGE.format(
        stage=html.escape(stage),
        created=html.escape(now()),
        summary=_markdown(report_md),
        filters=_filters(titles if judged else ()),
        cards="\n".join(_card(i, titles) for i in items),
        style=_STYLE,
        script=_SCRIPT,
    )
    path = report_html_path(stage)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(page, encoding="utf-8")
    return path


# ---------- 집계: 비교표 마크다운 → HTML ----------

_HEADING = re.compile(r"^(#{1,3}) (.*)$")
_SECTION_LEVEL = 2  # 페이지 제목이 h1 이므로 비교표의 ## 절이 h2, ### 소절이 h3 다
_TABLE_RULE = re.compile(r"^\|(?:-+\|)+$")
_CODE = re.compile(r"`([^`]+)`")
_NUMBER = re.compile(r"^[-+]?\d[\d.,]*%?(?:\s*/\s*\d[\d.,]*%?)?(?:\s*\([^()]*\))?$")
"""숫자 칸: 12 · -8 · 0.96 · 84.8% · 167 / 197 · 167 / 197 (84.8%) · 1.00 (n=197) 처럼 숫자로 시작하는 값."""
_NUMBER_LIKE = {"", "-", "확인 안 됨"}
"""숫자 열에 섞여도 되는 빈 값."""
_TIME = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}")
"""시각 칸 (2026-12-05T10:03:55+00:00). 칸 안에서 꺾이지 않게 한다."""
_GROUP = "<br>"
"""표 머리글에서 앞부분(묶음)과 뒷부분을 나누는 표시. 이 표시가 있는 표는 머리글을 2단으로 그린다."""


def _markdown(md: str) -> str:
    """비교표가 쓰는 마크다운(제목 · 표 · 목록 · 문단 · 인라인 코드)만 HTML 로 바꾼다. 맨 앞에 절 목차를 둔다."""
    lines = md.splitlines()
    if lines and lines[0].startswith("# "):
        lines = lines[1:]  # 페이지 제목과 겹친다
    blocks: list[str] = []
    toc: list[tuple[int, str, str]] = []  # (단계, id, 제목)
    i = 0
    while i < len(lines):
        line = lines[i]
        if not line.strip():
            i += 1
        elif m := _HEADING.match(line):
            level = max(_SECTION_LEVEL, len(m.group(1)))
            anchor = f"s-{len(toc) + 1}"
            toc.append((level, anchor, m.group(2)))
            blocks.append(f'<h{level} id="{anchor}">{_inline(m.group(2))}</h{level}>')
            i += 1
        elif line.startswith("|"):
            j = _until(lines, i, lambda s: s.startswith("|"))
            blocks.append(_table(lines[i:j]))
            i = j
        elif line.startswith("- "):
            j = _until(lines, i, lambda s: s.startswith(("- ", "  ")))
            blocks.append(_bullets(lines[i:j]))
            i = j
        else:
            j = _until(lines, i, lambda s: bool(s.strip()) and not s.startswith(("#", "|", "- ")))
            blocks.append("<p>" + "<br>".join(_inline(s) for s in lines[i:j]) + "</p>")
            i = j
    return "\n".join([_toc(toc), *blocks])


def _toc(headings: Sequence[tuple[int, str, str]]) -> str:
    """절(h2)마다 그 아래 소절(h3)을 넣은 목차."""
    groups: list[tuple[str, list[str]]] = []
    for level, anchor, title in headings:
        link = f'<a href="#{anchor}">{_inline(title)}</a>'
        if level == _SECTION_LEVEL or not groups:
            groups.append((link, []))
        else:
            groups[-1][1].append(f"<li>{link}</li>")
    if not groups:
        return ""
    items = "".join(f"<li>{link}{_sublist(subs)}</li>" for link, subs in groups)
    return f'<nav class="toc"><h2>목차</h2><ul>{items}</ul></nav>'


def _sublist(items: Sequence[str]) -> str:
    return f"<ul>{''.join(items)}</ul>" if items else ""


def _until(lines: Sequence[str], start: int, keep: Callable[[str], bool]) -> int:
    """시작 줄 다음부터 keep(줄) 이 참인 동안 이어지는 줄의 끝 위치."""
    j = start + 1
    while j < len(lines) and keep(lines[j]):
        j += 1
    return j


def _table(rows: Sequence[str]) -> str:
    """표. 본문 칸이 모두 숫자(또는 빈 값)인 열은 머리글과 함께 오른쪽 정렬한다."""
    cells = [[c.strip() for c in r.strip().strip("|").split("|")] for r in rows if not _TABLE_RULE.match(r.strip())]
    body_rows = cells[1:]
    numeric = [
        any(r[k] not in _NUMBER_LIKE for r in body_rows)
        and all(r[k] in _NUMBER_LIKE or _NUMBER.match(r[k]) for r in body_rows)
        for k in range(len(cells[0]))
    ]

    def cell(tag: str, k: int, text: str) -> str:
        css = ' class="num"' if numeric[k] else ' class="time"' if _TIME.match(text) else ""
        return f"<{tag}{css}>{_inline(text)}</{tag}>"

    body = "".join("<tr>" + "".join(cell("td", k, c) for k, c in enumerate(r)) + "</tr>" for r in body_rows)
    if not any(_GROUP in c for c in cells[0]):
        head = "".join(cell("th", k, c) for k, c in enumerate(cells[0]))
        return f'<div class="table"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'
    # '비교<br>개선' 처럼 나뉜 머리글: 윗줄은 앞부분이 같은 열을 한 칸으로 묶고, 아랫줄에 뒷부분을 둔다
    spans: list[tuple[str, int, int]] = []  # (앞부분, 첫 열, 열 수). 나뉘지 않은 열은 앞부분이 빈칸
    for k, c in enumerate(cells[0]):
        group, _, sub = c.partition(_GROUP)
        if sub and spans and spans[-1][0] == group:
            spans[-1] = (group, spans[-1][1], spans[-1][2] + 1)
        else:
            spans.append((group if sub else "", k, 1))
    top = [
        f'<th colspan="{n}">{_inline(group)}</th>'
        if group
        else cell("th", k, cells[0][k]).replace("<th", '<th rowspan="2"', 1)
        for group, k, n in spans
    ]
    bottom = [cell("th", k, c.partition(_GROUP)[2]) for k, c in enumerate(cells[0]) if _GROUP in c]
    head = f"<tr>{''.join(top)}</tr><tr>{''.join(bottom)}</tr>"
    return f'<div class="table"><table class="grouped"><thead>{head}</thead><tbody>{body}</tbody></table></div>'


def _bullets(rows: Sequence[str]) -> str:
    items: list[str] = []
    for r in rows:
        if r.startswith("- "):
            items.append(_inline(r[2:]))
        else:  # 앞 항목에 이어지는 줄
            items[-1] += "<br>" + _inline(r.strip())
    return "<ul>" + "".join(f"<li>{t}</li>" for t in items) + "</ul>"


def _inline(text: str) -> str:
    """이스케이프한 뒤 인라인 코드와 줄바꿈(<br>, 표 칸 안에서 쓴다)만 살린다."""
    return _CODE.sub(r"<code>\1</code>", html.escape(text)).replace("&lt;br&gt;", "<br>")


# ---------- 문항별 카드 ----------


def _filters(titles: Sequence[str]) -> str:
    search = (
        '<label>찾기 <input id="find" type="search" placeholder="문항 id · 질문"></label>'
        '<button type="button" id="toggle">모두 펼치기</button><span id="count"></span>'
    )
    if not titles:
        return f'<div class="filters">{search}</div>'
    comps = "".join(f'<option value="{n}">{html.escape(t)}</option>' for n, t in enumerate(titles))
    outcomes = "".join(f"<option>{html.escape(o)}</option>" for o in (*FOUR_WAY, *EXCLUDED))
    return (
        '<div class="filters">'
        f'<label>비교 <select id="comp">{comps}</select></label>'
        f'<label>결과 <select id="outcome"><option value="">전체</option>{outcomes}</select></label>'
        f"{search}</div>"
    )


def _card(item: ItemView, titles: Sequence[str]) -> str:
    esc = html.escape
    data = " ".join(f'data-o{n}="{esc(item.outcomes.get(t, ""))}"' for n, t in enumerate(titles))
    badges = "".join(_badge(t, item.outcomes[t]) for t in titles if t in item.outcomes)
    facts = [("참고 답", item.reference), ("근거 위치", item.gold)]
    if item.judged_by:
        facts.append(("판정", item.judged_by))
    if item.evidence_sentence:
        facts.append(("근거 문장", item.evidence_sentence))
    if item.note:
        facts.append(("메모", item.note))
    dl = "".join(f"<dt>{k}</dt><dd>{esc(v)}</dd>" for k, v in facts)
    answers = "".join(_answer(v, a) for v, a in item.answers.items())
    search = esc(f"{item.qid} {item.question}".lower())
    return (
        f'<details class="item" data-find="{search}" {data}>'
        f'<summary><span class="qid">{esc(item.qid)}</span><span class="question">{esc(item.question)}</span>'
        f'<span class="badges">{badges}</span></summary>'
        f'<div class="body"><dl>{dl}</dl><div class="answers">{answers}</div></div></details>'
    )


def _badge(title: str, outcome: str) -> str:
    kind = title.split(":", 1)[0]
    css = _OUTCOME_CLASS.get(outcome, "excluded")
    return f'<span class="badge {css}" title="{html.escape(title)}">{html.escape(kind)} · {html.escape(outcome)}</span>'


def _answer(version: str, a: AnswerView) -> str:
    esc = html.escape
    chips = "".join(_chip(c, a.verdicts.get(c, "")) for c in CRITERIA) if a.verdicts else ""
    lines = [f"<h4>{esc(version)}</h4>"]
    if chips:
        lines.append(f'<div class="chips">{chips}</div>')
    if a.cause:
        lines.append(f'<div class="cause">실패 원인: {esc(a.cause)}</div>')
    if a.ragas is not None:
        scores = " · ".join(
            f"{_RAGAS_NAMES.get(k, k)} {'확인 안 됨' if v is None else f'{v:.2f}'}" for k, v in a.ragas.items()
        )
        lines.append(f'<div class="ragas">입력 지문 RAGAS: {esc(scores)}</div>')
    css = "text" if a.status == "ok" else "text error"
    lines.append(f'<p class="{css}">{esc(a.text)}</p>')
    return f'<section class="answer">{"".join(lines)}</section>'


def _chip(criterion: str, value: str) -> str:
    css = {"Y": "y", "N": "n", "-": "na"}.get(value, "empty")
    label = value or "미완료"
    return (
        f'<span class="chip {css}" title="{html.escape(CRITERIA[criterion])}">{html.escape(criterion)} {label}</span>'
    )


_PAGE = """<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>평가 보고서 ({stage})</title>
<style>{style}</style>
</head>
<body>
<header>
<h1>평가 보고서 ({stage})</h1>
<p class="meta">만든 시각 {created}</p>
<nav><a href="#summary">집계</a><a href="#items">문항별</a></nav>
</header>
<main>
<section id="summary">
{summary}
</section>
<section id="items">
<h2>문항별</h2>
{filters}
{cards}
</section>
</main>
<script>{script}</script>
</body>
</html>
"""

_STYLE = """
:root { color-scheme: light dark; --fg: #1f2328; --muted: #59636e; --line: #d1d9e0; --bg: #ffffff; --soft: #f6f8fa;
  --ok: #1a7f37; --bad: #cf222e; --warn: #9a6700; --info: #0969da; }
@media (prefers-color-scheme: dark) { :root { --fg: #e6edf3; --muted: #9198a1; --line: #3d444d; --bg: #0d1117;
  --soft: #151b23; --ok: #3fb950; --bad: #f85149; --warn: #d29922; --info: #4493f8; } }
* { box-sizing: border-box; }
body { margin: 0; font: 15px/1.6 system-ui, "Malgun Gothic", "Apple SD Gothic Neo", sans-serif; color: var(--fg); background: var(--bg); }
header, main { max-width: 1200px; margin: 0 auto; padding: 0 20px; }
header { padding-top: 24px; border-bottom: 1px solid var(--line); }
h1 { margin: 0 0 4px; font-size: 26px; }
h2 { margin: 32px 0 12px; font-size: 21px; border-bottom: 1px solid var(--line); padding-bottom: 6px; }
h3 { margin: 24px 0 8px; font-size: 17px; }
h4 { margin: 0 0 6px; font-size: 15px; }
.meta { color: var(--muted); margin: 0 0 12px; }
nav { display: flex; gap: 16px; padding-bottom: 12px; }
nav a { color: var(--info); text-decoration: none; }
code { font: 13px ui-monospace, Consolas, monospace; background: var(--soft); padding: 1px 4px; border-radius: 4px; }
.table { overflow-x: auto; }
table { border-collapse: collapse; margin: 8px 0; font-size: 14px; }
th, td { border: 1px solid var(--line); padding: 5px 9px; text-align: left; vertical-align: top; }
th { background: var(--soft); }
table { font-variant-numeric: tabular-nums; }
th.num, td.num { text-align: right; white-space: nowrap; }
th[colspan] { text-align: center; }
td:first-child, td.time { white-space: nowrap; }
.toc { display: block; margin: 16px 0; padding: 8px 16px; background: var(--soft); border-radius: 8px; }
.toc h2 { margin: 4px 0 8px; font-size: 17px; border: 0; padding: 0; }
.toc > ul { margin: 0; padding-left: 20px; columns: 2 300px; }
.toc li { break-inside: avoid; }
.toc ul ul { margin: 0; padding-left: 18px; font-size: 14px; }
.toc a { color: var(--info); text-decoration: none; }
.filters { position: sticky; top: 0; z-index: 1; display: flex; flex-wrap: wrap; gap: 12px; align-items: center;
  padding: 10px 0; background: var(--bg); border-bottom: 1px solid var(--line); margin-bottom: 12px; }
.filters select, .filters input, .filters button { font: inherit; padding: 3px 6px; }
#count { color: var(--muted); }
.item { border: 1px solid var(--line); border-radius: 8px; margin: 8px 0; }
.item summary { cursor: pointer; padding: 8px 12px; display: flex; flex-wrap: wrap; gap: 8px; align-items: baseline; }
.qid { font-family: ui-monospace, Consolas, monospace; color: var(--muted); }
.question { flex: 1 1 400px; }
.badges { display: flex; flex-wrap: wrap; gap: 4px; }
.badge, .chip { font-size: 12px; padding: 1px 7px; border-radius: 10px; border: 1px solid currentColor; white-space: nowrap; }
.better, .y { color: var(--ok); }
.worse, .n { color: var(--bad); }
.both-bad { color: var(--warn); }
.both-ok { color: var(--info); }
.excluded, .na, .empty { color: var(--muted); }
.body { padding: 0 12px 12px; }
dl { display: grid; grid-template-columns: max-content 1fr; gap: 4px 12px; margin: 0 0 12px; }
dt { color: var(--muted); }
dd { margin: 0; white-space: pre-wrap; }
.answers { display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 10px; }
.answer { background: var(--soft); border-radius: 6px; padding: 10px; }
.chips { display: flex; flex-wrap: wrap; gap: 4px; margin-bottom: 6px; }
.cause { color: var(--bad); font-size: 13px; }
.ragas { color: var(--muted); font-size: 13px; }
.text { white-space: pre-wrap; margin: 6px 0 0; }
.error { color: var(--bad); }
@media print { .filters, nav { display: none; } .item { break-inside: avoid; } body { font-size: 12px; } }
"""

_SCRIPT = """
const cards = [...document.querySelectorAll('.item')];
const comp = document.getElementById('comp'), outcome = document.getElementById('outcome');
const find = document.getElementById('find'), count = document.getElementById('count');
const toggle = document.getElementById('toggle');
function apply() {
  const c = comp ? comp.value : '', o = outcome ? outcome.value : '', q = find.value.trim().toLowerCase();
  let shown = 0;
  for (const card of cards) {
    const ok = (!o || card.dataset['o' + c] === o) && (!q || card.dataset.find.includes(q));
    card.hidden = !ok;
    if (ok) shown++;
  }
  count.textContent = shown + ' / ' + cards.length + ' 문항';
}
for (const el of [comp, outcome, find]) if (el) el.addEventListener('input', apply);
if (toggle) toggle.addEventListener('click', () => {
  const open = toggle.textContent === '모두 펼치기';
  for (const card of cards) if (!card.hidden) card.open = open;
  toggle.textContent = open ? '모두 접기' : '모두 펼치기';
});
let printed = [];
addEventListener('beforeprint', () => { printed = cards.filter(c => !c.open && !c.hidden); printed.forEach(c => c.open = true); });
addEventListener('afterprint', () => printed.forEach(c => c.open = false));
apply();
"""
