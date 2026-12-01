# 06_chunk_feasibility.py
# law_corpus.jsonl(쪽 단위) → 쪽 / 조(條) 단위 청크를 오버랩 없이 만들고 근거 보존율을 측정
# qa 통계는 train 문항만 사용 (최종 평가 문항으로 청킹을 튜닝하지 않기 위함)
from pathlib import Path
import sys, re, json
from collections import Counter, defaultdict
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")

# ---------------- 설정 ----------------
BASE = Path(r"C:\Users\piglo\OneDrive\Desktop\KANT LLM\페이지 PDF\98. 프로젝트\pjoject3 Fine_tuning\docs\origin")
OUT = BASE.parent / "processed"
CATEGORY = "law"
MAX_TOKS = [None, 800, 400]          # None = 조 하나를 자르지 않음
LOW = 0.6
PAGE_ONLY_TYPES = {"사례집"}          # 구조 미확인 → 쪽 단위로 고정
TOK_REPO = "unsloth/Qwen3-14B-unsloth-bnb-4bit"
TOK_REV = "46105e245750aad3be7fd1d81c21cb03a0e438ed"

LINES = []
def log(s=""):
    print(s)
    LINES.append(str(s))

norm = lambda s: " ".join(str(s).split())

# ---------------- 정규식 (휴리스틱: 결과를 직접 확인할 것) ----------------
RE_ART = re.compile(r"^\s*제\d+조(?:의\d+)?(?:\s*\(|\s+삭제)")
RE_ARTNO = re.compile(r"^\s*제(\d+)조(?:의(\d+))?\s*(?:\(([^)]*)\))?")
RE_CHAPTER = re.compile(r"^\s*제\d+(?:장|절|관|편)(?:\s|$)")
RE_APPX = re.compile(r"^\s*\[(?:별표|별지|서식)")
RE_PARA = re.compile(r"^\s*[\u2460-\u2473\u3251-\u325f]")      # ①~⑳, ㉑~㉟

def is_chapter(s):
    return len(s) <= 45 and bool(RE_CHAPTER.match(s)) and not s.endswith(("다.", "다"))

def qtext(series, qs=(0.5, 0.9, 0.95, 1.0)):
    s = pd.Series(list(series)).dropna()
    if s.empty:
        return "n/a"
    return " / ".join(f"p{int(q * 100)}={s.quantile(q):.0f}" for q in qs)

def bg(s):
    s = re.sub(r"\s+", "", str(s))
    return {s[i:i + 2] for i in range(len(s) - 1)}

# ---------------- 1) 코퍼스 / 토크나이저 ----------------
corpus = [json.loads(l) for l in open(OUT / f"{CATEGORY}_corpus.jsonl", encoding="utf-8")]
need = {"doc_id", "doc", "doc_type", "split_origin", "page", "text_clean", "is_toc", "is_empty"}
if not corpus or not need <= set(corpus[0]):
    raise SystemExit("law_corpus.jsonl 에 필요한 컬럼이 없습니다. 05_build_law_corpus.py 를 다시 실행하세요.")

try:
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(hf_hub_download(TOK_REPO, "tokenizer.json", revision=TOK_REV))
except Exception as e:
    raise SystemExit(f"토크나이저 로드 실패: {e}")

def ntok(texts):
    return [len(e.ids) for e in tok.encode_batch(list(texts), add_special_tokens=False)]

docs = defaultdict(list)
for p in corpus:
    docs[p["doc"]].append(p)
for k in docs:
    docs[k].sort(key=lambda p: p["page"])
page_text = {(p["doc"], p["page"]): p["text_clean"] for p in corpus}

# ---------------- 2) 러닝 헤더 제거 + 줄 목록 ----------------
def find_running_header(pages):
    body = [p for p in pages if not p["is_toc"] and not p["is_empty"]]
    if len(body) < 4:
        return None
    firsts = []
    for p in body:
        for l in p["text_clean"].split("\n"):
            if l.strip():
                firsts.append(l.strip())
                break
    if not firsts:
        return None
    top, c = Counter(firsts).most_common(1)[0]
    if c / len(body) >= 0.5 and not (RE_ART.match(top) or RE_PARA.match(top) or is_chapter(top)):
        return top
    return None

def make_doc_lines(pages, header):
    out = []
    for p in pages:
        if p["is_toc"] or p["is_empty"]:
            continue
        first_done = False
        for l in p["text_clean"].split("\n"):
            s = l.strip()
            if not s:
                continue
            if header and not first_done and s == header:
                first_done = True
                continue
            first_done = True
            out.append((p["page"], s))
    return out

headers = {name: find_running_header(pages) for name, pages in docs.items()}
docs_lines = {name: make_doc_lines(pages, headers[name]) for name, pages in docs.items()}
hdr = {n: h for n, h in headers.items() if h}
log(f"러닝 헤더를 제거한 문서 {len(hdr)}개 / {len(docs)}개 (예: {list(hdr.values())[:3]})")
log(f"쪽 단위로 고정한 문서 유형: {sorted(PAGE_ONLY_TYPES)}")

uniq = sorted({s for ls in docs_lines.values() for _, s in ls})
lt = dict(zip(uniq, ntok(uniq)))

# ---------------- 3) 조(條) 단위 분할 ----------------
def build_units(lines):
    chunks, state = [], {"cur": None, "pending": []}

    def flush():
        if state["cur"] and state["cur"]["lines"]:
            chunks.append(state["cur"])
        state["cur"] = None

    def start(kind, item):
        flush()
        state["cur"] = {"kind": kind, "head": item[1], "lines": state["pending"] + [item]}
        state["pending"] = []

    for page, s in lines:
        item = (page, s)
        if is_chapter(s):
            flush()
            state["pending"].append(item)
        elif RE_APPX.match(s):
            start("appendix", item)
        elif RE_ART.match(s):
            start("article", item)
        elif state["cur"] is None:
            state["cur"] = {"kind": "preamble", "head": None, "lines": state["pending"] + [item]}
            state["pending"] = []
        else:
            state["cur"]["lines"].append(item)
    flush()
    if state["pending"]:
        chunks.append({"kind": "chapter", "head": None, "lines": state["pending"]})
    return chunks

def lt_sum(items):
    return sum(lt[s] for _, s in items) + max(len(items) - 1, 0)

def split_chunk(items, max_tok):
    """조 하나가 max_tok 를 넘으면 항(①②) 단위, 그래도 넘으면 줄 단위로 나눈다. 오버랩 없음."""
    units = []
    for it in items:
        if not units or RE_PARA.match(it[1]):
            units.append([it])
        else:
            units[-1].append(it)
    pieces, cur = [], []
    for u in units:
        if lt_sum(u) > max_tok:
            if cur:
                pieces.append(cur)
                cur = []
            sub = []
            for it in u:
                if sub and lt_sum(sub + [it]) > max_tok:
                    pieces.append(sub)
                    sub = []
                sub.append(it)
            cur = sub
        elif cur and lt_sum(cur + u) > max_tok:
            pieces.append(cur)
            cur = list(u)
        else:
            cur = cur + u
    if cur:
        pieces.append(cur)
    return pieces

def make_chunks(variant, max_tok):
    rows, viol = [], Counter()
    for name in sorted(docs):
        meta = docs[name][0]
        lines = docs_lines[name]
        if not lines:
            continue
        if variant == "page" or meta["doc_type"] in PAGE_ONLY_TYPES:
            byp = defaultdict(list)
            for it in lines:
                byp[it[0]].append(it)
            pieces = [("page", None, v) for _, v in sorted(byp.items())]
        else:
            pieces, prev = [], None
            for ch in build_units(lines):
                if ch["kind"] == "article" and ch["head"]:
                    m = RE_ARTNO.match(ch["head"])
                    if m:
                        key = (int(m.group(1)), int(m.group(2) or 0))
                        if prev and key < prev:
                            viol[name] += 1
                        prev = key
                parts = split_chunk(ch["lines"], max_tok) if max_tok else [ch["lines"]]
                kind = ch["kind"] + ("_part" if len(parts) > 1 else "")
                for part in parts:
                    pieces.append((kind, ch["head"], part))
        for seq, (kind, head, items) in enumerate(pieces):
            m = RE_ARTNO.match(head) if (head and kind.startswith("article")) else None
            rows.append({
                "chunk_id": f"{meta['doc_id']}#{seq:04d}",
                "doc_id": meta["doc_id"], "doc": name, "doc_type": meta["doc_type"],
                "split_origin": meta["split_origin"], "kind": kind,
                "art_no": (f"제{m.group(1)}조" + (f"의{m.group(2)}" if m.group(2) else "")) if m else None,
                "art_title": m.group(3) if m else None,
                "page_start": min(p for p, _ in items), "page_end": max(p for p, _ in items),
                "n_lines": len(items),
                "text": "\n".join(s for _, s in items),
            })
    for r, n in zip(rows, ntok([r["text"] for r in rows])):
        r["n_tokens"] = n
        r["n_chars"] = len(r["text"])
    return rows, viol

# ---------------- 4) 평가: train 문항만 ----------------
qa_parts = []
for p in sorted((BASE / "qa").glob("*.parquet")):
    if p.name.startswith("train"):
        d = pd.read_parquet(p)
        qa_parts.append(d[d["category"] == CATEGORY])
qa = pd.concat(qa_parts, ignore_index=True)

def eval_variant(rows):
    by_doc = defaultdict(list)
    for i, r in enumerate(rows):
        by_doc[r["doc"]].append(i)
    cache = {}
    def cbg(i):
        if i not in cache:
            cache[i] = bg(rows[i]["text"])
        return cache[i]
    recs = []
    for q in qa.to_dict("records"):
        name = norm(q["source"])
        pgs = [int(x) for x in q["pages"]]
        A = bg(q["answer"])
        if not A or name not in docs:
            continue
        U = len(A & bg(" ".join(page_text.get((name, p), "") for p in pgs))) / len(A)
        cand = [i for i in by_doc[name]
                if any(rows[i]["page_start"] <= p <= rows[i]["page_end"] for p in pgs)]
        covs = [len(A & cbg(i)) / len(A) for i in cand]
        uni = len(A & set().union(*[cbg(i) for i in cand])) / len(A) if cand else 0.0
        recs.append({
            "grp": "사례집" if docs[name][0]["doc_type"] in PAGE_ONLY_TYPES else "법령형",
            "U": U, "ncand": len(cand), "best": max(covs) if covs else 0.0, "uni": uni,
        })
    return recs

def report_eval(recs):
    for grp in ("법령형", "사례집"):
        g = [q for q in recs if q["grp"] == grp]
        if not g:
            continue
        has = [q for q in g if q["ncand"] > 0]
        base = [q for q in has if q["U"] >= LOW]
        single = sum(q["best"] >= LOW for q in base)
        multi = sum(q["best"] < LOW <= q["uni"] for q in base)
        lost = sum(q["uni"] < LOW for q in base)
        log(f"  [{grp}] train {len(g)}문항 | 근거 쪽이 청크에 없음 {len(g) - len(has)} | 쪽 단위 필터 통과(U≥{LOW}) {len(base)}")
        if base:
            log(f"      단일 청크에 근거 보존(≥{LOW}): {single} ({single / len(base):.1%})"
                f" / 여러 청크 필요: {multi} ({multi / len(base):.1%}) / 합쳐도 미달: {lost}")
        log(f"      근거 쪽과 겹치는 청크 수: {qtext([q['ncand'] for q in has], (0.5, 0.9, 1.0))}")

# ---------------- 5) 실행 ----------------
VARIANTS = [("page", None)] + [("article", m) for m in MAX_TOKS]
for variant, max_tok in VARIANTS:
    label = "page" if variant == "page" else f"article_{'full' if max_tok is None else max_tok}"
    rows, viol = make_chunks(variant, max_tok)
    with open(OUT / f"chunks_{label}.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    toks = [r["n_tokens"] for r in rows]
    log("\n" + "=" * 70)
    log(f"[{label}] 청크 {len(rows)}개 | 청크당 토큰 {qtext(toks)}")
    log(f"  종류: {dict(Counter(r['kind'] for r in rows))}")
    log(f"  50토큰 미만 청크: {sum(t < 50 for t in toks)}개")
    if max_tok:
        log(f"  {max_tok}토큰 초과 청크: {sum(t > max_tok for t in toks)}개")
    if viol:
        log(f"  조 번호 역행(경계 탐지 오류 의심): {sum(viol.values())}건 / 상위 {viol.most_common(5)}")
    report_eval(eval_variant(rows))

(OUT / "chunk_report.txt").write_text("\n".join(LINES), encoding="utf-8")
log(f"\n저장 위치: {OUT}  (chunks_*.jsonl, chunk_report.txt)")