# 05_build_law_corpus.py
# law PDF → 페이지별 코퍼스(JSONL) + 문서 목록(manifest) + 통계 보고서
# qa 통계는 train 문항만 사용한다 (최종 평가 문항으로 청킹/필터를 튜닝하지 않기 위함)
from pathlib import Path
import sys, re, json, hashlib
import pandas as pd

try:
    import pymupdf
except ImportError:
    import fitz as pymupdf

sys.stdout.reconfigure(encoding="utf-8")

# ---------------- 설정 ----------------
BASE = Path(r"C:\Users\piglo\OneDrive\Desktop\KANT LLM\페이지 PDF\98. 프로젝트\pjoject3 Fine_tuning\docs\origin")
OUT = BASE.parent / "processed"
CATEGORY = "law"
SAVE_PDF = True
TOKEN_LIMIT = 1792                      # 지시문+질문+지문 한도 (아래 통계는 '근거 지문만'의 간이 기준)
LOW_OVERLAP = 0.6
TOK_REPO = "unsloth/Qwen3-14B-unsloth-bnb-4bit"
TOK_REV = "46105e245750aad3be7fd1d81c21cb03a0e438ed"
CAPS = (1, 3, 5, 10)                    # 문서당 상한 시뮬레이션

for sub in ("docs_txt", "pdfs"):
    (OUT / sub).mkdir(parents=True, exist_ok=True)

LINES = []
def log(s=""):
    print(s)
    LINES.append(str(s))

norm = lambda s: " ".join(str(s).split())

# ---------------- 정규식 / 규칙 ----------------
RE_HEADER = re.compile(r"^\s*법제처\s+\d+\s+국가법령정보센터\s*$")
RE_ART_TITLE_ONLY = re.compile(r"^\s*제\d+조(?:의\d+)?\s*\([^)]*\)\s*$")     # 목차형: 조 제목만 있는 줄
RE_CHAPTER = re.compile(r"^\s*제\d+(?:장|절|관|편)\b")
RE_LEADER = re.compile(r"[·․‥…]{4,}\s*\d+\s*$")                              # 점선 + 쪽수 (사례집 목차)
RE_ART_START = re.compile(r"^\s*제\d+조(?:의\d+)?\s*\(")

STATUTE_TYPES = {"법률", "시행령", "시행규칙", "규칙"}

def doc_type(name: str) -> str:
    stem = name.removesuffix(".pdf")
    if "사례집" in stem: return "사례집"
    if stem.endswith("시행규칙"): return "시행규칙"
    if stem.endswith("시행령"): return "시행령"
    if stem.endswith("규칙"): return "규칙"
    if stem.endswith("법"): return "법률"
    return "기타"

def clean_text(raw: str, title: str) -> str:
    """머리글 제거 + 가운뎃점 통일 + 공백 정리. 줄바꿈은 합치지 않는다(청킹 단계에서 결정)."""
    lines = raw.replace("\r", "").split("\n")
    i = 0
    while i < len(lines) and not lines[i].strip():
        i += 1
    if i < len(lines) and RE_HEADER.match(lines[i]):
        i += 1
        j = i
        while j < len(lines) and not lines[j].strip():
            j += 1
        if j < len(lines) and norm(lines[j]) == title:       # 바로 다음 줄이 법령명(러닝 헤더)이면 제거
            i = j + 1
    out = []
    for ln in lines[i:]:
        ln = ln.replace("\uff65", "\u318d")                   # ･ → ㆍ
        ln = re.sub(r"[ \t\u3000]+", " ", ln).strip()
        if not ln and out and not out[-1]:
            continue
        out.append(ln)
    return "\n".join(out).strip()

def toc_info(clean: str):
    lines = [l for l in clean.split("\n") if l.strip()]
    n = len(lines)
    if n == 0:
        return 0.0, 0, False
    n_leader = sum(1 for l in lines if RE_LEADER.search(l))
    n_toc = sum(1 for l in lines
                if RE_ART_TITLE_ONLY.match(l) or RE_CHAPTER.match(l) or RE_LEADER.search(l))
    ratio = n_toc / n
    is_toc = (n >= 5 and ratio >= 0.6) or n_leader >= 3 or ("CONTENTS" in lines[:3])
    return ratio, n_leader, is_toc

def bigrams(s: str):
    s = re.sub(r"\s+", "", s)
    return {s[i:i + 2] for i in range(len(s) - 1)}

def qtext(series, qs=(0.5, 0.9, 0.95, 1.0)):
    s = pd.Series(series).dropna()
    if s.empty:
        return "n/a"
    return " / ".join(f"p{int(q * 100)}={s.quantile(q):.0f}" for q in qs)

# ---------------- 1) sources 읽기 ----------------
parts = []
for p in sorted((BASE / "sources").glob("*.parquet")):
    d = pd.read_parquet(p)
    d = d[d["category"] == CATEGORY].copy()
    d["split_origin"] = "train" if p.name.startswith("train") else "val"
    parts.append(d)
src = pd.concat(parts, ignore_index=True)
src["name"] = src["name"].map(norm)
src["sha256"] = src["content"].map(lambda b: hashlib.sha256(b).hexdigest())
dup_rows = src.groupby("name").size().to_dict()
conflict = src.groupby("name")["sha256"].nunique()
log(f"{CATEGORY} 행 수 {len(src)} / 고유 파일명 {src['name'].nunique()}")
log(f"이름 같고 내용 다른 PDF: {conflict[conflict > 1].index.tolist()}")
src = src.drop_duplicates("name").sort_values("name").reset_index(drop=True)

# ---------------- 2) 토크나이저 (실패하면 n_tokens=None, 값을 지어내지 않음) ----------------
tok = None
try:
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(hf_hub_download(TOK_REPO, "tokenizer.json", revision=TOK_REV))
    log(f"토크나이저 로드 OK: {TOK_REPO}@{TOK_REV[:8]}")
except Exception as e:
    log(f"[경고] 토크나이저 로드 실패 → n_tokens=None. 사유: {e}")

# ---------------- 3) PDF → 페이지 ----------------
pages, doc_meta = [], {}
for k, r in enumerate(src.to_dict("records"), start=1):
    name = r["name"]
    doc_id = "d_" + hashlib.sha1(name.encode("utf-8")).hexdigest()[:8]
    title = norm(name.removesuffix(".pdf").replace("_", " "))
    try:
        pdf = pymupdf.open(stream=r["content"], filetype="pdf")
    except Exception as e:
        log(f"열기 실패: {name} / {e}")
        continue
    n = len(pdf)
    dtype = doc_type(name)
    doc_meta[name] = {"doc_id": doc_id, "doc_type": dtype, "split_origin": r["split_origin"],
                      "n_pages": n, "sha256": r["sha256"], "pdf_bytes": len(r["content"])}
    txt = [f"##### doc_id={doc_id} | {name} | {n}쪽 | {dtype} #####\n"]
    for i, pg in enumerate(pdf, start=1):                     # 1부터 (qa의 pages와 같은 기준)
        raw = pg.get_text("text")
        clean = clean_text(raw, title)
        ratio, n_leader, is_toc = toc_info(clean)
        first = next((l for l in clean.split("\n") if l.strip()), "")
        n_art = 0 if is_toc else sum(1 for l in clean.split("\n") if RE_ART_START.match(l))
        pages.append({
            "doc_id": doc_id, "doc": name, "doc_type": dtype, "category": CATEGORY,
            "split_origin": r["split_origin"], "page": i, "n_pages": n,
            "text": raw, "text_clean": clean,
            "n_chars": len(raw.strip()), "n_chars_clean": len(clean), "n_tokens": None,
            "is_empty": len(raw.strip()) == 0, "is_toc": bool(is_toc), "toc_ratio": round(ratio, 3),
            "n_articles": n_art,
            "starts_mid_article": None if (is_toc or not first) else (not RE_ART_START.match(first)),
        })
        txt.append(f"\n===== [p.{i} / {n}] =====\n{raw}")
    pdf.close()
    (OUT / "docs_txt" / f"{doc_id}.txt").write_text("".join(txt), encoding="utf-8")
    if SAVE_PDF:
        (OUT / "pdfs" / f"{doc_id}.pdf").write_bytes(r["content"])
    if k % 10 == 0:
        log(f"  처리 {k}/{len(src)}")

# ---------------- 4) 토큰 수 ----------------
if tok is not None:
    encs = tok.encode_batch([p["text_clean"] for p in pages], add_special_tokens=False)
    for p, e in zip(pages, encs):
        p["n_tokens"] = len(e.ids)

# ---------------- 5) 저장 ----------------
with open(OUT / f"{CATEGORY}_corpus.jsonl", "w", encoding="utf-8") as f:
    for p in pages:
        f.write(json.dumps(p, ensure_ascii=False) + "\n")

df = pd.DataFrame(pages)
with open(OUT / f"{CATEGORY}_doc_manifest.jsonl", "w", encoding="utf-8") as f:
    for name, m in doc_meta.items():
        g = df[df["doc"] == name]
        tk = g["n_tokens"]
        f.write(json.dumps({
            "doc_id": m["doc_id"], "doc": name, "doc_type": m["doc_type"], "category": CATEGORY,
            "split_origin": m["split_origin"], "n_pages": m["n_pages"],
            "n_chars_total": int(g["n_chars"].sum()),
            "empty_pages": int(g["is_empty"].sum()), "toc_pages": int(g["is_toc"].sum()),
            "tokens_total": None if tk.isna().all() else int(tk.sum()),
            "tokens_max_page": None if tk.isna().all() else int(tk.max()),
            "pdf_bytes": m["pdf_bytes"], "sha256": m["sha256"], "dup_rows": int(dup_rows[name]),
            "pdf_path": f"pdfs/{m['doc_id']}.pdf", "use": None, "comment": "",
        }, ensure_ascii=False) + "\n")

# ---------------- 6) 통계 보고서: 코퍼스 ----------------
log("\n" + "=" * 70)
log("[A] 코퍼스 요약")
log(f"문서 {len(doc_meta)}개 / 총 {len(df)}쪽")
for s, g in df.groupby("split_origin"):
    log(f"  {s}: 문서 {g['doc'].nunique()}개 / {len(g)}쪽")
log(f"빈 페이지 {int(df['is_empty'].sum())}쪽 / 목차 페이지 {int(df['is_toc'].sum())}쪽")

log("\n[B] 문서 유형별 (※유형은 파일명 규칙으로 추정한 값. '기타'는 직접 확인)")
for t, g in df.groupby("doc_type"):
    line = (f"  {t}: 문서 {g['doc'].nunique()} / {len(g)}쪽 / 쪽당 글자(clean) 중앙값 {g['n_chars_clean'].median():.0f}"
            f" / 빈 {int(g['is_empty'].sum())} / 목차 {int(g['is_toc'].sum())}")
    log(line)
    if tok is not None:
        over = int((g["n_tokens"] > TOKEN_LIMIT).sum())
        log(f"      쪽당 토큰 {qtext(g['n_tokens'])} / {TOKEN_LIMIT}토큰 초과 쪽 {over}")

log("\n[C] 조문 구조 (법률·시행령·시행규칙·규칙, 목차·빈 페이지 제외)")
body = df[df["doc_type"].isin(STATUTE_TYPES) & ~df["is_toc"] & ~df["is_empty"]]
if len(body):
    log(f"  본문 쪽 {len(body)}")
    log(f"  조문 시작이 있는 쪽 비율: {(body['n_articles'] >= 1).mean():.1%}")
    log(f"  쪽 첫 줄이 조문 중간인 비율(starts_mid_article): {body['starts_mid_article'].mean():.1%}  ※문서 첫 본문 쪽은 제목 줄 때문에 과대 집계될 수 있음")
    log(f"  쪽당 조문 시작 수: 평균 {body['n_articles'].mean():.2f}")

if tok is not None:
    log("\n[D] 토큰 상위 10쪽")
    for _, r in df.sort_values("n_tokens", ascending=False).head(10).iterrows():
        log(f"  {int(r['n_tokens'])}토큰 | {r['doc']} p.{r['page']} ({r['doc_type']})")

log("\n[E] 빈 페이지가 있는 문서 (최대 20)")
for name, g in df[df["is_empty"]].groupby("doc"):
    log(f"  {name}: 빈 {len(g)}쪽 / 전체 {doc_meta[name]['n_pages']}쪽")
    if sum(1 for _ in LINES) > 5000:
        break

# ---------------- 7) 통계 보고서: qa (train 문항만) ----------------
log("\n" + "=" * 70)
log("[F] qa 통계 (train 문항만 사용 — validation 문항은 청킹/필터 튜닝에 쓰지 않는다)")
qa_parts = []
for p in sorted((BASE / "qa").glob("*.parquet")):
    if p.name.startswith("train"):
        d = pd.read_parquet(p)
        qa_parts.append(d[d["category"] == CATEGORY])
if not qa_parts:
    log("train qa 파일이 없어 건너뜀")
else:
    qa = pd.concat(qa_parts, ignore_index=True)
    page_index = {(p["doc"], p["page"]): p for p in pages}
    recs = []
    for r in qa.to_dict("records"):
        name = norm(r["source"])
        pgs = [int(x) for x in r["pages"]]
        meta = doc_meta.get(name)
        rec = {"key": f"train:{r['id']}", "source": name, "pages": ",".join(map(str, pgs)),
               "n_ev_pages": len(pgs), "doc_type": meta["doc_type"] if meta else None,
               "status": "ok", "overlap": None, "ctx_tokens": None,
               "ev_has_toc": None, "ev_has_empty": None}
        if meta is None:
            rec["status"] = "문서 없음"
        else:
            evs = [page_index.get((name, pg)) for pg in pgs]
            if any(e is None for e in evs):
                rec["status"] = "쪽 범위 밖"
            else:
                ctx = "\n".join(e["text_clean"] for e in evs)
                ab, cb = bigrams(str(r["answer"])), bigrams(ctx)
                if not ab:
                    rec["status"] = "빈 답변"
                else:
                    rec["overlap"] = round(len(ab & cb) / len(ab), 3)
                tks = [e["n_tokens"] for e in evs]
                rec["ctx_tokens"] = None if any(t is None for t in tks) else int(sum(tks))
                rec["ev_has_toc"] = any(e["is_toc"] for e in evs)
                rec["ev_has_empty"] = any(e["is_empty"] for e in evs)
        recs.append(rec)
    qdf = pd.DataFrame(recs)
    qdf.to_csv(OUT / "qa_train_overlap.csv", index=False, encoding="utf-8-sig")

    log(f"train 문항 {len(qdf)} / 상태: {qdf['status'].value_counts().to_dict()}")
    log(f"근거 쪽 수 분포: {qdf['n_ev_pages'].value_counts().sort_index().to_dict()}")
    ok = qdf[qdf["status"] == "ok"].copy()
    log(f"근거 쪽에 목차가 포함된 문항 {int(ok['ev_has_toc'].sum())} / 빈 페이지 포함 {int(ok['ev_has_empty'].sum())}")

    log("\n  문서 유형별 문항 수 / 겹침(2글자 조각, 공백 제거) 중앙값 / 0.6 미만 비율")
    for t, g in ok.groupby("doc_type"):
        log(f"    {t}: {len(g)}문항 / 중앙값 {g['overlap'].median():.2f} / <{LOW_OVERLAP} {(g['overlap'] < LOW_OVERLAP).mean():.1%}")
    log(f"  전체 겹침 분포: {qtext(ok['overlap'] * 100)} (×100)")
    log(f"  전체 겹침 {LOW_OVERLAP} 미만: {(ok['overlap'] < LOW_OVERLAP).sum()}문항 ({(ok['overlap'] < LOW_OVERLAP).mean():.1%})")

    log("\n  문서별 문항 수 상위 10")
    for name, c in ok["source"].value_counts().head(10).items():
        log(f"    {c} ({c / len(ok):.1%}) | {name}")

    if ok["ctx_tokens"].notna().any():
        log(f"\n  근거 지문 토큰 합: {qtext(ok['ctx_tokens'])}")
        log(f"  근거 지문이 {TOKEN_LIMIT}토큰 초과: {(ok['ctx_tokens'] > TOKEN_LIMIT).sum()}문항 "
            f"({(ok['ctx_tokens'] > TOKEN_LIMIT).mean():.1%})  ※지시문·질문 제외 근거만의 기준이라 실제 여유는 더 작다")
        passed = ok[(ok["overlap"] >= LOW_OVERLAP) & (ok["ctx_tokens"] <= TOKEN_LIMIT)]
    else:
        passed = ok[ok["overlap"] >= LOW_OVERLAP]
    log(f"\n  필터 통과(겹침≥{LOW_OVERLAP}"
        f"{', 지문≤' + str(TOKEN_LIMIT) if ok['ctx_tokens'].notna().any() else ''}): "
        f"{len(passed)}문항 / 문서 {passed['source'].nunique()}개")
    log("  통과 문항의 문서당 상한 시뮬레이션: " +
        ", ".join(f"상한 {c} → {int(passed.groupby('source').size().clip(upper=c).sum())}문항" for c in CAPS))
    log("  통과 문항 문서별 상위 5: " + ", ".join(f"{n}({c})" for n, c in passed["source"].value_counts().head(5).items()))

(OUT / "corpus_report.txt").write_text("\n".join(LINES), encoding="utf-8")
log(f"\n저장 위치: {OUT}")
log("  law_corpus.jsonl / law_doc_manifest.jsonl / corpus_report.txt / qa_train_overlap.csv / docs_txt/ / pdfs/")