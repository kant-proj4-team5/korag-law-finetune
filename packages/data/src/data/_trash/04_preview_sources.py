# 04_preview_sources.py
# 법률 PDF 3개의 원문 앞부분 + 연결된 qa 질문/근거 페이지를 출력해서 데이터 구조를 눈으로 확인
from pathlib import Path
import sys
import pandas as pd

try:
    import pymupdf
except ImportError:
    import fitz as pymupdf

sys.stdout.reconfigure(encoding="utf-8")        # 윈도우 콘솔 한글 깨짐 방지

BASE = Path(r"C:\Users\piglo\OneDrive\Desktop\KANT LLM\페이지 PDF\98. 프로젝트\pjoject3 Fine_tuning\docs\origin")
OUT = BASE.parent / "processed"
OUT.mkdir(parents=True, exist_ok=True)

# 보고 싶은 문서 (파일명이 없으면 law 문서 중 앞에서부터 자동으로 채움)
PICK = [
    "출입국관리법_시행규칙.pdf",
    "상공회의소법.pdf",
    "2023_상반기_법령해석사례집(상).pdf",
]
N_DOCS = 3          # 보여줄 문서 수
FIRST_PAGES = 2     # 문서 앞쪽 몇 페이지를 보여줄지
CHARS = 700         # 페이지당 출력 글자 수

norm = lambda s: " ".join(str(s).split())
lines = []
def log(s=""):
    print(s)
    lines.append(s)

# 1) sources: law PDF 모으기
rows = []
for p in sorted((BASE / "sources").glob("*.parquet")):
    d = pd.read_parquet(p)
    d = d[d["category"] == "law"].copy()
    d["file"] = p.name
    rows.append(d)
src = pd.concat(rows, ignore_index=True)
src["name"] = src["name"].map(norm)
src = src.drop_duplicates("name").set_index("name")
log(f"law PDF 수: {len(src)}")

# 2) 볼 문서 고르기
names = [n for n in PICK if n in src.index]
for n in sorted(src.index):
    if len(names) >= N_DOCS:
        break
    if n not in names:
        names.append(n)
names = names[:N_DOCS]
log("미리보기 대상: " + " | ".join(names))

# 3) qa: law 질문
qa = pd.concat([pd.read_parquet(p) for p in sorted((BASE / "qa").glob("*.parquet"))])
qa = qa[qa["category"] == "law"].copy()
qa["source"] = qa["source"].map(norm)

# 4) 출력
for name in names:
    r = src.loc[name]
    pdf = pymupdf.open(stream=r["content"], filetype="pdf")
    log("\n" + "=" * 70)
    log(f"[문서] {name}  |  파일: {r['file']}  |  {len(pdf)}쪽  |  {len(r['content']):,} bytes")

    for i in range(min(FIRST_PAGES, len(pdf))):
        text = pdf[i].get_text("text")
        log(f"\n--- p.{i + 1} (앞 {CHARS}자 / 전체 {len(text.strip())}자) ---")
        log(text[:CHARS])

    q = qa[qa["source"] == name]
    log(f"\n[이 문서에 걸린 qa 질문 수] {len(q)}")
    if len(q):
        row = q.iloc[0]
        pages = [int(x) for x in row["pages"]]
        log(f"질문: {row['question']['content']}")
        log(f"유형: {row['question']['type']}  |  근거 pages(1부터): {pages}")
        log(f"참고 답변: {row['answer']}")
        for pg in pages[:2]:
            if 1 <= pg <= len(pdf):
                text = pdf[pg - 1].get_text("text")          # 1부터 시작이라 -1
                log(f"\n--- 근거 페이지 p.{pg} (앞 {CHARS}자) ---")
                log(text[:CHARS])

(OUT / "preview_sources.txt").write_text("\n".join(lines), encoding="utf-8")
log(f"\n저장: {OUT / 'preview_sources.txt'}")