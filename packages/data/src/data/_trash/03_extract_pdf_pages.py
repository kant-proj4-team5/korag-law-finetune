# 03_extract_pdf_pages.py
# sources parquet(PDF bytes) -> 페이지별 JSONL + 문서 목록(manifest) + 사람이 읽는 txt
from pathlib import Path
import json, hashlib
import pandas as pd

try:
    import pymupdf
except ImportError:
    import fitz as pymupdf      # 구버전 pymupdf

CATEGORY = "law"        # 행정으로 테스트하려면 "administration"
SAVE_PDF = True         # False면 PDF 파일은 저장하지 않음

BASE = Path(r"C:\Users\piglo\OneDrive\Desktop\KANT LLM\페이지 PDF\98. 프로젝트\pjoject3 Fine_tuning\docs\origin")
OUT = BASE.parent / "processed"
for sub in ["docs_txt", "pdfs"]:
    (OUT / sub).mkdir(parents=True, exist_ok=True)

norm = lambda s: " ".join(str(s).split())      # 공백·줄바꿈 정리

# 1) 읽기 + 카테고리 필터
parts = []
for p in sorted((BASE / "sources").glob("*.parquet")):
    d = pd.read_parquet(p)
    print(p.name, d["category"].value_counts().to_dict())
    d = d[d["category"] == CATEGORY].copy()
    d["split_origin"] = "train" if p.name.startswith("train") else "val"
    parts.append(d)
src = pd.concat(parts, ignore_index=True)
src["name"] = src["name"].map(norm)
print(f"{CATEGORY} 행 수:", len(src), "/ 고유 파일명:", src["name"].nunique())
if src.empty:
    raise SystemExit("해당 category 행이 없습니다. 받은 shard를 확인하세요.")

# 2) 파일명 기준 중복 제거 (이름 같은데 내용 다르면 경고)
src["sha256"] = src["content"].map(lambda b: hashlib.sha256(b).hexdigest())
g = src.groupby("name")
print("이름 같고 내용 다른 PDF:", g["sha256"].nunique()[lambda s: s > 1].index.tolist())
dup_rows = g.size().to_dict()
src = src.drop_duplicates("name").sort_values("name").reset_index(drop=True)

# 3) 페이지별 추출
n_docs = n_pages_total = 0
problem_docs = []
pages_f = open(OUT / f"{CATEGORY}_corpus.jsonl", "w", encoding="utf-8")
manifest_f = open(OUT / f"{CATEGORY}_doc_manifest.jsonl", "w", encoding="utf-8")

for r in src.to_dict("records"):
    name = r["name"]
    doc_id = "d_" + hashlib.sha1(name.encode("utf-8")).hexdigest()[:8]
    try:
        pdf = pymupdf.open(stream=r["content"], filetype="pdf")
    except Exception as e:
        print("열기 실패:", name, e)
        problem_docs.append(name)
        continue

    n = len(pdf)
    total = empty = 0
    txt_lines = [f"##### doc_id={doc_id} | {name} | {n}쪽 #####\n"]
    for i, page in enumerate(pdf, start=1):            # page는 1부터 (qa의 pages와 같은 기준)
        text = page.get_text("text")
        n_chars = len(text.strip())
        total += n_chars
        is_empty = n_chars == 0
        empty += is_empty
        pages_f.write(json.dumps({
            "doc_id": doc_id, "doc": name, "category": CATEGORY,
            "split_origin": r["split_origin"], "page": i, "n_pages": n,
            "text": text, "n_chars": n_chars, "is_empty": is_empty,
        }, ensure_ascii=False) + "\n")
        txt_lines.append(f"\n===== [p.{i} / {n}] =====\n{text}")

    (OUT / "docs_txt" / f"{doc_id}.txt").write_text("".join(txt_lines), encoding="utf-8")
    if SAVE_PDF:
        (OUT / "pdfs" / f"{doc_id}.pdf").write_bytes(r["content"])

    manifest_f.write(json.dumps({
        "doc_id": doc_id, "doc": name, "category": CATEGORY,
        "split_origin": r["split_origin"], "n_pages": n,
        "n_chars_total": total, "empty_pages": empty,
        "pdf_bytes": len(r["content"]), "sha256": r["sha256"],
        "dup_rows": dup_rows[name], "pdf_path": f"pdfs/{doc_id}.pdf",
        "use": None, "comment": "",
    }, ensure_ascii=False) + "\n")

    n_docs += 1
    n_pages_total += n
    if empty > 0:
        problem_docs.append(f"{name} (빈 페이지 {empty}/{n})")

pages_f.close()
manifest_f.close()

print("=" * 50)
print(f"저장 완료: {OUT}")
print(f"문서 {n_docs}개 / 총 {n_pages_total}페이지")
print("빈 페이지가 있거나 열기 실패한 문서:", len(problem_docs))
for x in problem_docs[:20]:
    print("  -", x)