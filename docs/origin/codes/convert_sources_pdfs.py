# convert_sources_pdfs.py
# 텍스트 메뉴에서 1.qa / 2.sources 를 고른다.
# 하위 메뉴에서 작업을 한 번 실행하면 끝난 뒤 바로 상위 메뉴로 돌아간다.
#
# 1.qa → 1. 골든데이터셋(qa) jsonl 변환 및 PDF 확인
#   - docs\origin\qa 의 parquet 에서 law 문항만 꺼내
#       docs\processed\qa_processed\train\law_golden_dataset_train.jsonl
#       docs\processed\qa_processed\val\law_golden_dataset_val.jsonl     로 저장한다. (문항 한 개당 한 줄)
#       (이건 데이터 본체라 jsonl 이다. 날짜 없는 고정 이름이라 다시 돌리면 같은 이름으로 덮어쓴다)
#       항목: id, split, category, source, pages, question, question_type, noised_questions, answer
#   - qa 의 source(PDF 파일명)가 같은 분할의 PDF 폴더에 있는지 확인한다.
#       train 문항의 source 는 docs\processed\pdfs\train 에, val 문항의 source 는 pdfs\val 에 있어야 확인완료다.
#       다른 분할 폴더에만 있으면 "분할 불일치"로 따로 알려 준다. (없는 파일과 구분한다)
#       같은 이름의 PDF 가 train, val 양쪽 폴더에 있는 경우도 알려 준다.
#       화면 맨 위에 "문항 N개 중 M개 확인완료 / 파일 A개 중 B개 확인완료" 를 보여 주고,
#       docs\processed\law_qa_pdf_check.json 에 source 별 결과를 저장한다. (맨 위 summary)
#
# 2.sources → 1. PDF 변환 및 결과 json 생성
#   - docs\origin\sources 의 parquet 에서 law PDF 를 꺼내
#       docs\processed\pdfs\train\<원래 파일명>.pdf , docs\processed\pdfs\val\<원래 파일명>.pdf  로 저장한다.
#       (qa 의 source 와 같은 이름. doc_id 는 파일명이 아니라 json 안의 키로만 쓴다)
#   - 예전에 d_xxxxxxxx.pdf 로 저장해 둔 파일이 있으면 새 이름으로 바꿔 준다(내용은 그대로).
#   - 저장 전에 이미 있는 PDF 개수를 알려 주고, 덮어쓸지 물어본다.
#   - 점검 결과를 docs\processed\sources_law_pdfs.json 에 들여쓰기로 보기 좋게 저장한다.
#   - 항목: doc_id, name, split, total_pages, pdf_path
#       + 있을 때만: embedded_files(첨부파일 수·이름), pdf_signatures('%PDF-' 2회 이상일 때 횟수),
#                    cases(사례집의 질의제목 수), error(열기 실패)
#   - docs\processed\law_doc_manifest.jsonl 은 실행할 때마다 새로 계산해서 기존 내용과 비교한다.
#       · 달라졌을 때만(새 PDF, 덮어쓰기, 이름 변경으로 pdf_path 가 바뀐 경우 등) 다시 만들고 기존 파일은 보관한다.
#       · 내용이 같으면 그대로 둔다. (예전에는 PDF 를 새로 쓴 경우에만 만들어서, 이름만 바꾸면 pdf_path 가 낡은 채 남았다)
#       · dup_rows 는 넣지 않는다(전부 1 이었음). use, comment 는 그대로 둔다.
#       · doc_type 은 법령 PDF 표지(앞 3쪽)의 "[기획재정부령 제1041호, …]" 같은 표기에서 공식 법령 구분을 읽어 정한다.
#         (법률 / 대통령령 / 부령 / 대법원규칙. 파일명에 '사례집'이 있으면 '사례집')
#         표지에서 못 읽으면 파일명 끝 글자로 정하고, 실행 요약에 그 개수를 보여 준다.
#       · 기존 매니페스트가 있으면 같은 doc_id 의 값(use, comment, n_chars_total, empty_pages, toc_pages,
#         tokens_total, tokens_max_page)을 이어받는다. 새 문서의 이 값들은 null (05번이 계산하던 값이라 이 스크립트는 계산하지 않는다).
#
# 결과 파일 버전 관리 (docs\processed 바로 아래: sources_law_pdfs.json, law_qa_pdf_check.json, law_doc_manifest.jsonl)
#   - 최신 파일은 날짜 없는 이름으로 만든다.
#   - 같은 이름이 이미 있으면, 기존 파일은 이름 뒤에 _현재시간(YYYYMMDDHHMMSS, 초까지)을 붙여 보관하고 새 파일을 만든다.
#     예) sources_law_pdfs.json → sources_law_pdfs_20261130185712.json
#   - 하위 폴더(qa_processed, pdfs 등)의 파일에는 적용하지 않는다.
#   - 결과 파일의 jsonl 은 지금 만들지 않는다. 다시 만들려면 아래 WRITE_RESULT_JSONL 을 True 로 바꾼다.
#
# 실행:  프로젝트 루트(pyproject.toml 이 있는 폴더)에서
#          uv run python docs\origin\codes\convert_sources_pdfs.py
#        codes 폴더 안에서 uv run python convert_sources_pdfs.py 로 돌려도 같다.
#        (경로는 현재 폴더가 아니라 이 파일의 위치로 정해진다. 이 파일은 docs\origin\codes 안에 있어야 한다.
#         다른 곳으로 옮기면 아래 BASE 한 줄만 고친다.)
from pathlib import Path
from datetime import datetime
import sys, re, json, hashlib, collections, unicodedata
import pandas as pd

try:
    import pymupdf
except ImportError:
    import fitz as pymupdf

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

# 경로는 이 파일의 위치로 정한다. (현재 폴더나 컴퓨터가 달라도 같다)
#   이 파일 : <프로젝트 루트>\docs\origin\codes\convert_sources_pdfs.py
#   BASE    : <프로젝트 루트>\docs\origin      (parquet 원본이 있는 곳)
#   OUT     : <프로젝트 루트>\docs\processed   (결과가 저장되는 곳)
BASE = Path(__file__).resolve().parents[1]
SRC = BASE / "sources"
QA_SRC = BASE / "qa"
OUT = BASE.parent / "processed"
PDF_DIR = OUT / "pdfs"
QA_OUT = OUT / "qa_processed"
MANIFEST = OUT / "law_doc_manifest.jsonl"
CATEGORY = "law"

WRITE_RESULT_JSONL = False      # True 로 바꾸면 결과 파일(sources_law_pdfs, law_qa_pdf_check)의 .jsonl 도 함께 만든다

# 매니페스트 항목 순서 (기존 파일과 같게, dup_rows 만 뺀 것)
MANIFEST_KEYS = ["doc_id", "doc", "doc_type", "category", "split_origin", "n_pages", "n_chars_total",
                 "empty_pages", "toc_pages", "tokens_total", "tokens_max_page", "pdf_bytes", "sha256",
                 "pdf_path", "use", "comment"]
MANIFEST_KEEP = ["n_chars_total", "empty_pages", "toc_pages", "tokens_total", "tokens_max_page", "use", "comment"]

# 법령 구분(doc_type) 라벨: 표지에서 읽은 공식 구분 → 매니페스트에 적는 이름. 라벨을 바꾸고 싶으면 오른쪽 값만 고친다.
KIND_LABEL = {"법률": "법률", "대통령령": "대통령령", "부령": "부령", "대법원규칙": "대법원규칙"}
# 표지의 "[법률 제19999호, …]", "[기획재정부령 제1041호, …]" 에서 종류 부분을 잡는 패턴
RE_KIND = re.compile(r"\[\s*([가-힣0-9·ㆍ\s]{1,30}?)\s*제\s*[\d\-]+\s*호")

norm = lambda s: " ".join(str(s).split())


def split_of(fname):
    if fname.startswith("train"):
        return "train"
    if fname.startswith("validation"):
        return "val"
    return "etc"


def make_doc_id(name):
    return "d_" + hashlib.sha1(name.encode("utf-8")).hexdigest()[:8]


def cover_kind(head_text):
    """표지(앞 3쪽 글)의 '[기획재정부령 제1041호, …]' 표기에서 공식 법령 구분을 읽는다. 못 읽으면 None.
    돌려주는 값: 법률 / 대통령령 / 부령(○○부령 전체) / 대법원규칙, 그 밖의 종류(총리령 등)는 표기 그대로."""
    ks = [k.strip() for k in RE_KIND.findall(head_text)]
    if not ks:
        return None
    k = collections.Counter(ks).most_common(1)[0][0]      # 표지에 여러 번 나오면 가장 많이 나온 것
    if k.endswith("부령"):
        return "부령"
    return k if k.endswith(("법률", "령", "규칙")) else None


def doc_type(name, kind=None):
    """문서 유형. 사례집은 파일명으로, 나머지는 표지에서 읽은 공식 구분(kind)으로 정한다.
    kind 를 못 읽었을 때만 파일명 끝 글자로 정한다. (이름만으로는 법원감사규칙 같은 대법원규칙을 못 맞춘다)"""
    stem = name.removesuffix(".pdf")
    if "사례집" in stem:
        return "사례집"
    if kind is None:
        if stem.endswith("규칙"):
            kind = "부령"
        elif stem.endswith(("령", "규정")):
            kind = "대통령령"
        elif stem.endswith(("법", "법률")):
            kind = "법률"
        else:
            return "기타"
    return KIND_LABEL.get(kind, kind)


def safe_name(name):
    """윈도우 파일명에 못 쓰는 글자만 _ 로 바꾼다. .pdf 가 없으면 붙인다."""
    s = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name).strip(" .") or "unnamed"
    return s if s.lower().endswith(".pdf") else s + ".pdf"


def name_key(name):
    """파일명 비교용 키: 글자 조합 방식(NFC/NFD)과 대소문자 차이를 없앤다."""
    return unicodedata.normalize("NFC", safe_name(name)).lower()


def read_law(path):
    try:
        return pd.read_parquet(path, filters=[("category", "==", CATEGORY)])
    except Exception:
        df = pd.read_parquet(path)
        return df[df["category"] == CATEGORY]


def now_ts():
    return datetime.now().strftime("%Y%m%d%H%M%S")


def archive_existing(path, ts):
    """path 가 이미 있으면 '이름_ts.확장자' 로 옮겨 보관한다. 보관한 경로(없으면 None)를 돌려준다."""
    if not path.exists():
        return None
    dst = path.with_name(f"{path.stem}_{ts}{path.suffix}")
    n = 2
    while dst.exists():                      # 같은 초 안에 또 돌린 극히 드문 경우
        dst = path.with_name(f"{path.stem}_{ts}-{n}{path.suffix}")
        n += 1
    path.replace(dst)
    return dst


def write_jsonl(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.write("\n")


def save_versioned(f_json, obj_json, f_jsonl=None, recs_jsonl=None):
    """결과 json(필요하면 jsonl 도)을 최신본 이름으로 저장하고, 기존 파일은 _시분초까지의 시각을 붙여 보관한다."""
    ts = now_ts()
    targets = [f_json]
    if WRITE_RESULT_JSONL and f_jsonl is not None:
        targets.append(f_jsonl)
    archived = [a for a in (archive_existing(t, ts) for t in targets) if a]
    write_json(f_json, obj_json)
    if WRITE_RESULT_JSONL and f_jsonl is not None:
        write_jsonl(f_jsonl, recs_jsonl)
    return archived


def ask(prompt):
    try:
        return input(prompt).strip().lower()
    except (EOFError, KeyboardInterrupt):
        print()
        return "0"


# ======================= 1. qa =======================
def convert_qa():
    files = sorted(QA_SRC.glob("*.parquet"))
    if not files:
        print(f"parquet 파일이 없습니다: {QA_SRC}")
        return 1

    # 1) 읽기 (law 만) + 한 줄씩 정리
    per = collections.defaultdict(list)
    for p in files:
        sp = split_of(p.name)
        df = read_law(p)
        print(f"읽는 중: {p.name} ({sp}) {CATEGORY} {len(df)}개")
        for r in df.to_dict("records"):
            q = r["question"]
            per[sp].append({
                "id": str(r["id"]),
                "split": sp,
                "category": r["category"],
                "source": norm(r["source"]),
                "pages": [int(x) for x in r["pages"]],
                "question": q["content"],
                "question_type": q["type"],
                "noised_questions": [str(x) for x in q["noised_questions"]],
                "answer": r["answer"],
            })
    allrows = [r for sp in per for r in per[sp]]
    if not allrows:
        print(f"{CATEGORY} 문항이 없습니다.")
        return 1

    # 2) jsonl 저장 (qa_processed\train, qa_processed\val) — 데이터 본체라 jsonl 유지
    stamp = datetime.now().strftime("%Y%m%d%H%M")
    qa_files = []
    for sp, recs in per.items():
        f = QA_OUT / sp / f"law_golden_dataset_{sp}.jsonl"
        write_jsonl(f, recs)
        qa_files.append((sp, len(recs), f))

    # 3) 같은 분할의 pdfs 폴더에 source 파일이 있는지 확인 (train 문항 → pdfs\train, val 문항 → pdfs\val)
    index = {"train": {}, "val": {}}
    for sp in ("train", "val"):
        d = PDF_DIR / sp
        if d.exists():
            for pdf in d.glob("*.pdf"):
                index[sp].setdefault(name_key(pdf.name), f"pdfs/{sp}/{pdf.name}")
    in_both = sorted(Path(index["train"][k]).name for k in index["train"] if k in index["val"])
    by_src = collections.OrderedDict()
    for r in sorted(allrows, key=lambda x: x["source"]):
        s = by_src.setdefault(r["source"], {"source": r["source"], "qa_train_rows": 0, "qa_val_rows": 0})
        s["qa_train_rows" if r["split"] == "train" else "qa_val_rows"] += 1
    checks = []
    for s in by_src.values():
        key = name_key(s["source"])
        want = [sp for sp in ("train", "val") if s[f"qa_{sp}_rows"]]     # 이 source 의 문항이 속한 분할
        hit = {sp: index[sp].get(key) for sp in ("train", "val")}         # 분할별 폴더에서 찾은 경로
        ok = all(hit[sp] for sp in want)
        rec = {**s, "pdf_found": ok, "pdf_path": hit[want[0]] if ok else None}
        if not ok:
            other = [p for p in hit.values() if p]
            if other:                                                      # 파일은 있는데 qa 분할과 다른 폴더에 있다
                rec["split_mismatch"] = True
                rec["pdf_path_found"] = other[0]
        checks.append(rec)

    rows_total = len(allrows)
    ok_src = {c["source"] for c in checks if c["pdf_found"]}
    rows_ok = sum(1 for r in allrows if r["source"] in ok_src)
    summary = {
        "rows_total": rows_total, "rows_ok": rows_ok,
        "files_total": len(checks), "files_ok": len(ok_src),
        "missing_files": [c["source"] for c in checks if not c["pdf_found"] and not c.get("split_mismatch")],
        "split_mismatch_files": [c["source"] for c in checks if c.get("split_mismatch")],
        "pdf_in_both_folders": in_both,
        "checked_at": stamp,
    }
    f_jsonl = OUT / "law_qa_pdf_check.jsonl"
    f_json = OUT / "law_qa_pdf_check.json"
    archived = save_versioned(f_json, {"summary": summary, "files": checks}, f_jsonl, checks)

    # 4) 화면 출력 (확인 결과가 맨 위)
    print("\n" + "=" * 60)
    print(f"PDF 확인: 문항 {rows_total}개 중 {rows_ok}개 확인완료"
          f" / 파일 {len(checks)}개 중 {len(ok_src)}개 확인완료")
    print("=" * 60)
    print("확인 기준: train 문항 → pdfs\\train , val 문항 → pdfs\\val")
    if not (index["train"] or index["val"]):
        print("※ pdfs\\train, pdfs\\val 에서 PDF 를 하나도 찾지 못했습니다. 2.sources 로 먼저 PDF 를 저장하세요.")
    else:
        miss = summary["missing_files"]
        if miss:
            print(f"없는 PDF {len(miss)}개:")
            for n in miss[:30]:
                print("  -", n)
            if len(miss) > 30:
                print(f"  ... 외 {len(miss) - 30}개 (json 파일에 전체 목록)")
        mism = [c for c in checks if c.get("split_mismatch")]
        if mism:
            print(f"분할 불일치 {len(mism)}개 (qa 분할과 다른 폴더에 PDF 가 있음):")
            for c in mism[:30]:
                print(f"  - {c['source']}  (qa: train {c['qa_train_rows']} / val {c['qa_val_rows']}문항, PDF 위치: {c['pdf_path_found']})")
            if len(mism) > 30:
                print(f"  ... 외 {len(mism) - 30}개 (json 파일에 전체 목록)")
        if in_both:
            print(f"※ 같은 이름의 PDF 가 train 과 val 폴더 양쪽에 있음 {len(in_both)}개:")
            for n in in_both[:30]:
                print("  -", n)
        if not (miss or mism or in_both):
            print("문제 없음: 모든 source 의 PDF 가 같은 분할 폴더에 있습니다.")
    print("\nqa 변환:")
    for sp, n, f in qa_files:
        print(f"  {sp}: {n}문항 → {f}")
    print(f"\nPDF 확인 결과 json  : {f_json}  (맨 위 summary)")
    if WRITE_RESULT_JSONL:
        print(f"PDF 확인 결과 jsonl : {f_jsonl}")
    for a in archived:
        print(f"  (기존 파일 보관: {a.name})")
    return 0


# ======================= 2. sources =======================
def inspect(name, data):
    """PDF 한 개를 열어서 쪽수·첨부·'%PDF-' 개수·사안 수를 세고, 표지의 법령 구분을 읽는다."""
    info = {"total_pages": None, "emb": 0, "emb_names": [], "sig": data.count(b"%PDF-"),
            "cases": None, "kind": None, "err": None}
    try:
        pdf = pymupdf.open(stream=data, filetype="pdf")
        info["total_pages"] = len(pdf)
        info["emb"] = pdf.embfile_count()
        if info["emb"]:
            info["emb_names"] = list(pdf.embfile_names())
        if "사례집" in name:
            info["cases"] = sum(len(re.findall(r"질의제목\s*\d+", pg.get_text())) for pg in pdf)
        else:
            info["kind"] = cover_kind("\n".join(pdf[i].get_text() for i in range(min(3, len(pdf)))))
        pdf.close()
    except Exception as e:
        info["err"] = f"{type(e).__name__}: {e}"
    return info


def write_manifest(items):
    """law_doc_manifest.jsonl 을 새로 계산하고, 기존 내용과 다를 때만 다시 만든다.
    기존 파일은 law_doc_manifest_시분초까지.jsonl 로 보관한다. 내용이 같으면 아무것도 하지 않는다.
    기존 매니페스트의 같은 doc_id 값(use, comment, 글자수·토큰 통계)은 이어받고, dup_rows 는 넣지 않는다.
    돌려주는 값: (줄 수, 새 문서 수, 보관한 기존 파일 또는 None, 다시 만들었는지)"""
    old = {}
    if MANIFEST.exists():
        for l in open(MANIFEST, encoding="utf-8"):
            if l.strip():
                r = json.loads(l)
                old[r.get("doc_id")] = r
    rows = []
    for it in sorted(items, key=lambda x: x["name"]):
        prev = old.get(it["doc_id"], {})
        row = {
            "doc_id": it["doc_id"], "doc": it["name"], "doc_type": it["doc_type"],
            "category": CATEGORY, "split_origin": it["split"], "n_pages": it["n_pages"],
            "pdf_bytes": len(it["data"]), "sha256": hashlib.sha256(it["data"]).hexdigest(),
            "pdf_path": f"pdfs/{it['split']}/{it['pdf_file']}",
        }
        for k in MANIFEST_KEEP:
            row[k] = prev.get(k, "" if k == "comment" else None)
        rows.append({k: row[k] for k in MANIFEST_KEYS})
    new_docs = sum(1 for it in items if it["doc_id"] not in old)
    if old and {r["doc_id"]: r for r in rows} == old:    # 내용이 같으면 그대로 둔다
        return len(rows), new_docs, None, False
    tmp = MANIFEST.with_name(MANIFEST.name + ".tmp")
    write_jsonl(tmp, rows)                       # 먼저 새 내용을 임시 파일에 쓰고
    arch = archive_existing(MANIFEST, now_ts())  # 기존 파일을 보관한 다음
    tmp.replace(MANIFEST)                        # 최신본을 원래 이름으로 올린다
    return len(rows), new_docs, arch, True


def convert_sources():
    files = sorted(SRC.glob("*.parquet"))
    if not files:
        print(f"parquet 파일이 없습니다: {SRC}")
        return 1

    # 1) 읽기 (law 만)
    rows = []
    for p in files:
        sp = split_of(p.name)
        df = read_law(p)
        print(f"읽는 중: {p.name} ({sp}) {CATEGORY} {len(df)}개")
        for r in df.to_dict("records"):
            rows.append({"name": norm(r["name"]), "split": sp, "data": bytes(r["content"])})

    # 2) 이름 기준 중복 제거 (이름 같고 내용 다르면 경고만 하고 먼저 나온 것 사용)
    seen, dup = {}, 0
    for r in rows:
        if r["name"] in seen:
            dup += 1
            if hashlib.sha256(seen[r["name"]]["data"]).digest() != hashlib.sha256(r["data"]).digest():
                print(f"  ※ 이름은 같은데 내용이 다름: {r['name']} (먼저 읽은 것을 사용)")
            continue
        seen[r["name"]] = r
    items = sorted(seen.values(), key=lambda x: (x["split"], x["name"]))
    used = collections.Counter()
    for it in items:
        it["doc_id"] = make_doc_id(it["name"])
        it["pdf_file"] = safe_name(it["name"])
        used[(it["split"], it["pdf_file"].lower())] += 1
        it["new_path"] = PDF_DIR / it["split"] / it["pdf_file"]
        it["old_path"] = PDF_DIR / it["split"] / f"{it['doc_id']}.pdf"
    clash = [k for k, v in used.items() if v > 1]
    if clash:
        print(f"\n※ 저장 파일명이 겹치는 것이 있어 중단합니다: {clash[:5]}")
        return 1
    print(f"\n{CATEGORY} PDF {len(rows)}행 → 고유 {len(items)}개 (이름 중복 {dup}개 제외)")

    # 3) 이미 있는 파일 확인 → 진행 여부 묻기
    exist = [it for it in items if it["new_path"].exists()]
    renam = [it for it in items if not it["new_path"].exists() and it["old_path"].exists()]
    overwrite = True
    if exist or renam:
        print(f"\n저장할 PDF {len(items)}개 중")
        print(f"  - 새 이름으로 이미 있음(중복): {len(exist)}개")
        print(f"  - 예전 d_ 이름으로 있음(새 이름으로 바꿈): {len(renam)}개")
        print("  y : 덮어쓰고 진행")
        print("  s : 중복은 건너뛰고 없는 것만 저장 (d_ 이름은 새 이름으로 바꿈, 결과 json 은 전체를 만듭니다)")
        print("  n : 취소 (아무것도 저장하지 않음)")
        while True:
            c = ask("진행하시겠습니까? [y/s/n] > ")
            if c in ("y", "s", "n", "0"):
                break
            print("y, s, n 중에서 입력하세요.")
        if c in ("n", "0"):
            print("취소했습니다. 아무것도 저장하지 않았습니다.")
            return 0
        overwrite = (c == "y")

    # 4) 변환: PDF 저장(필요하면 d_ 이름 변경) + 점검 결과 수집
    OUT.mkdir(parents=True, exist_ok=True)
    records, saved = [], collections.Counter()
    for i, it in enumerate(items, 1):
        path = it["new_path"]
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists() and it["old_path"].exists():
            it["old_path"].replace(path)
            saved["이름 변경"] += 1
            if overwrite:
                path.write_bytes(it["data"])
        elif path.exists() and not overwrite:
            saved["건너뜀"] += 1
        else:
            saved["덮어씀" if path.exists() else "새로 저장"] += 1
            path.write_bytes(it["data"])
        info = inspect(it["name"], it["data"])
        it["n_pages"] = info["total_pages"]
        it["kind"] = info["kind"]
        it["doc_type"] = doc_type(it["name"], info["kind"])

        rec = {"doc_id": it["doc_id"], "name": it["name"], "split": it["split"],
               "total_pages": info["total_pages"],
               "pdf_path": f"pdfs/{it['split']}/{it['pdf_file']}"}
        if info["emb"]:
            rec["embedded_files"] = {"count": info["emb"], "names": info["emb_names"]}
        if info["sig"] > 1:
            rec["pdf_signatures"] = info["sig"]
        if info["cases"] is not None:
            rec["cases"] = info["cases"]
        if info["err"]:
            rec["error"] = info["err"]
        records.append(rec)
        if i % 20 == 0 or i == len(items):
            print(f"  처리 {i}/{len(items)}")

    # 5) 결과 저장 (최신본은 날짜 없는 이름, 기존 파일은 _현재시간을 붙여 보관)
    f_jsonl = OUT / "sources_law_pdfs.jsonl"
    f_json = OUT / "sources_law_pdfs.json"
    archived = save_versioned(f_json, records, f_jsonl, records)

    # 6) 매니페스트: 새로 계산해서 기존과 비교하고, 달라졌을 때만 다시 만든다 (이름만 바꾼 경우도 포함)
    man = write_manifest(items)

    # 7) 요약
    print("\n" + "=" * 60)
    print("완료")
    for sp in ("train", "val", "etc"):
        g = [r for r in records if r["split"] == sp]
        if g:
            print(f"  {sp}: PDF {len(g)}개 / 전체 {sum(r['total_pages'] or 0 for r in g)}쪽")
    print("  PDF 저장: " + " / ".join(f"{k} {v}" for k, v in saved.items()))
    print(f"  첨부파일 있는 PDF: {sum(1 for r in records if 'embedded_files' in r)}개")
    print(f"  '%PDF-' 2회 이상(이어 붙인 파일): {sum(1 for r in records if 'pdf_signatures' in r)}개")
    print(f"  열기 실패: {sum(1 for r in records if 'error' in r)}개")
    tc = collections.Counter(it["doc_type"] for it in items)
    print("  문서 유형   : " + " / ".join(f"{k} {v}" for k, v in sorted(tc.items(), key=lambda x: -x[1])))
    nokind = [it["name"] for it in items if "사례집" not in it["name"] and it["kind"] is None]
    if nokind:
        print(f"  ※ 표지에서 법령 구분을 읽지 못해 파일명으로 정한 문서 {len(nokind)}개: {nokind[:3]}")
    print(f"  PDF 위치    : {PDF_DIR}\\train , {PDF_DIR}\\val")
    print(f"  결과 json   : {f_json}")
    if WRITE_RESULT_JSONL:
        print(f"  결과 jsonl  : {f_jsonl}")
    for a in archived:
        print(f"  (기존 파일 보관: {a.name})")
    n, new_docs, arch, changed = man
    if changed:
        print(f"  매니페스트  : {MANIFEST}  ({n}줄, 새 문서 {new_docs}개)")
        if arch:
            print(f"  (기존 파일 보관: {arch.name})")
        if new_docs:
            print("  ※ 새 문서의 n_chars_total, empty_pages, toc_pages, tokens_* 는 null 입니다(05번이 계산하던 값).")
    else:
        print(f"  매니페스트  : 내용이 이전과 같아 그대로 두었습니다. ({MANIFEST.name}, {n}줄)")
    return 0


# ======================= 메뉴 =======================
def menu_qa():
    while True:
        print("\n[1. qa]")
        print("  1. qa jsonl 변환 및 PDF 확인")
        print("  0. 뒤로")
        c = ask("번호 입력 > ")
        if c == "1":
            convert_qa()
            print("\n[1. qa] 작업이 끝났습니다. 상위 메뉴로 돌아갑니다.")
            return
        elif c == "0":
            return
        else:
            print("없는 번호입니다.")


def menu_sources():
    while True:
        print("\n[2. sources]")
        print("  1. PDF 변환 및 결과 json 파일 생성")
        print("  0. 뒤로")
        c = ask("번호 입력 > ")
        if c == "1":
            convert_sources()
            print("\n[2. sources] 작업이 끝났습니다. 상위 메뉴로 돌아갑니다.")
            return
        elif c == "0":
            return
        else:
            print("없는 번호입니다.")


def main():
    print(f"기준 폴더(원본): {BASE}")
    print(f"결과 폴더      : {OUT}")
    for label, p in (("sources", SRC), ("qa", QA_SRC)):
        if not p.exists():
            print(f"  ※ {label} 폴더가 없습니다: {p}")
            print("     (이 파일이 docs\\origin\\codes 안에 있는지 확인하세요)")
    while True:
        print("\n=== 작업 선택 ===")
        print("  1. qa")
        print("  2. sources")
        print("  0. 종료")
        c = ask("번호 입력 > ")
        if c == "1":
            menu_qa()
        elif c == "2":
            menu_sources()
        elif c == "0":
            print("종료합니다.")
            return 0
        else:
            print("없는 번호입니다.")


if __name__ == "__main__":
    sys.exit(main())
