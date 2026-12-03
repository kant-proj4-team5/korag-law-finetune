"""실제 KoRAG 데이터 파이프라인 (담당: 데이터). 이 파일과 data 패키지 안은 자유롭게 바꿔도 된다.

지켜야 할 것: common.interfaces.DataProvider 의 함수 이름·입출력, common.checks 의 규칙.
완성되면 data/__init__.py 의 create_data_provider() 가 KoRAGDataProvider() 를 돌려주게 바꾼다.

만들어 둔 것 (1단계) — convert_sources_pdfs.py (같은 폴더, 사용법은 README.md)
- 허깅페이스 parquet 받기(없을 때) → PDF 꺼내기 → 골든데이터셋 jsonl → 문서 목록(law_doc_manifest.jsonl)
- 원본 parquet · PDF · 골든데이터셋: packages/data/raw/{pdf,qa}/ , 결과 · 문서 목록: artifacts/processed/
- 문서 목록(law_doc_manifest.jsonl) 한 줄에 metadata 가 있다: parquet(출처 파일·행 번호) + pdf(producer·creator·생성/수정일, ISO 8601, 없으면 null)
- 골든데이터셋 한 줄에는 근거가 sources 로만 있다: [{doc_id, doc, pages}] (문서 여러 개·쪽 여러 개 가능). source·pages 키는 없다
- 2단계 (이 파일): prepare() 가 raw/qa/{train,dev,val}/law_golden_dataset_*.jsonl 을 읽어서 (이름 뒤에 _xxx 를 붙인 추가 파일도 읽는다) PDF 본문 추출(최소 정리) → 문서 단위 분할(train / dev / final) → artifacts/processed/ 에 코퍼스 · 문항 저장
- 아직 없는 것: 본격 정제(머리글 · 줄바꿈 등), 답의 근거가 본문에 있는지 필터, 문서당 상한, 입력 토큰 길이 점검

튜터 데이터 가이드에서 확인할 점 (KoRAG 법률·행정)
- qa/ 의 질문 파일과 sources/ 의 PDF 파일을 받는다. 법률: train-00008 + validation-00001, 행정: train-00000 + validation-00000
- question.content = 질문, source = PDF 파일명, pages = 근거 페이지(1부터! 프로그램 인덱스는 -1), answer = 참고 답변
- 같은 PDF 가 여러 번 들어 있다 → 중복 정리. 행정은 파일명 끝에 줄바꿈이 붙은 경우가 있다 → strip
- 답의 근거가 추출 본문에 없는 문항이 있다 (예: 답의 2글자 조각 겹침 0.6 미만) → 정제 기준을 정하고 버린 이유를 남긴다
- train 은 한 문서에 몰려 있다 (법령해석사례집 63%), 평가도 한 문서에 몰려 있다 → 문서당 상한
- 입력 한도: 지시문·질문·원문을 합쳐 1,792토큰 이하가 되게 원문 길이를 확인한다 (common.tokens.count_prompt_tokens)
- 원본 데이터셋 리비전을 고정하면 다시 돌려도 같은 결과가 나온다
- 평가 문항(dev·final)은 학습 전에 고정하고, 답변을 본 뒤 바꾸지 않는다
- 학습 문항과 본문이 똑같은 평가 문항 수를 세어 결과에 적는다 (발제문)
"""

from __future__ import annotations

import re
from pathlib import Path

from common.checks import validate_preference_pairs, validate_split
from common.errors import DataValidationError, IndexNotReadyError
from common.io import artifacts_dir, read_jsonl, write_jsonl
from common.types import Page, Passage, PreferencePair, QAItem, Split, Stage

DATA_DIR = Path(__file__).resolve().parents[2]  # packages/data
ROOT_DIR = DATA_DIR.parents[1]  # 프로젝트 루트 (매니페스트의 pdf_path 기준)
PREFERENCE_PAIRS_PATH = DATA_DIR / "preference_pairs.jsonl"  # packages/data/preference_pairs.jsonl
RAW_DIR = DATA_DIR / "raw"  # raw/pdf/{train,dev,val}/*.pdf , raw/qa/{train,dev,val}/law_golden_dataset_*.jsonl

# 분할 (문서 단위) 은 convert_sources_pdfs.py 가 한다 (규칙은 convert_sources_pdfs.py 의 dev_docs):
#   raw/qa/train → train, raw/qa/dev → dev (원본 train 에서 뗀 문서), raw/qa/val → final (제공받은 val, 마지막 시험용)
_QA_FILES = {"train": ("train", "train"), "dev": ("dev", "dev"), "final": ("val", "val")}  # split: (폴더, 파일명 뒤)
_MANIFEST = "law_doc_manifest.jsonl"
_FILES = {"corpus": "corpus.jsonl", "train": "items_train.jsonl", "dev": "items_dev.jsonl",
          "final": "items_final.jsonl", "dropped": "dropped_items.jsonl"}

_RE_SPACES = re.compile(r"[ \t\u00a0]+")
_RE_BLANKS = re.compile(r"\n{3,}")


def _processed(name: str) -> Path:
    return artifacts_dir("processed", name)


def _clean(text: str) -> str:
    """최소 정리: 줄 끝 공백 제거, 연속 공백 한 칸, 3줄 이상 빈 줄은 한 줄로. (본격 정제는 아직 안 함)"""
    lines = [_RE_SPACES.sub(" ", ln).strip() for ln in text.replace("\r", "").split("\n")]
    return _RE_BLANKS.sub("\n\n", "\n".join(lines)).strip()


def _read(path: Path, model=None, *, allow_empty: bool = False) -> list:
    try:
        return read_jsonl(path, model, allow_empty=allow_empty)
    except FileNotFoundError as e:
        raise IndexNotReadyError(f"{path.name} 이 없습니다. prepare() 를 먼저 실행하세요") from e


def _extract_pages(pdf_path: Path) -> list[str]:
    import pymupdf  # 데이터 모듈만 쓰는 의존성 (pyproject 에 있음)

    with pymupdf.open(pdf_path) as doc:
        return [_clean(pg.get_text("text")) for pg in doc]


class KoRAGDataProvider:
    """law 104 문서 / 골든데이터셋 → 코퍼스 · 문항 (train / dev / final). final = 제공받은 val."""

    def __init__(self) -> None:
        self._corpus: list[Page] | None = None
        self._items: dict[str, list[QAItem]] = {}

    # ---------- 준비 ----------

    def prepare(self) -> dict:
        manifest = _read_manifest()
        # 내용(sha256)이 같은 PDF 는 같은 doc_id 로 묶는다 (계약: 내용이 같은 PDF 는 같은 doc_id)
        canon: dict[str, str] = {}
        name2id: dict[str, str] = {}
        first_by_hash: dict[str, str] = {}
        for r in sorted(manifest, key=lambda r: r["doc"]):
            first_by_hash.setdefault(r["sha256"], r["doc_id"])
            name2id[r["doc"]] = first_by_hash[r["sha256"]]
            canon[r["doc_id"]] = first_by_hash[r["sha256"]]

        # 1) 코퍼스: 문서(중복 내용은 한 번만)별 쪽 본문
        pages: list[Page] = []
        seen: set[str] = set()
        for r in sorted(manifest, key=lambda r: r["doc"]):
            doc_id = name2id[r["doc"]]
            if doc_id in seen:
                continue
            seen.add(doc_id)
            pdf = ROOT_DIR / r["pdf_path"]  # raw/pdf/{train,dev,val}/<파일명>
            if not pdf.exists():
                raise DataValidationError(f"PDF 가 없습니다: {pdf} (convert_sources_pdfs.py --pdf 를 먼저 실행)")
            for no, text in enumerate(_extract_pages(pdf), start=1):
                pages.append(Page(doc_id=doc_id, source=r["doc"], page=no, text=text,
                                  doc_type=r.get("doc_type"), metadata=r.get("metadata")))
        text_of = {(p.doc_id, p.page): p.text for p in pages}
        n_pages = {}
        for p in pages:
            n_pages[p.doc_id] = max(n_pages.get(p.doc_id, 0), p.page)

        # 2) 문항: 골든데이터셋 → QAItem (근거 쪽이 없거나 비어 있으면 버리고 이유를 남긴다)
        #    raw/qa/{train,dev,val}/ 안의 law_golden_dataset_<분할>*.jsonl 을 모두 읽는다 (나중에 _xxx 를 붙여 추가한 파일 포함)
        items: dict[str, list[QAItem]] = {"train": [], "dev": [], "final": []}
        dropped: list[dict] = []
        for split, (folder, tail) in _QA_FILES.items():
            files = sorted((RAW_DIR / "qa" / folder).glob(f"law_golden_dataset_{tail}*.jsonl"))
            if not files:
                raise DataValidationError(f"{RAW_DIR / 'qa' / folder} 에 law_golden_dataset_{tail}*.jsonl 이 없습니다. "
                                          "convert_sources_pdfs.py --all 을 먼저 실행하세요 (train/dev/val 로 나눠 저장함)")
            for path in files:
                for row in _read(path, allow_empty=(split == "dev")):
                    sources, reason = [], None
                    for sc in row.get("sources") or []:
                        doc_id = name2id.get(sc["doc"])
                        if doc_id is None:
                            reason = f"문서 목록에 없는 PDF: {sc['doc']}"
                            break
                        bad = [pg for pg in sc["pages"] if pg < 1 or pg > n_pages[doc_id]]
                        empty = [pg for pg in sc["pages"] if pg not in bad and not text_of[(doc_id, pg)]]
                        if bad:
                            reason = f"{sc['doc']} 근거 쪽 {bad} 이 PDF({n_pages[doc_id]}쪽) 범위 밖"
                            break
                        if empty:
                            reason = f"{sc['doc']} 근거 쪽 {empty} 에 추출된 본문이 없음"
                            break
                        sources.append({"doc_id": doc_id, "doc": sc["doc"], "pages": [int(pg) for pg in sc["pages"]]})
                    if not reason and not sources:
                        reason = "sources 가 비어 있음"
                    if reason:
                        dropped.append({"qid": row["id"], "sources": row.get("sources"), "reason": reason, "file": path.name})
                        continue
                    items[split].append(QAItem(qid=row["id"], split=split, sources=sources,
                                               question=row["question"], answer=row["answer"]))
        validate_split(items)

        # 3) 저장
        write_jsonl(_processed(_FILES["corpus"]), pages)
        for s in ("train", "dev", "final"):
            write_jsonl(_processed(_FILES[s]), items[s])
        write_jsonl(_processed(_FILES["dropped"]), dropped)
        self._corpus, self._items = pages, items
        return {"mode": "korag", "docs": len(seen), "pages": len(pages),
                "items": {s: len(v) for s, v in items.items()},
                "docs_per_split": {s: len({sc["doc_id"] for i in v for sc in i.sources}) for s, v in items.items()},
                "dropped": len(dropped),
                "out_dir": str(_processed(""))}

    # ---------- 읽기 ----------

    def load_corpus(self) -> list[Page]:
        if self._corpus is None:
            pages = _read(_processed(_FILES["corpus"]), Page, allow_empty=True)
            if not pages:  # 계약: 비어 있으면 IndexNotReadyError
                raise IndexNotReadyError("코퍼스가 비어 있습니다. prepare() 를 먼저 실행하세요")
            self._corpus = pages
        return list(self._corpus)

    def load_items(self, split: Split) -> list[QAItem]:
        if split not in self._items:
            self._items[split] = _read(_processed(_FILES[split]), QAItem, allow_empty=True)
        return list(self._items[split])

    def load_eval_items(self, stage: Stage) -> list[QAItem]:
        # prepare() 가 학습 전에 저장한 고정 목록 (문서 단위로 나눠 매번 같은 목록·순서)
        return self.load_items(stage)

    def gold_passages(self, item: QAItem) -> list[Passage]:
        """문항의 지정 원문: item.sources 의 문서·쪽 순서대로 한 쪽당 지문 하나 (검색을 거치지 않으므로 score·rank 는 None).
        chunk_id 는 gold:<doc_id>:p<쪽 3자리>. 검색이 만드는 chunk_id(d_…#0005)와 머리표로 구분한다."""
        pages = {(p.doc_id, p.page): p for p in self.load_corpus()}
        out = []
        for sc in item.sources:
            for pg in sc["pages"]:
                p = pages.get((sc["doc_id"], pg))
                if p is None:
                    raise DataValidationError(f"qid={item.qid}: {sc['doc']} {pg}쪽이 코퍼스에 없습니다")
                out.append(Passage(chunk_id=f"gold:{sc['doc_id']}:p{pg:03d}", doc_id=sc["doc_id"], source=sc["doc"],
                                   page=pg, text=p.text, doc_type=p.doc_type, metadata=p.metadata))
        return out

    def load_preference_pairs(self) -> list[PreferencePair]:
        pairs = read_jsonl(PREFERENCE_PAIRS_PATH, PreferencePair)  # 비어 있으면 DataValidationError (팀당 3쌍 이상 필수)
        validate_preference_pairs(pairs, self.load_items("train"), self.load_corpus())
        return pairs


def _read_manifest() -> list[dict]:
    try:
        return read_jsonl(_processed(_MANIFEST))
    except FileNotFoundError as e:
        raise DataValidationError(f"{_MANIFEST} 이 없습니다. convert_sources_pdfs.py --all 을 먼저 실행하세요") from e
