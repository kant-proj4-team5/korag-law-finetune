"""실제 KoRAG 데이터 파이프라인 (담당: 데이터). 이 파일과 data 패키지 안은 자유롭게 바꿔도 된다.

지켜야 할 것: common.interfaces.DataProvider 의 함수 이름·입출력, common.checks 의 규칙.
완성되면 data/__init__.py 의 create_data_provider() 가 KoRAGDataProvider() 를 돌려주게 바꾼다.

만들어 둔 것 (1단계) — convert_sources_pdfs.py (같은 폴더, 사용법은 README.md)
- 허깅페이스 parquet 받기(없을 때) → PDF 꺼내기 → 골든데이터셋 jsonl → 문서 목록(law_doc_manifest.jsonl)
- 원본 parquet · PDF · 골든데이터셋: packages/data/raw/{pdf,qa}/ , 결과 · 문서 목록: artifacts/processed/
- 문서 목록(law_doc_manifest.jsonl) 한 줄에 metadata 가 있다: parquet(출처 파일·행 번호) + pdf(producer·creator·생성/수정일, ISO 8601, 없으면 null)
- 골든데이터셋 한 줄에는 근거가 sources 로만 있다: [{doc_id, doc, pages}] (문서 여러 개·쪽 여러 개 가능). source·pages 키는 없다
- 학습 입력 청크는 contexts 로 있다: [{doc_id, doc, pages, chunk_id, chunk_text, evidence: [{article, text}]}] → QAItem.gold_chunks
  (평가 모듈의 contexts = 검색 지문과 헷갈리지 않게 계약 이름은 gold_chunks). 평가 1단계 입력(gold_passages)은 contexts 를 쓰지 않는다
- question_type 이 '예외:' 로 시작하는 문항(범위 밖 · 인젝션 등)만 sources 가 빈 목록이어도 된다
- 2단계 (이 파일): prepare() 가 raw/qa/{train,dev,val}/law_golden_dataset_*.jsonl 을 읽어서 (이름 뒤에 _xxx 를 붙인 추가 파일도 읽는다) PDF 본문 추출(최소 정리) → 문서 단위 분할(train / dev / final) → artifacts/processed/ 에 코퍼스 · 문항 저장
- 아직 없는 것: 본격 정제(머리글 · 줄바꿈 등), 답의 근거가 본문에 있는지 필터, 문서당 상한, 입력 토큰 길이 점검

튜터 데이터 가이드에서 확인할 점 (KoRAG 법률·행정)
- qa/ 의 질문 파일과 sources/ 의 PDF 파일을 받는다. 법률: train-00008 + validation-00001, 행정: train-00000 + validation-00000
- question.content = 질문, source = PDF 파일명, pages = 근거 페이지(1부터! 프로그램 인덱스는 -1), answer = 참고 답변
- 같은 PDF 가 여러 번 들어 있다 → 중복 정리. 행정은 파일명 끝에 줄바꿈이 붙은 경우가 있다 → strip
- 답의 근거가 추출 본문에 없는 문항이 있다 (예: 답의 2글자 조각 겹침 0.6 미만) → 정제 기준을 정하고 버린 이유를 남긴다
- train 은 한 문서에 몰려 있다 (법령해석사례집 63%), 평가도 한 문서에 몰려 있다 → 문서당 상한
- 입력 한도: 지시문·질문·원문을 합쳐 common.constants.MAX_INPUT_TOKENS(2,560) 이하가 되게 원문 길이를 확인한다 (common.tokens.count_prompt_tokens)
- 원본 데이터셋 리비전을 고정하면 다시 돌려도 같은 결과가 나온다
- 평가 문항(dev·final)은 학습 전에 고정하고, 답변을 본 뒤 바꾸지 않는다
- 학습 문항과 본문이 똑같은 평가 문항 수를 세어 결과에 적는다 (발제문)
"""

from __future__ import annotations

import logging
import re
from pathlib import Path, PurePosixPath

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
          "final": "items_final.jsonl", "dropped": "dropped_items.jsonl", "train_base": "items_train_base.jsonl"}
# 기본 골든 train(law_golden_dataset_train.jsonl)을 학습 문항(items_train)에 넣을지.
# False(기본): 넣지 않는다. 기본 train 의 답변은 prompt.py 형식이 아니라서 평가 참고용으로만 두고, 학습은 _hard 문항(prompt.py 형식)으로 한다.
#   뺀 문항은 items_train_base.jsonl 에 따로 저장한다.
# True: 기본 train 도 학습 문항에 넣는다 (팀이 기본 train 을 학습에 쓰기로 정하면 바꾼다. 바꾸는 것도 PR 로 남긴다).
TRAIN_INCLUDE_BASE = False

_RE_SPACES = re.compile(r"[ \t\u00a0]+")
_RE_WS = re.compile(r"\s+")
log = logging.getLogger(__name__)
# 이미지(표 · 수식) 속 글자: 검색 담당 청킹 산출물의 OCR 청크. git 에 올리지 않고 artifacts/processed/ 에 둔다
_OCR_FILES = ("ocr_chunks_train.jsonl", "ocr_chunks_val.jsonl")
_EXCEPTION_PREFIX = "예외:"  # 근거 문서가 없어도 되는 예외 문항의 question_type 머리
_RE_BLANKS = re.compile(r"\n{3,}")


def _processed(name: str) -> Path:
    return artifacts_dir("processed", name)


def _is_base_file(path: Path, tail: str) -> bool:
    """기본 골든 파일(law_golden_dataset_<분할>.jsonl)인가. _hard 처럼 이름 뒤에 붙인 추가 파일은 기본 파일이 아니다."""
    return path.stem == f"law_golden_dataset_{tail}"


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
        self._ocr: dict[tuple[str, int], list[str]] | None = None

    # ---------- 준비 ----------

    def prepare(self) -> dict:
        manifest = _read_manifest()
        # 내용(sha256)이 같은 PDF 는 같은 doc_id 로 묶는다 (계약: 내용이 같은 PDF 는 같은 doc_id)
        canon: dict[str, str] = {}
        name2id: dict[str, str] = {}
        first_by_hash: dict[str, str] = {}
        doc_folder: dict[str, str] = {}  # PDF 파일명 → 분할 폴더 (raw/pdf/<폴더>/<파일명>)
        for r in sorted(manifest, key=lambda r: r["doc"]):
            doc_folder[r["doc"]] = PurePosixPath(r["pdf_path"].replace("\\", "/")).parent.name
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
        base_train: list[QAItem] = []  # 학습 문항에서 뺀 기본 train 문항 (TRAIN_INCLUDE_BASE 가 False 일 때)
        exclude_base = not TRAIN_INCLUDE_BASE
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
                    is_exception = str(row.get("question_type", "")).startswith(_EXCEPTION_PREFIX)
                    if not reason and not sources and not is_exception:
                        reason = "sources 가 비어 있음"
                    # 계약(#43)은 빈 sources 를 train 에만 허용한다. dev/final 허용 여부는 팀 결정 대기
                    if not reason and not sources and split != "train":
                        reason = "근거 문서 없는 예외 문항은 train 에만 둔다 (dev/final 은 팀 결정 대기)"
                    gold_chunks: list[dict] = []
                    if not reason:
                        gold_chunks, reason = _gold_chunks(row, folder, name2id, doc_folder, n_pages)
                    if reason:
                        dropped.append({"qid": row["id"], "sources": row.get("sources"), "reason": reason, "file": path.name})
                        continue
                    # gold_chunks 는 있을 때만 넘긴다: common/types.py 에 gold_chunks 가 들어가기 전에도 contexts 없는 데이터는 그대로 읽힌다
                    # (contexts 가 있는데 계약이 아직 옛것이면 QAItem 이 오류를 내서 멈춘다 — 조용히 버리지 않음)
                    extra = {"gold_chunks": gold_chunks} if gold_chunks else {}
                    item = QAItem(qid=row["id"], split=split, sources=sources,
                                  question=row["question"], answer=row["answer"], **extra)
                    if exclude_base and split == "train" and _is_base_file(path, tail):
                        base_train.append(item)
                    else:
                        items[split].append(item)
        validate_split({**items, "train": items["train"] + base_train})  # 뺀 문항의 문서도 분할 검사에 센다

        # 3) 저장
        write_jsonl(_processed(_FILES["corpus"]), pages)
        for s in ("train", "dev", "final"):
            write_jsonl(_processed(_FILES[s]), items[s])
        write_jsonl(_processed(_FILES["dropped"]), dropped)
        write_jsonl(_processed(_FILES["train_base"]), base_train)
        self._corpus, self._items = pages, items
        return {"mode": "korag", "docs": len(seen), "pages": len(pages),
                "items": {s: len(v) for s, v in items.items()},
                "docs_per_split": {s: len({sc["doc_id"] for i in v for sc in i.sources}) for s, v in items.items()},
                "gold_chunks": {s: sum(1 for i in v if getattr(i, "gold_chunks", None)) for s, v in items.items()},
                "ocr_pages": len(_read_ocr()),  # 지정 원문에 OCR 글자를 붙일 수 있는 쪽 수 (0 이면 OCR 파일 없음)
                "no_sources": {s: sum(1 for i in v if not i.sources) for s, v in items.items()},
                "dropped": len(dropped),
                "train_base_excluded": len(base_train),  # 학습 문항에서 뺀 기본 train 문항 수 (TRAIN_INCLUDE_BASE=True 면 0)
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
                text = p.text
                ocr = self._ocr_texts().get((sc["doc"], pg))
                if ocr:  # PDF 글자 추출로는 안 읽히는 이미지 속 글자를 그 쪽 본문 뒤에 붙인다
                    text = text + "\n\n[이미지 글자(OCR)]\n" + "\n".join(ocr)
                out.append(Passage(chunk_id=f"gold:{sc['doc_id']}:p{pg:03d}", doc_id=sc["doc_id"], source=sc["doc"],
                                   page=pg, text=text, doc_type=p.doc_type, metadata=p.metadata))
        return out

    def _ocr_texts(self) -> dict[tuple[str, int], list[str]]:
        """(PDF 파일명, 쪽) → 그 쪽 이미지의 OCR 글자 목록. 파일이 없으면 빈 dict 와 경고 한 번 (조용히 넘기지 않음)."""
        if self._ocr is None:
            self._ocr = _read_ocr()
        return self._ocr

    def load_preference_pairs(self) -> list[PreferencePair]:
        pairs = read_jsonl(PREFERENCE_PAIRS_PATH, PreferencePair)  # 비어 있으면 DataValidationError (팀당 3쌍 이상 필수)
        validate_preference_pairs(pairs, self.load_items("train"), self.load_corpus())
        return pairs


def _gold_chunks(row: dict, folder: str, name2id: dict[str, str], doc_folder: dict[str, str],
                 n_pages: dict[str, int]) -> tuple[list[dict], str | None]:
    """골든 행의 contexts → QAItem.gold_chunks. 문제가 있으면 (빈 목록, 버린 이유).

    검사: 문서가 문서 목록에 있음, 같은 분할 폴더의 문서(문서 단위 분할), 쪽이 PDF 범위 안, evidence 문장이 청크 본문에 있음.
    contexts 의 문서는 sources 에 없어도 된다 (정보 없음 · 일부만 검색 문항에 일부러 넣은 오답 청크).
    """
    out = []
    for c in row.get("contexts") or []:
        doc_id = name2id.get(c["doc"])
        if doc_id is None:
            return [], f"contexts 에 문서 목록에 없는 PDF: {c['doc']}"
        if doc_folder.get(c["doc"]) != folder:
            return [], f"contexts 의 {c['doc']} 가 {folder} 분할 문서가 아님 (문서 단위 분할)"
        bad = [pg for pg in c["pages"] if not (isinstance(pg, int) and 1 <= pg <= n_pages[doc_id])]
        if bad:
            return [], f"contexts {c['chunk_id']} 쪽 {bad} 이 PDF({n_pages[doc_id]}쪽) 범위 밖"
        body = _RE_WS.sub("", c["chunk_text"])
        missing = [e["article"] for e in c.get("evidence") or [] if _RE_WS.sub("", e["text"]) not in body]
        if missing:
            return [], f"contexts {c['chunk_id']} evidence 문장이 청크 본문에 없음: {missing}"
        out.append({"doc_id": doc_id, "doc": c["doc"], "pages": list(c["pages"]), "chunk_id": c["chunk_id"],
                    "chunk_text": c["chunk_text"], "evidence": list(c.get("evidence") or [])})
    return out, None


def _read_ocr() -> dict[tuple[str, int], list[str]]:
    """artifacts/processed/ocr_chunks_*.jsonl → (PDF 파일명, 쪽) → OCR 글자 목록 (청크 순서).

    다시 확인이 필요하다고 표시된 청크(ocr_needs_review)는 넣지 않는다. 같은 문항이라도 OCR 파일이 있는 PC 와 없는 PC 의
    지정 원문이 달라지므로, 평가를 돌리는 사람은 모두 같은 OCR 파일을 둔다 (평가가 버전 간 입력이 다르면 비교를 멈춘다).
    """
    out: dict[tuple[str, int], list[str]] = {}
    found = []
    for name in _OCR_FILES:
        path = _processed(name)
        if not path.exists():
            continue
        found.append(name)
        for r in read_jsonl(path, allow_empty=True):
            if str(r.get("ocr_needs_review")).lower() == "true":
                continue
            for pg in range(int(r["page_start"]), int(r["page_end"]) + 1):
                out.setdefault((r["doc"], pg), []).append(r["text"])
    if not found:
        log.warning("OCR 파일(%s)이 %s 에 없습니다. 이미지 속 글자는 지정 원문에 들어가지 않습니다", ", ".join(_OCR_FILES), _processed(""))
    return out


def _read_manifest() -> list[dict]:
    try:
        return read_jsonl(_processed(_MANIFEST))
    except FileNotFoundError as e:
        raise DataValidationError(f"{_MANIFEST} 이 없습니다. convert_sources_pdfs.py --all 을 먼저 실행하세요") from e
