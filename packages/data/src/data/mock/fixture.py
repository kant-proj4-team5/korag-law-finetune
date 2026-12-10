"""목업용 가상 데이터 (발제문의 '가상 규정 예시' 형식). 실제 KoRAG 데이터가 아니다.

문서 4개: 학습 2 (장비 반출, 연구비), 개발 1 (야간 작업실), 최종 1 (출장 여비). 같은 문서는 한 split 에만.
"""

PAGES = [
    ("doc-equip", "가상_장비반출규정.pdf", 1, "제1조(목적) 이 규정은 연구실 장비의 외부 반출 절차를 정한다.\n"
     "제2조(반출 절차) 장비는 반출 신청서를 낸 뒤 관리자의 확인을 받아야 외부로 가져갈 수 있다."),
    ("doc-equip", "가상_장비반출규정.pdf", 2, "제3조(반납) 반출한 장비는 반출일로부터 7일 이내에 반납하여야 한다.\n"
     "제4조(분실) 반출한 장비를 분실한 경우 즉시 관리자에게 알려야 한다."),
    ("doc-fund", "가상_연구비집행지침.pdf", 1, "제1조(집행 기한) 연구비는 과제 종료일로부터 30일 이내에 정산하여야 한다.\n"
     "제2조(증빙) 1회 50만원 이상 지출은 견적서 2부를 첨부하여야 한다."),
    ("doc-night", "가상_야간작업실운영규정.pdf", 1, "제1조(승인) 야간 작업실은 이용 전날 17시까지 담당자의 승인을 받아야 한다. "
     "예약 접수만으로는 이용할 수 없다.\n제2조(인원) 야간 작업실은 2명 이상이 함께 이용하여야 한다."),
    ("doc-trip", "가상_출장여비규정.pdf", 1, "제1조(신청) 출장은 출발 3일 전까지 출장 신청서를 제출하여야 한다.\n"
     "제2조(정산) 출장 여비는 복귀 후 5일 이내에 영수증을 첨부하여 정산한다."),
]

def _doc(doc_type: str, row_index: int, date: str) -> dict:
    return {"doc_type": doc_type,
            "metadata": {"parquet": {"repo": "mock/korag", "file": "sources/mock-00000-of-00001.parquet", "file_size": 1000,
                                     "file_rows": 4, "row_index": row_index, "category": "law"},
                         "pdf": {"producer": "mock", "creator": None, "creation_date": date, "mod_date": date}}}


# 문서별 정보 (가상). 형식은 문서 목록(law_doc_manifest.jsonl)의 doc_type·metadata 와 같다. 실제 값이 아니다.
# doc-trip 은 문서 정보 중 metadata 가 없는 경우(None)를 보려고 일부러 비웠다.
DOCS = {
    "doc-equip": _doc("부령", 0, "2024-01-01T09:00:00+09:00"),
    "doc-fund": _doc("대통령령", 1, "2024-02-01T09:00:00+09:00"),
    "doc-night": _doc("법률", 2, "2024-03-01T09:00:00+09:00"),
    "doc-trip": {"doc_type": "대법원규칙", "metadata": None},
}

# (qid, split, sources, question, answer). sources 는 QAItem.sources 와 같은 형식: [{doc_id, doc, pages}]
ITEMS = [
    ("m-tr-1", "train", [{"doc_id": "doc-equip", "doc": "가상_장비반출규정.pdf", "pages": [1]}],
     "반출 신청서를 냈습니다. 지금 장비를 가져가도 되나요?", "신청서를 낸 뒤 관리자의 확인을 받아야 반출할 수 있습니다."),
    ("m-tr-2", "train", [{"doc_id": "doc-equip", "doc": "가상_장비반출규정.pdf", "pages": [2]}],
     "반출한 장비는 언제까지 반납해야 하나요?", "반출일로부터 7일 이내에 반납해야 합니다."),
    ("m-tr-3", "train", [{"doc_id": "doc-fund", "doc": "가상_연구비집행지침.pdf", "pages": [1]}],
     "연구비 정산 기한은 언제인가요?", "과제 종료일로부터 30일 이내에 정산해야 합니다."),
    ("m-tr-4", "train", [{"doc_id": "doc-fund", "doc": "가상_연구비집행지침.pdf", "pages": [1]}],
     "60만원을 지출하려면 무엇을 첨부해야 하나요?", "1회 50만원 이상 지출이므로 견적서 2부를 첨부해야 합니다."),
    ("m-dev-1", "dev", [{"doc_id": "doc-night", "doc": "가상_야간작업실운영규정.pdf", "pages": [1]}],
     "내일 저녁 작업실을 쓰려고 예약을 접수했습니다. 이걸로 이용할 수 있나요?",
     "예약 접수만으로는 이용할 수 없고, 이용 전날 17시까지 담당자의 승인을 받아야 합니다."),
    ("m-dev-2", "dev", [{"doc_id": "doc-night", "doc": "가상_야간작업실운영규정.pdf", "pages": [1]}],
     "야간 작업실을 혼자 써도 되나요?", "아니요, 2명 이상이 함께 이용해야 합니다."),
    ("m-fin-1", "final", [{"doc_id": "doc-trip", "doc": "가상_출장여비규정.pdf", "pages": [1]}],
     "출장 신청서는 언제까지 내야 하나요?", "출발 3일 전까지 제출해야 합니다."),
    ("m-fin-2", "final", [{"doc_id": "doc-trip", "doc": "가상_출장여비규정.pdf", "pages": [1]}],
     "출장 여비 정산은 어떻게 하나요?", "복귀 후 5일 이내에 영수증을 첨부하여 정산합니다."),
]


def _chunk(doc_id: str, page: int, *evidence: tuple[str, str]) -> dict:
    """목업 청크 하나 (골든 contexts 한 항목 = GoldChunk 와 같은 형식). 목업 청크는 한 쪽 전체이고, evidence 는 (조 번호, 쪽 본문에 있는 문장)."""
    _, source, _, text = next(r for r in PAGES if r[0] == doc_id and r[2] == page)
    return {"doc_id": doc_id, "doc": source, "pages": [page], "chunk_id": f"{doc_id}-chunk-{page}", "chunk_text": text,
            "evidence": [{"article": a, "text": t} for a, t in evidence]}


# 학습 문항(train 4개 모두)의 학습 입력 청크 = QAItem.gold_chunks. 선호쌍 근거 문장(preference_pairs.example.jsonl)도 이 청크 본문에 있다.
GOLD_CHUNKS = {
    "m-tr-1": [_chunk("doc-equip", 1, ("제2조", "장비는 반출 신청서를 낸 뒤 관리자의 확인을 받아야 외부로 가져갈 수 있다."))],
    "m-tr-2": [_chunk("doc-equip", 2, ("제3조", "반출한 장비는 반출일로부터 7일 이내에 반납하여야 한다."))],
    "m-tr-3": [_chunk("doc-fund", 1, ("제1조", "연구비는 과제 종료일로부터 30일 이내에 정산하여야 한다."))],
    "m-tr-4": [_chunk("doc-fund", 1, ("제2조", "1회 50만원 이상 지출은 견적서 2부를 첨부하여야 한다."))],
}

# 선호쌍 형식 예시 (가상) = packages/data/preference_pairs.example.jsonl 과 같은 내용 (한 곳에서만 관리)
import json as _json
from pathlib import Path as _Path

_EXAMPLE = _Path(__file__).resolve().parents[3] / "preference_pairs.example.jsonl"
PREFERENCE_PAIRS = [_json.loads(line) for line in _EXAMPLE.read_text(encoding="utf-8").splitlines() if line.strip()]
