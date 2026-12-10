"""검색 모듈 테스트 (담당: 검색). 자유롭게 추가한다."""

from common.types import Page
from retrieval import MockKeywordRetriever


def test_mock_finds_page_with_shared_words():
    pages = [Page(doc_id="a", source="a.pdf", page=1, text="야간 작업실 승인 규정"),
             Page(doc_id="b", source="b.pdf", page=1, text="출장 여비 정산")]
    res = MockKeywordRetriever(pages).retrieve("야간 작업실 예약", 2)
    assert res[0].doc_id == "a"
    assert res[0].pages == [1]  # #42 계약: 목업도 걸친 쪽(한 쪽)을 pages 에 넣는다


def test_mock_keeps_doc_info():
    """검색 결과 지문은 Page 의 문서 정보(doc_type·metadata)를 그대로 가진다."""
    info = {"doc_type": "부령", "metadata": {"pdf": {"producer": "x", "creation_date": "2024-06-29T00:27:23+09:00"}}}
    pages = [Page(doc_id="a", source="a.pdf", page=1, text="야간 작업실 승인 규정", **info),
             Page(doc_id="b", source="b.pdf", page=1, text="출장 여비 정산")]
    res = MockKeywordRetriever(pages).retrieve("야간 작업실 예약", 2)
    assert (res[0].doc_type, res[0].metadata) == (pages[0].doc_type, pages[0].metadata)


# TODO(retrieval): BM25 구현 테스트 (조사 처리, 청크 경계에서 본문 누락 없음, 같은 입력 같은 chunk_id 등)
