"""chunking.py: 모든 청크 행에 description 칸이 있다. 값이 없으면 빈 문자열, 관계법령처럼 값이 있으면 그 값을 둔다."""

from retrieval.chunking import ChunkWriter, Line, ocr_chunks

DOCUMENT = {"doc_id": "d_test", "doc": "테스트법.pdf", "doc_type": "법률", "split": "train"}


def writer():
    return ChunkWriter(DOCUMENT, set(), len, 1200, 350)


def test_chunk_without_description_gets_empty_field():
    w = writer()
    w.add("hang", [Line(1, 0, "① 본문입니다.")], "① 본문입니다.", "테스트법 제1조(목적)")
    assert w.rows[0]["description"] == ""


def test_existing_description_is_kept():
    w = writer()
    w.add("관계법령", [Line(1, 0, "제7조(등록)")], "제7조(등록)", "[안건 22-0001 관계법령]", description="관광진흥법 제7조")
    assert w.rows[0]["description"] == "관광진흥법 제7조"


def test_ocr_chunk_gets_empty_field():
    rows = ocr_chunks(DOCUMENT, 1, 0, (0.0, 0.0, 10.0, 10.0), ["표 안의 글자"], None, "text", 0, len, 1200)
    assert rows and all(row["description"] == "" for row in rows)
