"""build-sft-data 의 학습 입력: 문항의 gold_chunks 만 쓰고 쪽 본문으로 대신하지 않는다.

데이터 목업에는 아직 gold_chunks 가 없어서, 목업 train 문항에 테스트용 청크를 붙이거나 떼는 감싸개(_Chunks)를 쓴다.
"""

import pytest

import generation
from app import cli
from common.errors import DataValidationError
from common.io import artifacts_dir, read_jsonl
from common.types import QAItem


def _with_chunks(it: QAItem) -> QAItem:
    """근거 청크 1개(근거 문서) + 일부러 넣은 오답 청크 1개(다른 문서)를 붙인다."""
    src = it.sources[0]
    ev = f"[근거 청크 {it.qid}] 반출한 장비는 정해진 기한 안에 반납한다."
    chunks = [
        {"doc_id": src["doc_id"], "doc": src["doc"], "pages": src["pages"], "chunk_id": f"{it.qid}#ev", "chunk_text": ev,
         "evidence": [{"article": "제3조", "text": ev}]},
        {"doc_id": "doc-other", "doc": "가상_다른문서.pdf", "pages": [3, 2], "chunk_id": f"{it.qid}#x",
         "chunk_text": f"[오답 청크 {it.qid}] 관계없는 조문."},
    ]
    return QAItem.model_validate({**it.model_dump(), "gold_chunks": chunks})


class _Chunks:
    """데이터 목업을 감싸 train 문항의 gold_chunks 를 정한다: only 에 든 qid 만 청크를 붙이고 나머지는 뗀다 (None = 전부)."""

    def __init__(self, base, only=None):
        self._base, self._only = base, only

    def __getattr__(self, name):
        return getattr(self._base, name)

    def load_items(self, split):
        items = self._base.load_items(split)
        if split != "train":
            return items
        return [_with_chunks(it) if self._only is None or it.qid in self._only
                else QAItem.model_validate({**it.model_dump(), "gold_chunks": []}) for it in items]


def _build(dp, count):
    return cli.build_sft_data(dp, generation.create_generator(count), count)


def test_chunk_passages_keep_chunks_doc_and_pages(mock_data):
    it = _with_chunks(mock_data.load_items("train")[0])
    ps = {p.chunk_id: p for p in cli._chunk_passages(it)}
    assert sorted(ps) == sorted(c.chunk_id for c in it.gold_chunks)  # 빠지거나 늘지 않는다 (순서만 섞는다)
    x = ps[f"{it.qid}#x"]
    assert (x.doc_id, x.source, x.page, x.pages) == ("doc-other", "가상_다른문서.pdf", 2, [2, 3])
    assert ps[f"{it.qid}#ev"].text == it.gold_chunks[0].chunk_text
    assert all(p.score is None and p.rank is None for p in ps.values())


def _many_chunks(it: QAItem, n: int = 6) -> QAItem:
    chunks = [{"doc_id": "d", "doc": "d.pdf", "pages": [1], "chunk_id": f"{it.qid}#{i}", "chunk_text": f"청크 {i}"} for i in range(n)]
    return QAItem.model_validate({**it.model_dump(), "gold_chunks": chunks})


def test_chunk_passages_shuffle_is_fixed_per_item(mock_data):
    """같은 문항은 몇 번을 돌려도 같은 순서, 문항마다 순서가 다르다 (데이터에 적힌 순서를 그대로 쓰지 않는다)."""
    items = [_many_chunks(it) for it in mock_data.load_items("train")]
    orders = [[p.chunk_id.split("#")[1] for p in cli._chunk_passages(it)] for it in items]
    assert orders == [[p.chunk_id.split("#")[1] for p in cli._chunk_passages(it)] for it in items]
    assert any(o != [str(i) for i in range(6)] for o in orders)
    assert len({tuple(o) for o in orders}) > 1


def test_sft_and_dpo_input_is_gold_chunks_not_pages(mock_data, count):
    summary = _build(_Chunks(mock_data), count)
    train = mock_data.load_items("train")
    assert summary["sft"] == len(train) and summary["excluded"] == 0
    it = train[0]
    rows = {r["id"]: r for r in read_jsonl(artifacts_dir("finetune", "sft_train.jsonl"))}
    user = rows[it.qid]["messages"][1]["content"]
    assert f"[근거 청크 {it.qid}]" in user and f"[오답 청크 {it.qid}]" in user  # 근거 · 오답 청크가 둘 다 (순서는 섞임)
    assert mock_data.gold_passages(it)[0].text not in user  # 쪽 본문은 넣지 않는다
    pairs = read_jsonl(artifacts_dir("finetune", "dpo_pairs.jsonl"))
    assert len(pairs) >= 3 and all(f"[근거 청크 {p['id']}]" in p["prompt"][1]["content"] for p in pairs)  # DPO 도 같은 청크


def test_items_without_chunks_are_excluded_with_reason(mock_data, count):
    pair_qids = {p.qid for p in mock_data.load_preference_pairs()}
    summary = _build(_Chunks(mock_data, only=pair_qids), count)
    no_chunk = {it.qid for it in mock_data.load_items("train")} - pair_qids
    assert no_chunk and summary["sft"] == len(pair_qids) and summary["excluded_no_chunks"] == len(no_chunk)
    excluded = read_jsonl(artifacts_dir("finetune", "sft_excluded.jsonl"))
    assert {e["qid"]: e["reason"] for e in excluded} == {q: "no_gold_chunks" for q in no_chunk}


def test_pair_without_chunks_is_skipped_and_sft_still_built(mock_data, count, caplog):
    """DPO 는 선택이라, 청크 없는 선호쌍은 그 쌍만 빼고 SFT 데이터는 그대로 만든다."""
    pair_qid = mock_data.load_preference_pairs()[0].qid
    others = {it.qid for it in mock_data.load_items("train")} - {pair_qid}
    summary = _build(_Chunks(mock_data, only=others), count)
    assert summary["sft"] == len(others) and summary["pairs_excluded_no_chunks"] == 1
    pairs = read_jsonl(artifacts_dir("finetune", "dpo_pairs.jsonl"))
    assert pair_qid not in {p["id"] for p in pairs} and len(pairs) == summary["preference_pairs"]
    assert pair_qid in caplog.text and "3쌍보다 적음" in caplog.text  # 목업은 딱 3쌍이라 하나 빠지면 경고에 적는다


def test_no_chunks_at_all_stops_instead_of_using_pages(mock_data, count):
    with pytest.raises(DataValidationError, match="0개"):
        _build(_Chunks(mock_data, only=set()), count)
