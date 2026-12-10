"""데이터 모듈 테스트 (담당: 데이터). 자유롭게 추가한다. 다른 모듈의 내부는 검사하지 않는다."""

from data import MockDataProvider


def test_mock_eval_items_are_fixed():
    dp = MockDataProvider()
    assert [i.qid for i in dp.load_eval_items("final")] == [i.qid for i in dp.load_eval_items("final")]


def test_example_pairs_file_matches_schema():
    from pathlib import Path

    from common.io import read_jsonl
    from common.types import PreferencePair

    pairs = read_jsonl(Path(__file__).resolve().parents[1] / "preference_pairs.example.jsonl", PreferencePair)
    assert len(pairs) >= 3


def test_mock_corpus_has_doc_info():
    """목업 코퍼스에는 문서 정보가 있는 문서와 없는 문서가 모두 있다 (없을 때도 코드가 깨지지 않는지 보려고)."""
    corpus = MockDataProvider().load_corpus()
    assert any(p.doc_type and p.metadata for p in corpus)
    assert any(p.metadata is None for p in corpus)


def test_mock_train_items_all_have_gold_chunks():
    """목업 train 문항은 모두 학습 입력 청크(gold_chunks)가 있고, 근거 청크의 문서는 sources 안에 있다."""
    items = MockDataProvider().load_items("train")
    assert items and all(i.gold_chunks for i in items)
    for i in items:
        assert any(c.evidence for c in i.gold_chunks)
        assert {c.doc_id for c in i.gold_chunks if c.evidence} <= {sc["doc_id"] for sc in i.sources}


def test_mock_pairs_evidence_is_in_gold_chunks():
    """선호쌍 근거 문장은 그 문항의 gold_chunks 본문에 있다 (load_preference_pairs 가 검사한다)."""
    dp = MockDataProvider()
    train = {i.qid: i for i in dp.load_items("train")}
    pairs = dp.load_preference_pairs()
    assert len(pairs) >= 3 and all(train[p.qid].gold_chunks for p in pairs)


def test_base_train_file_is_told_apart_from_hard():
    """기본 골든 파일만 기본 파일이다. _hard 처럼 이름 뒤에 붙인 파일은 아니다."""
    from pathlib import Path

    from data.korag import _is_base_file

    assert _is_base_file(Path("law_golden_dataset_train.jsonl"), "train")
    assert not _is_base_file(Path("law_golden_dataset_train_hard.jsonl"), "train")
    assert not _is_base_file(Path("law_golden_dataset_dev.jsonl"), "train")


def test_base_train_is_not_used_for_training_by_default():
    """기본 골든 train 은 학습 문항에 넣지 않는 것이 기본값이다 (prompt.py 형식이 아니라서). 바꾸려면 TRAIN_INCLUDE_BASE 를 PR 로 바꾼다."""
    from data.korag import TRAIN_INCLUDE_BASE

    assert TRAIN_INCLUDE_BASE is False


# TODO(data): 실제 구현 테스트 (페이지 번호 1부터, 머리말 제거가 본문을 지우지 않는지, 중복 PDF, 분할 규칙 등)
