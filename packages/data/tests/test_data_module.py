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


# TODO(data): 실제 구현 테스트 (페이지 번호 1부터, 머리말 제거가 본문을 지우지 않는지, 중복 PDF, 분할 규칙 등)
