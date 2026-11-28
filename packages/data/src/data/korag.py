"""실제 KoRAG 데이터 파이프라인 (담당: 데이터). 이 파일과 data 패키지 안은 자유롭게 바꿔도 된다.

지켜야 할 것: common.interfaces.DataProvider 의 함수 이름·입출력, common.checks 의 규칙.
완성되면 data/__init__.py 의 create_data_provider() 가 KoRAGDataProvider() 를 돌려주게 바꾼다.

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

from pathlib import Path

from common.types import Page, Passage, PreferencePair, QAItem, Split, Stage

PREFERENCE_PAIRS_PATH = Path(__file__).resolve().parents[2] / "preference_pairs.jsonl"  # packages/data/preference_pairs.jsonl


class KoRAGDataProvider:
    """TODO(data): 각 함수를 구현한다. 구현 전에는 NotImplementedError 로 분명히 실패한다."""

    def prepare(self) -> dict:
        # TODO(data): 다운로드 → PDF 추출 → 정제 → 필터 → 문서 단위 분할 → artifacts/processed/ 에 저장
        #             common.checks.validate_split 로 분할 규칙을 확인하고, 버린 문항과 이유를 파일로 남긴다
        raise NotImplementedError("TODO(data): prepare")

    def load_corpus(self) -> list[Page]:
        raise NotImplementedError("TODO(data): load_corpus")

    def load_items(self, split: Split) -> list[QAItem]:
        raise NotImplementedError("TODO(data): load_items")

    def load_eval_items(self, stage: Stage) -> list[QAItem]:
        raise NotImplementedError("TODO(data): load_eval_items (학습 전 고정 목록)")

    def gold_passages(self, item: QAItem) -> list[Passage]:
        raise NotImplementedError("TODO(data): gold_passages")

    def load_preference_pairs(self) -> list[PreferencePair]:
        # TODO(data): PREFERENCE_PAIRS_PATH 를 common.io.read_jsonl(..., PreferencePair) 로 읽고
        #             common.checks.validate_preference_pairs(pairs, train 문항, 코퍼스) 를 통과시킨다
        raise NotImplementedError("TODO(data): load_preference_pairs")
