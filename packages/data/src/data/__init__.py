"""데이터 모듈 진입점. app/ 만 이 함수를 부른다 (다른 모듈은 data 를 import 하지 않는다)."""

import logging
import os

from common.interfaces import DataProvider

from .korag import _FILES, KoRAGDataProvider, _processed
from .mock.provider import MockDataProvider

log = logging.getLogger(__name__)


def create_data_provider() -> DataProvider:
    """DATA_PROVIDER=korag|mock 으로 고정할 수 있다. 지정이 없으면 prepare-data 결과가 있을 때만 KoRAG.

    CI·docker 에는 artifacts/processed 가 없어 자동으로 mock 이 된다.
    korag 로 고정했는데 데이터가 없으면 숨기지 않고 IndexNotReadyError 로 멈춘다.
    """
    mode = os.getenv("DATA_PROVIDER", "").strip().lower()  # 환경변수 DATA_PROVIDER 의 값 (없으면 "")
    if mode == "korag":
        log.warning("DataProvider = KoRAG (DATA_PROVIDER=korag)")
        return KoRAGDataProvider()
    if mode == "mock":
        log.warning("DataProvider = MOCK (DATA_PROVIDER=mock)")
        return MockDataProvider()
    if mode:
        raise ValueError(f"DATA_PROVIDER 는 korag 또는 mock 이어야 합니다: {mode!r}")
    if _processed(_FILES["corpus"]).exists():
        log.warning("DataProvider = KoRAG (artifacts/processed 있음. 고정하려면 DATA_PROVIDER)")
        return KoRAGDataProvider()
    log.warning("DataProvider = MOCK (artifacts/processed 없음 → 목업. 실데이터는 prepare-data 후)")
    return MockDataProvider()


__all__ = ["KoRAGDataProvider", "MockDataProvider", "create_data_provider"]
