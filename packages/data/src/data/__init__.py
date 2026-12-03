"""데이터 모듈 진입점. app/ 만 이 함수를 부른다 (다른 모듈은 data 를 import 하지 않는다)."""

import logging
import os

from common.interfaces import DataProvider

from .korag import KoRAGDataProvider
from .mock.provider import MockDataProvider

log = logging.getLogger(__name__)


def create_data_provider() -> DataProvider:
    """DATA_PROVIDER=korag 이면 실데이터, 그 외(기본)는 목업.

    CI·docker 에는 artifacts/processed 가 없으므로 기본값은 mock 이다.
    실데이터를 쓰려면 prepare-data 실행 후 DATA_PROVIDER=korag 로 지정한다.
    """
    mode = os.getenv("DATA_PROVIDER", "mock").strip().lower()
    if mode == "korag":
        log.warning("DataProvider = KoRAG (실데이터, DATA_PROVIDER=korag)")
        return KoRAGDataProvider()
    log.warning("DataProvider = MOCK (목업, 실데이터는 DATA_PROVIDER=korag)")
    return MockDataProvider()


__all__ = ["KoRAGDataProvider", "MockDataProvider", "create_data_provider"]
