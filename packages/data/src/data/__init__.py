"""데이터 모듈 진입점. app/ 만 이 함수를 부른다 (다른 모듈은 data 를 import 하지 않는다)."""

from common.interfaces import DataProvider

from .korag import KoRAGDataProvider
from .mock.provider import MockDataProvider


def create_data_provider() -> DataProvider:
    return KoRAGDataProvider()  # 목업이 필요하면 MockDataProvider() (테스트용)


__all__ = ["KoRAGDataProvider", "MockDataProvider", "create_data_provider"]
