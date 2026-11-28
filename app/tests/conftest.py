import os

import pytest

from data import MockDataProvider


@pytest.fixture
def count():
    return len  # 테스트용 토큰 수 = 글자 수 (네트워크 없이). 실제 실행은 app.tokenizer.get_token_counter()


@pytest.fixture
def mock_data():
    return MockDataProvider()


REAL_ARTIFACTS = os.environ.get("ARTIFACTS_DIR", "artifacts")  # 테스트가 바꾸기 전의 실제 경로


@pytest.fixture
def real_artifacts(monkeypatch):
    """-m real_data 테스트용: prepare-data 로 만든 실제 산출물 경로를 쓴다."""
    monkeypatch.setenv("ARTIFACTS_DIR", REAL_ARTIFACTS)


@pytest.fixture(autouse=True)
def isolated_artifacts(tmp_path, monkeypatch):
    monkeypatch.setenv("ARTIFACTS_DIR", str(tmp_path / "artifacts"))
    monkeypatch.setenv("LANGFUSE_ENABLED", "0")
    monkeypatch.setenv("MODEL_VERSION", "mock")
    return tmp_path / "artifacts"
