"""contracts/contract.json 이 코드와 같은지. 다르면: uv run python scripts/build_contract.py → 계약 변경 PR 로 올린다."""

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_contract_file_matches_code():
    spec = importlib.util.spec_from_file_location("build_contract", ROOT / "scripts" / "build_contract.py")
    bc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bc)
    text, _ = bc.render(bc.build())
    assert text == bc.OUT_JSON.read_text(encoding="utf-8"), (
        "계약(common 타입·인터페이스·오류·상수, 진입점, HTTP)이 contracts/contract.json 과 다릅니다. "
        "uv run python scripts/build_contract.py 를 실행하고 계약 변경 PR 로 올리세요")
