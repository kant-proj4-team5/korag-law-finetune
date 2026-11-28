"""구조 규칙 테스트: 모듈끼리 import 하지 않기 (머지 후 '조용한 고장' 방지)."""

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODULES = {"data", "retrieval", "generation", "service", "evaluation"}


def test_modules_import_only_common():
    bad = []
    for mod in MODULES:
        for py in (ROOT / "packages" / mod / "src" / mod).rglob("*.py"):
            for node in ast.walk(ast.parse(py.read_text(encoding="utf-8"))):
                names = []
                if isinstance(node, ast.Import):
                    names = [a.name for a in node.names]
                elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                    names = [node.module]
                bad += [f"{py.relative_to(ROOT)}: import {n}" for n in names if n.split(".")[0] in MODULES - {mod}]
    assert not bad, "모듈끼리 import 하지 마세요 (app/ 이 조립합니다):\n" + "\n".join(bad)


def test_common_has_no_module_imports():
    for py in (ROOT / "packages" / "common" / "src").rglob("*.py"):
        src = py.read_text(encoding="utf-8")
        for mod in MODULES:
            assert f"import {mod}" not in src and f"from {mod}" not in src, f"{py}: common 은 모듈을 import 하지 않습니다"
