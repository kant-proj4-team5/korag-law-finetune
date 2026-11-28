"""모듈 경계를 검사한다 (import-lint workflow). 표준 라이브러리만 쓴다.

규칙
  1. 모듈(packages/<이름>, common 제외)은 common 과 외부 라이브러리만 import 한다.
     다른 모듈과 app 은 import 하지 않는다. 모듈 이름은 packages/ 아래 폴더 이름이고, import 이름도 같다.
  2. common 은 표준 라이브러리와 pydantic 만 쓴다 (다른 모듈 · app · 그 밖의 외부 라이브러리 금지).

packages/ 가 아직 없으면(목업 전) 알리고 통과한다.
실행: python .github/scripts/import_lint.py
"""

import ast
import sys
from collections.abc import Set
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PACKAGES = ROOT / "packages"
COMMON = "common"
APP = "app"
COMMON_ALLOWED_EXTERNAL = frozenset({"pydantic", "pydantic_core", "annotated_types"})  # pydantic 이 끌고 오는 것까지
SKIP_DIRS = frozenset({".venv", "__pycache__", "node_modules"})


def module_names() -> frozenset[str]:
    """packages/ 아래 폴더 중 common 을 뺀 것이 모듈이다."""
    return frozenset(
        p.name for p in PACKAGES.iterdir() if p.is_dir() and p.name != COMMON and not p.name.startswith(".")
    )


def python_files(folder: Path) -> list[Path]:
    """폴더 아래 검사할 .py 파일. 가상환경 · 캐시는 뺀다."""
    return [py for py in sorted(folder.rglob("*.py")) if not SKIP_DIRS & set(py.parts)]


def imported_roots(path: Path) -> list[tuple[int, str]]:
    """파일이 import 하는 최상위 이름과 줄 번호. 상대 import 는 뺀다."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    found: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.extend((node.lineno, alias.name.split(".")[0]) for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            found.append((node.lineno, node.module.split(".")[0]))
    return found


def check_module(name: str, modules: Set[str]) -> list[str]:
    """모듈 하나가 다른 모듈이나 app 을 import 하는 곳."""
    forbidden = (modules - {name}) | {APP}
    problems: list[str] = []
    for py in python_files(PACKAGES / name):
        for line, root in imported_roots(py):
            if root in forbidden:
                problems.append(f"{py.relative_to(ROOT)}:{line}: '{name}' 모듈이 '{root}' 를 import 한다")
    return problems


def check_common(modules: Set[str]) -> list[str]:
    """common 이 표준 라이브러리 · pydantic 밖을 import 하는 곳."""
    if not (PACKAGES / COMMON).is_dir():
        return []
    stdlib = set(sys.stdlib_module_names)
    problems: list[str] = []
    for py in python_files(PACKAGES / COMMON):
        for line, root in imported_roots(py):
            if root == COMMON or root in stdlib or root in COMMON_ALLOWED_EXTERNAL:
                continue
            kind = "모듈/app" if root in modules | {APP} else "허용되지 않은 외부 라이브러리"
            problems.append(
                f"{py.relative_to(ROOT)}:{line}: common 이 {kind} '{root}' 를 import 한다"
                " (표준 라이브러리와 pydantic 만 허용)"
            )
    return problems


def main() -> int:
    """모든 모듈과 common 을 검사하고 종료 코드를 돌려준다."""
    if not PACKAGES.is_dir():
        print("OK: packages/ 가 아직 없다 (검사할 모듈 없음)")
        return 0
    modules = module_names()
    problems: list[str] = []
    for name in sorted(modules):
        problems += check_module(name, modules)
    problems += check_common(modules)
    if problems:
        print("FAIL: 모듈 경계 위반")
        print("\n".join(f"  {p}" for p in problems))
        return 1
    print(f"OK: 모듈 경계 위반 없음 (모듈: {', '.join(sorted(modules)) or '없음'})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
