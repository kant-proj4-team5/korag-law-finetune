"""PR 제목 · 브랜치 조합 · 본문 필수 항목을 검사한다 (pr-lint workflow).

입력은 환경변수다: PR_TITLE, PR_BODY, PR_HEAD(작성 브랜치), PR_BASE(대상 브랜치).
표준 라이브러리만 쓴다.

검사
  1. 제목: `type(scope): 설명` 또는 `type: 설명` (Conventional Commits). scope 는 선택.
  2. 브랜치: <작업 접두어>/<이름> → dev, dev → main 만 허용한다.
  3. 본문: .github/pull_request_template.md 의 필수 항목을 채웠는가
     (변경 요약, 대상 모듈 1개 이상 체크, 계약 영향, 실행한 검사).

실행: PR_TITLE=... PR_BODY=... PR_HEAD=feat/retrieval-bm25 PR_BASE=dev python .github/scripts/pr_lint.py
"""

import os
import re
import sys

TYPES = ("feat", "fix", "docs", "style", "refactor", "perf", "test", "build", "ci", "chore", "revert")
TITLE_RE = re.compile(rf"^(?:{'|'.join(TYPES)})(?:\([a-z0-9][a-z0-9_./-]*\))?!?: \S.*$")

# dev 로 PR 을 올릴 수 있는 작업 브랜치 접두어. 제목 type 과 짝을 맞춘다 (예: feat/retrieval-bm25).
WORK_BRANCH_PREFIXES = ("feat/", "fix/", "docs/", "refactor/", "test/", "chore/")

REQUIRED_TEXT = ("변경 요약", "계약 영향")  # 내용이 있어야 하는 항목 ("없음"도 내용이다)
MODULES_SECTION = "대상 모듈"
CHECKS_SECTION = "실행한 검사"

_HTML_COMMENT = re.compile(r"<!--.*?-->", re.S)
_HEADING = re.compile(r"^##\s+(.+?)\s*$")
_CHECKED = re.compile(r"^\s*-\s*\[[xX]\]", re.M)
_UNCHECKED = re.compile(r"^\s*-\s*\[ \]")


def check_title(title: str) -> list[str]:
    """제목이 Conventional Commits 형식이 아니면 오류 문장을 돌려준다."""
    if TITLE_RE.match(title.strip()):
        return []
    return [
        f"PR 제목이 Conventional Commits 형식이 아니다: {title!r}\n"
        f"  예: feat(retrieval): BM25 검색 추가  (type: {', '.join(TYPES)})"
    ]


def check_branches(head: str, base: str) -> list[str]:
    """허용되지 않은 브랜치 조합이면 오류 문장을 돌려준다."""
    if base == "dev" and any(head.startswith(p) and len(head) > len(p) for p in WORK_BRANCH_PREFIXES):
        return []
    if base == "main" and head == "dev":
        return []
    allowed = "·".join(f"{p}*" for p in WORK_BRANCH_PREFIXES)
    return [f"허용되지 않는 브랜치 조합이다: {head} → {base} (허용: {allowed} → dev, dev → main)"]


def split_sections(body: str) -> dict[str, str]:
    """본문을 `## 제목` 단위로 나눈다. HTML 주석은 지운다."""
    sections: dict[str, str] = {}
    current: str | None = None
    for line in _HTML_COMMENT.sub("", body).splitlines():
        heading = _HEADING.match(line)
        if heading:
            current = heading.group(1)
            sections[current] = ""
        elif current is not None:
            sections[current] += line + "\n"
    return sections


def check_body(body: str) -> list[str]:
    """템플릿 필수 항목이 비어 있으면 항목마다 오류 문장을 돌려준다."""
    errors: list[str] = []
    sections = split_sections(body)
    for name in REQUIRED_TEXT:
        if not sections.get(name, "").strip():
            errors.append(f"PR 본문의 '{name}' 항목이 비어 있거나 없다 (없으면 '없음'이라고 쓴다)")
    if not _CHECKED.search(sections.get(MODULES_SECTION, "")):
        errors.append(f"PR 본문의 '{MODULES_SECTION}'에서 하나 이상 체크해야 한다")
    if CHECKS_SECTION not in sections:
        errors.append(f"PR 본문에 '{CHECKS_SECTION}' 항목이 없다")
        return errors
    checks = sections[CHECKS_SECTION]
    has_check = _CHECKED.search(checks) is not None
    has_note = any(line.strip() and not _UNCHECKED.match(line) for line in checks.splitlines())
    if not (has_check or has_note):
        errors.append(f"PR 본문의 '{CHECKS_SECTION}'에서 실행한 검사를 체크하거나 '해당 없음'과 이유를 적어야 한다")
    return errors


def main() -> int:
    """환경변수의 PR 정보를 검사하고 종료 코드를 돌려준다."""
    title = os.environ.get("PR_TITLE", "")
    body = os.environ.get("PR_BODY", "") or ""
    head = os.environ.get("PR_HEAD", "")
    base = os.environ.get("PR_BASE", "")
    errors = check_title(title) + check_branches(head, base) + check_body(body)
    if errors:
        print("FAIL: PR 검사")
        for error in errors:
            print(f"  - {error}")
        return 1
    print("OK: PR 제목·브랜치·본문")
    return 0


if __name__ == "__main__":
    sys.exit(main())
