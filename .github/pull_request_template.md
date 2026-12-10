## 변경 요약
<!-- 무엇을 왜 바꿨는지 2~3줄. -->

## 대상 모듈
- [ ] data (데이터 파이프라인)
- [ ] retrieval (검색)
- [ ] generation (답변 생성)
- [ ] service (백엔드 서비스)
- [ ] evaluation (평가)
- [ ] common / app (계약 · 조립)
- [ ] 문서 · 노트북 · CI

## 계약 영향
<!--
없으면 "없음"이라고 쓴다.
있으면: packages/common 의 인터페이스·타입 변경 내용, 영향받는 모듈 담당자를 @멘션한다.
-->

## 실행한 검사
- [ ] 모듈 테스트 `uv run pytest packages/<모듈>`
- [ ] 조립 테스트 `uv run pytest app` (common·app 변경 시)
- [ ] (경계 확인) `python .github/scripts/import_lint.py`
<!-- 실행하지 못한 검사가 있으면 아래에 이유를 적는다. 검사가 필요 없는 PR이면 "해당 없음"과 이유를 쓴다. -->

## 검토자가 볼 곳
<!-- 중점 확인 파일, 판단이 필요한 결정, 알려진 한계. -->

## 에이전트 사용
- [ ] Claude Code 등 에이전트가 코드를 작성했다 (작성자가 diff 를 모두 읽었다)
