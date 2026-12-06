"""검색 비교 (보조): 검색 설정마다 최종 문항을 한 번 검색해 저장하고, 근거 청크가 상위 몇 위에 왔는지 잰다.

- runs.py     검색 설정 하나의 검색 결과 저장 · 읽기
- metrics.py  코드 지표 (recall@k · MRR · 근거 쪽 위치). LLM 을 쓰지 않는다
- ragas_judge.py  RAGAS 지표 (문맥 재현율 · 문맥 정밀도). gpt-5.6-luna 가 매김, 선택 설치 `evaluation[ragas]`. 실행 입력 RAGAS(report/ragas_inputs.py)도 같이 쓴다
- report.py   검색 비교표 (report_search.md)

모델 답은 보지 않는다. 학습 전후 비교 · 버전 선택에 쓰지 않는다.
"""
