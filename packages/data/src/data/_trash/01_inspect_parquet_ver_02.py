from pathlib import Path
import pandas as pd

BASE = Path(r"C:\Users\piglo\OneDrive\Desktop\KANT LLM\페이지 PDF\98. 프로젝트\pjoject3 Fine_tuning\docs\origin")
QA_DIR = BASE / "qa"
SRC_DIR = BASE / "sources"

pd.set_option("display.max_colwidth", 80)
pd.set_option("display.width", 200)

# 1) qa: 질문/정답 파일
for p in sorted(QA_DIR.glob("*.parquet")):
    df = pd.read_parquet(p)
    print("=" * 60)
    print(p.name, df.shape)
    print(df.dtypes)
    print(df["category"].value_counts())
    print(df.iloc[0].to_dict())          # 한 행 전체 (question 안쪽 구조 확인)

# 2) sources: PDF 파일 (content는 통째로 출력하지 않음)
for p in sorted(SRC_DIR.glob("*.parquet")):
    df = pd.read_parquet(p)
    print("=" * 60)
    print(p.name, df.shape, df.columns.tolist())
    print(df["name"].head(10).tolist())
    c = df.iloc[0]["content"]
    print("content 타입:", type(c))
    if isinstance(c, (bytes, bytearray)):
        print("첫 PDF 크기(bytes):", len(c), "/ 시작:", c[:8])   # b'%PDF-' 이면 정상