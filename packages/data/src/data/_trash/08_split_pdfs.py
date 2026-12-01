# 08_split_pdfs.py
# docs\processed\pdfs\ 에 한 곳에 섞여 있는 PDF 를 매니페스트의 split_origin 에 따라
# pdfs\train\ , pdfs\val\ 로 나눈다.
#  - 기본은 미리보기(아무것도 옮기지 않음). 실제로 옮기려면 --run
#  - 옮긴 뒤 매니페스트의 sha256(parquet 원본 바이트 기준)과 대조해 파일이 그대로인지 확인한다.
#  - 매니페스트는 pdf_path 만 새 위치로 고쳐 저장하고, 원래 파일은 .bak 로 남긴다.
# 실행:  uv run python "…\docs\origin\codes\08_split_pdfs.py"          (미리보기)
#        uv run python "…\docs\origin\codes\08_split_pdfs.py" --run    (실제 이동)
from pathlib import Path
import sys, os, json, shutil, hashlib, collections

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

ROOT = Path(r"C:\Users\piglo\OneDrive\Desktop\KANT LLM\페이지 PDF\98. 프로젝트\pjoject3 Fine_tuning\docs\processed")
PDF_DIR = ROOT / "pdfs"
MANIFEST = ROOT / "law_doc_manifest.jsonl"
RUN = "--run" in sys.argv


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def main():
    if not MANIFEST.exists():
        print(f"매니페스트가 없습니다: {MANIFEST}")
        return 1
    rows = [json.loads(l) for l in open(MANIFEST, encoding="utf-8") if l.strip()]
    print(f"매니페스트 {len(rows)}줄 / 분할 {dict(collections.Counter(r['split_origin'] for r in rows))}")

    todo, state, problems = [], collections.Counter(), []
    for r in rows:
        name = f"{r['doc_id']}.pdf"
        src, dst = PDF_DIR / name, PDF_DIR / r["split_origin"] / name
        if src.exists() and dst.exists():
            problems.append(f"원래 자리와 새 자리에 둘 다 있음: {name}")
            state["충돌"] += 1
        elif src.exists():
            todo.append((src, dst))
            state[f"옮길 파일 ({r['split_origin']})"] += 1
        elif dst.exists():
            state[f"이미 옮겨짐 ({r['split_origin']})"] += 1
        else:
            problems.append(f"파일이 없음: {name}")
            state["없음"] += 1
    for k, v in sorted(state.items()):
        print(f"  {k}: {v}")
    for p in problems:
        print("  ※", p)

    if not RUN:
        print("\n미리보기입니다. 아무것도 옮기지 않았습니다.")
        print("실제로 옮기려면 같은 명령 뒤에 --run 을 붙이세요.")
        return 0
    if problems:
        print("\n충돌이나 없는 파일이 있어 중단합니다. 위 ※ 항목을 먼저 확인하세요.")
        return 1

    for src, dst in todo:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src), str(dst))
    print(f"\n{len(todo)}개를 옮겼습니다.")

    bad = []
    for r in rows:
        p = PDF_DIR / r["split_origin"] / f"{r['doc_id']}.pdf"
        if not p.exists() or sha256_file(p) != r["sha256"]:
            bad.append(p.name)
    print(f"sha256 대조: 정상 {len(rows) - len(bad)} / 이상 {len(bad)}")
    if bad:
        print("  이상한 파일:", bad[:10], "→ 매니페스트는 고치지 않았습니다.")
        return 1

    bak = MANIFEST.with_name(MANIFEST.name + ".bak")
    if not bak.exists():
        shutil.copy2(MANIFEST, bak)
    tmp = MANIFEST.with_name(MANIFEST.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            r["pdf_path"] = f"pdfs/{r['split_origin']}/{r['doc_id']}.pdf"
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, MANIFEST)
    print(f"매니페스트 pdf_path 를 새 위치로 고쳤습니다 (원본은 {bak.name} 로 보관).")

    for sp in ("train", "val"):
        print(f"  pdfs\\{sp}\\ : {len(list((PDF_DIR / sp).glob('*.pdf')))}개")
    left = list(PDF_DIR.glob("*.pdf"))
    print(f"  pdfs\\ 바로 아래 남은 PDF: {len(left)}개 (0이어야 정상)")
    return 0


if __name__ == "__main__":
    sys.exit(main())