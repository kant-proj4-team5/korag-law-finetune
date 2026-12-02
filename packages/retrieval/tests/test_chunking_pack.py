"""chunking.py pack_groups: balance=True(사례집 문단)면 한도를 조금 넘는 묶음을 한 줄짜리 꼬리 없이 고르게 나눈다."""

from retrieval.chunking import Line, pack_groups


def count(text):
    return len(text.replace(" ", ""))  # 글자 수를 토큰 수처럼 쓴다


def lines(*sizes):
    return [Line(1, i, "가" * size) for i, size in enumerate(sizes)]


def sizes(parts):
    return [sum(len(line.text) for line in part) for part in parts]


def test_slightly_long_paragraph_is_split_evenly_without_tiny_tail():
    # 사례 23-0145 모양: 앞 9줄이 거의 한도를 채우고 마지막 한 줄이 따로 남던 경우
    paragraph = lines(37, 37, 37, 37, 37, 37, 37, 37, 36, 29)
    parts = pack_groups([paragraph], count, 350, balance=True)
    assert len(parts) == 2
    assert all(size <= 350 for size in sizes(parts))
    assert min(sizes(parts)) >= 150
    assert [line for part in parts for line in part] == paragraph  # 줄 순서 · 빠짐 없음


def test_groups_that_fit_stay_whole_and_count_does_not_grow():
    groups = [lines(100, 100), lines(120), lines(90, 60)]
    greedy_count = 2  # 200 + 120 / 150
    parts = pack_groups(groups, count, 350, balance=True)
    assert len(parts) == greedy_count
    assert all(size <= 350 for size in sizes(parts))
    for group in groups:  # 한도 안의 묶음은 쪼개지지 않는다
        assert any(all(line in part for line in group) for part in parts)


def test_single_part_unchanged():
    assert sizes(pack_groups([lines(100, 100)], count, 350)) == [200]


def test_balance_off_by_default_keeps_greedy_packing():
    # 법령 · 목차는 예전처럼 앞에서부터 채운다
    paragraph = lines(37, 37, 37, 37, 37, 37, 37, 37, 36, 29)
    assert sizes(pack_groups([paragraph], count, 350)) == [332, 29]
