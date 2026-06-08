"""NEIS에서 우리 학교 조식 기록을 쭉 받아와서 메뉴 사전이랑 날짜별 메뉴를 저장한다.

data/menus_breakfast.json 에 {날짜: [메뉴]} 형태로, menu_vocab.json 에 {메뉴: 등장횟수}로 떨군다.
"""
import json
import sys
import time
from collections import Counter
from datetime import date, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402
from babsim import neis  # noqa: E402

# 키 없이 쓰면 한 번에 5줄밖에 안 줘서 7일씩 끊어서 받는다(어차피 평일이라 한 주에 5일쯤).
START = date(2024, 1, 1)
END = date(2025, 6, 13)


def _windows(start: date, end: date, step: int = 7):
    cur = start
    while cur <= end:
        win_end = min(cur + timedelta(days=step - 1), end)
        yield cur.strftime("%Y%m%d"), win_end.strftime("%Y%m%d")
        cur = win_end + timedelta(days=1)


def main() -> None:
    menus: dict[str, list[str]] = {}
    windows = list(_windows(START, END))
    print(f"총 {len(windows)}개 7일-윈도우 수집 중...")
    for i, (fr, to) in enumerate(windows, 1):
        try:
            part = neis.fetch_range(fr, to, config.MEAL_BREAKFAST)
        except Exception as e:  # 일시적 네트워크 오류는 건너뜀
            print(f"  [{i}/{len(windows)}] {fr}~{to}: 오류 {e}")
            continue
        menus.update(part)
        if i % 10 == 0 or i == len(windows):
            print(f"  [{i}/{len(windows)}] 누적 {len(menus)}일 수집")
        time.sleep(0.05)  # 서버 예의

    menus = dict(sorted(menus.items()))
    (config.DATA_DIR / "menus_breakfast.json").write_text(
        json.dumps(menus, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    vocab = Counter()
    for dishes in menus.values():
        vocab.update(dishes)
    vocab_sorted = dict(vocab.most_common())
    (config.DATA_DIR / "menu_vocab.json").write_text(
        json.dumps(vocab_sorted, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    total_days = len(menus)
    total_unique = len(vocab_sorted)
    print(f"\n총 조식 제공일: {total_days}일")
    print(f"고유 메뉴 수: {total_unique}개")
    print(f"평균 메뉴/일: {sum(vocab.values()) / max(total_days, 1):.1f}개")
    print("\n[상위 25개 빈출 메뉴]")
    for dish, cnt in vocab.most_common(25):
        print(f"  {cnt:3d}  {dish}")
    print(f"\n저장: data/menus_breakfast.json, data/menu_vocab.json")


if __name__ == "__main__":
    main()
