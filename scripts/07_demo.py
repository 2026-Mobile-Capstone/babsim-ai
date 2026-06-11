"""실제 NEIS 조식 날짜로 합성 급식판을 만들어서 '먹었나' 판정을 한 번 보여주는 데모.

맞는 케이스는 그날 메뉴로 만든 트레이에 그날 메뉴를 물어보는 거(ACCEPT 기대),
틀린 케이스는 같은 트레이에 다른 날 메뉴를 물어보는 거(REJECT 기대).
진짜 급식판 사진이 없어 합성판으로 돌리고, 모델이 모르는 메뉴는 모른다고 표시해 준다.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402
from babsim import data, neis, recognize, synth_tray, verify  # noqa: E402


def build_tray_for_date(date: str, by_cls: dict):
    menu = neis.fetch_meal(date) or []
    in_vocab = [d for d in menu if d in by_cls]
    if not in_vocab:
        return None, menu, []
    dishes = [(by_cls[d], d) for d in in_vocab]
    tray = synth_tray.make_tray(dishes, seed=hash(date) % 9999)
    return tray, menu, in_vocab


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default="20241121", help="정답 시나리오 날짜(YYYYMMDD)")
    ap.add_argument("--wrong-date", default="20240705", help="오답 시나리오용 다른 날짜")
    args = ap.parse_args()

    val = data.load_split("val")
    by_cls = {}
    for im, ko, _ in val:
        by_cls.setdefault(ko, im)

    tray, menu, in_vocab = build_tray_for_date(args.date, by_cls)
    if tray is None:
        print(f"{args.date}: 모델이 아는 메뉴랑 겹치는 게 없어서 데모 트레이를 못 만든다")
        return
    img = tray["image"]
    img_path = config.DATA_DIR / "demo_tray.png"
    img.save(img_path)
    print(f"[데모] {args.date} 조식 메뉴: {menu}")
    print(f"[데모] 트레이에 넣은, 모델이 아는 음식: {in_vocab}")
    print(f"[데모] 트레이 이미지 저장: {img_path}\n")

    engine = recognize.CLIPEngine()
    probe = verify._load_probe()  # 확장한 probe 우선

    print("=" * 64)
    print(f"[1] 맞는 경우: 트레이({args.date}) vs {args.date} 조식 메뉴  -> ACCEPT 기대")
    print("=" * 64)
    rp = verify.verify(img, menu, engine, probe, boxes=tray["boxes"])
    print(rp.explain())

    # 확실한 오답: 트레이에 없고 생긴 것도 확 다른 음식들
    distinct = ["비빔밥", "잡채", "불고기", "만두", "고등어구이"]
    distinct = [d for d in distinct if d not in in_vocab][:len(in_vocab) + 1]
    print("\n" + "=" * 64)
    print(f"[2] 확실한 오답: 같은 트레이 vs 전혀 다른 메뉴 {distinct}  -> REJECT 기대")
    print("=" * 64)
    rn = verify.verify(img, distinct, engine, probe, boxes=tray["boxes"])
    print(rn.explain())

    # 어려운 경우: 가까운 날짜라 반찬이 겹치고 비슷한 게 많다. 한계 보여주려고 넣음.
    wrong_menu = neis.fetch_meal(args.wrong_date) or []
    print("\n" + "=" * 64)
    print(f"[3] 어려운 경우: 같은 트레이 vs 가까운 날({args.wrong_date}) 메뉴 (배추김치처럼 겹치는 게 많음)")
    print("=" * 64)
    rh = verify.verify(img, wrong_menu, engine, probe, boxes=tray["boxes"])
    print(f"[NEIS] {args.wrong_date} 조식: {wrong_menu}")
    print(rh.explain())
    print("\n참고: [3]처럼 아는 메뉴가 몇 개 안 되고(배추김치는 매일 나옴) 생긴 것도 비슷하면 한 장만으로 가르기 어렵다.")
    print("  합성 평가의 hard-negative AUC 0.936은 아는 메뉴가 4~6개로 넉넉할 때 얘기.")


if __name__ == "__main__":
    main()
