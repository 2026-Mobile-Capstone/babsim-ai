"""합성 급식판 평가셋을 만든다. 학습에 안 쓴 val 이미지만 사용.

트레이 한 장에 서로 다른 클래스 4~6개를 골라 붙인다.
결과는 data/synth_trays/tray_XXXX.png 랑 manifest.json(정답 라벨, 박스 좌표).
"""
import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402
from babsim import data, synth_tray  # noqa: E402

OUT_DIR = config.DATA_DIR / "synth_trays"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=150, help="생성할 트레이 수")
    ap.add_argument("--min-dishes", type=int, default=4)
    ap.add_argument("--max-dishes", type=int, default=6)
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(config.SEED)

    # 클래스별 val 이미지 목록
    val = data.load_split("val")
    by_cls: dict[str, list] = {}
    for im, ko, path in val:
        by_cls.setdefault(ko, []).append(im)
    classes = list(by_cls.keys())

    manifest = []
    for i in range(args.n):
        k = rng.randint(args.min_dishes, args.max_dishes)
        picked = rng.sample(classes, k)
        dishes = [(rng.choice(by_cls[c]), c) for c in picked]
        tray = synth_tray.make_tray(dishes, seed=config.SEED + i)
        fname = f"tray_{i:04d}.png"
        tray["image"].save(OUT_DIR / fname)
        manifest.append({
            "image": str((OUT_DIR / fname).relative_to(config.ROOT)),
            "dishes": tray["labels"],
            "boxes": tray["boxes"],
        })

    (OUT_DIR / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"생성: {len(manifest)}개 합성 급식판 -> {OUT_DIR}")
    print(f"디시 수 분포: min={args.min_dishes} max={args.max_dishes}")
    print(f"예시: {manifest[0]['dishes']}")


if __name__ == "__main__":
    main()
