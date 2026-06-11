"""어휘 확장. 143클래스에 없는데 학교에 자주 나오는 메뉴를 CC 이미지로 모아 probe를 다시 학습한다.

새로 모은 이미지는 data/kfood_images/<신규클래스>/sNN.jpg 로 들어가고,
확장 인덱스랑 임베딩 캐시, 다시 학습한 probe(linear_probe_expanded.joblib),
그리고 expand_report.json 을 남긴다.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402
from babsim import canon, data, recognize, scrape  # noqa: E402

IMG_DIR = config.DATA_DIR / "kfood_images"
EXP_INDEX = config.DATA_DIR / "kfood_index_expanded.json"


def scrape_new_classes(want: int, val_per_class: int):
    base = data.load_index()
    index = {"train": list(base["train"]), "val": list(base["val"]),
             "classes_ko": list(base["classes_ko"])}
    report = {}
    for name in canon.NEW_CLASSES:
        cls_dir = IMG_DIR / name.replace("/", "_").replace(" ", "")
        existing = sorted(cls_dir.glob("s*.jpg")) if cls_dir.exists() else []
        imgs = []
        if len(existing) < want:
            for q in canon.NEW_CLASS_QUERIES[name]:
                imgs += scrape.fetch_images(q, want=want - len(imgs))
                if len(imgs) >= want:
                    break
            cls_dir.mkdir(parents=True, exist_ok=True)
            for i, im in enumerate(imgs):
                im.save(cls_dir / f"s{i:02d}.jpg", "JPEG", quality=90)
            existing = sorted(cls_dir.glob("s*.jpg"))
        report[name] = len(existing)
        if len(existing) < 6:
            print(f"  [skip] {name}: {len(existing)}장(부족)")
            continue
        index["classes_ko"].append(name)
        for k, p in enumerate(existing):
            rec = {"path": str(p.relative_to(config.ROOT)), "label_ko": name, "label_en": name}
            (index["val"] if k < val_per_class else index["train"]).append(rec)
        print(f"  [ok] {name}: {len(existing)}장")
    EXP_INDEX.write_text(json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8")
    return index, report


def load_split_exp(index, split):
    from PIL import Image
    out = []
    for rec in index[split]:
        out.append((Image.open(config.ROOT / rec["path"]).convert("RGB"),
                    rec["label_ko"], rec["path"]))
    return out


def embed(engine, index, split, force=False):
    cache = config.ARTIFACTS_DIR / f"clip_emb_expanded_{split}.npz"
    if cache.exists() and not force:
        z = np.load(cache, allow_pickle=True)
        return z["emb"], list(z["labels"])
    items = load_split_exp(index, split)
    emb = engine.encode_images([im for im, _, _ in items])
    labels = [l for _, l, _ in items]
    np.savez(cache, emb=emb, labels=np.array(labels, dtype=object))
    return emb, labels


def topk(scores, true_idx, ks=(1, 5)):
    order = np.argsort(-scores, axis=1)
    return {f"top{k}": float(np.any(order[:, :k] == true_idx[:, None], axis=1).mean()) for k in ks}


def coverage_report(classes_set):
    vocab = json.loads((config.DATA_DIR / "menu_vocab.json").read_text(encoding="utf-8"))
    base = set(data.load_index()["classes_ko"])
    tot = sum(vocab.values())
    cov_base = sum(c for d, c in vocab.items() if d in base)
    cov_exp = sum(c for d, c in vocab.items() if (d in base or canon.canon(d) in classes_set))
    return {
        "menu_item_appearances": tot,
        "coverage_base_143": round(cov_base / tot, 4),
        "coverage_expanded": round(cov_exp / tot, 4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--want", type=int, default=18, help="신규 클래스당 목표 수집 장수")
    ap.add_argument("--val-per-class", type=int, default=4)
    ap.add_argument("--force-embed", action="store_true")
    args = ap.parse_args()

    print("=== 1) CC 이미지 수집 ===")
    index, scrape_rep = scrape_new_classes(args.want, args.val_per_class)
    classes = index["classes_ko"]
    print(f"확장 클래스 수: {len(classes)} (신규 {len(classes) - 143})")

    print("\n=== 2) 임베딩 + 확장 probe 학습 ===")
    engine = recognize.CLIPEngine()
    tr_emb, tr_lab = embed(engine, index, "train", args.force_embed)
    va_emb, va_lab = embed(engine, index, "val", args.force_embed)
    cidx = {c: i for i, c in enumerate(classes)}
    tr_y = np.array([cidx[l] for l in tr_lab]); va_y = np.array([cidx[l] for l in va_lab])

    from sklearn.linear_model import LogisticRegression
    clf = LogisticRegression(max_iter=3000, C=1.0, class_weight="balanced")
    clf.fit(tr_emb, tr_y)
    proba = clf.predict_proba(va_emb)
    proba_full = np.zeros((len(va_y), len(classes))); proba_full[:, clf.classes_] = proba
    overall = topk(proba_full, va_y)

    # 신규 클래스만의 held-out 정확도
    new_mask = np.array([classes[y] in canon.NEW_CLASSES for y in va_y])
    new_acc = topk(proba_full[new_mask], va_y[new_mask]) if new_mask.any() else {}

    probe = recognize.LinearProbe(clf, classes)
    probe.save(config.ARTIFACTS_DIR / "linear_probe_expanded.joblib")

    cov = coverage_report(set(classes))
    report = {
        "scrape_counts": scrape_rep,
        "n_classes": len(classes),
        "val_top1_top5_overall": overall,
        "val_top1_top5_new_classes": new_acc,
        "coverage": cov,
    }
    (config.ARTIFACTS_DIR / "expand_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== 확장 결과 ===")
    print(f"확장 probe val 전체: {overall}")
    print(f"신규 클래스 held-out: {new_acc}")
    print(f"NEIS 메뉴 커버리지: {cov['coverage_base_143']:.1%} -> {cov['coverage_expanded']:.1%}")
    print(f"리포트: artifacts/expand_report.json")


if __name__ == "__main__":
    main()
