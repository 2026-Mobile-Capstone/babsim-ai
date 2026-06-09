"""한식 143클래스 데이터셋(Jiho0o0/kfood_image_englabel) 준비하는 쪽.

이 데이터는 라벨이 영문 로마자라 NEIS 메뉴랑 맞추려면 한글로 바꿔줘야 한다.
parquet 받아서 이미지를 data/kfood_images/<한글>/NN.jpg 로 풀어 저장하고,
클래스별로 12장/3장씩 train/val 나눠 인덱스를 만든다.
"""
from __future__ import annotations

import io
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402

IMG_DIR = config.DATA_DIR / "kfood_images"
INDEX_PATH = config.DATA_DIR / "kfood_index.json"

# 영문 라벨(데이터 파일에 있는 그대로) -> 한글 메뉴명.
LABEL_KO: dict[str, str] = {
    "Doenjang Jjigae (Soybean Paste Stew)": "된장찌개",
    "Tteokbokki (Spicy Rice Cakes)": "떡볶이",
    "Gamjatang (Pork Bone Soup with Potatoes)": "감자탕",
    "Mechurial Jangjorim (Braised Quail Eggs)": "메추리알장조림",
    "Ramyeon (Korean Noodles)": "라면",
    "Mul Naengmyeon (Cold Noodles in Broth)": "물냉면",
    "Yakgwa (Honey Cookie)": "약과",
    "Yeolmu Kimchi (Young Radish Kimchi)": "열무김치",
    "Sukju Namul (Seasoned Mung Bean Sprouts)": "숙주나물",
    "Jeotgal (Fermented Seafood)": "젓갈",
    "Deodeok Gui (Grilled Deodeok)": "더덕구이",
    "Gamja Jorim (Braised Potatoes)": "감자조림",
    "Sogogi Muguk (Beef Radish Soup)": "소고기무국",
    "Miyeok Julgi Bokkeum (Stir-fried Seaweed Stems)": "미역줄기볶음",
    "Nabak Kimchi (Water Kimchi)": "나박김치",
    "Yeolmu Guksu (Young Radish Noodles)": "열무국수",
    "Samgyeopsal (Grilled Pork Belly)": "삼겹살",
    "Yangnyeom Chicken (Seasoned Fried Chicken)": "양념치킨",
    "Abalone Juk (Abalone Porridge)": "전복죽",
    "Kimchi Jjigae (Kimchi Stew)": "김치찌개",
    "Janchi Guksu (Celebration Noodles)": "잔치국수",
    "Jogi Gui (Grilled Yellow Croaker)": "조기구이",
    "Samgyetang (Ginseng Chicken Soup)": "삼계탕",
    "Ganjang Gejang (Soy Sauce Crab)": "간장게장",
    "Dak Galbi (Spicy Stir-fried Chicken)": "닭갈비",
    "Sikhye (Sweet Rice Drink)": "식혜",
    "Dongtae Jjigae (Frozen Pollock Stew)": "동태찌개",
    "Eomuk Bokkeum (Stir-fried Fish Cake)": "어묵볶음",
    "Hunjeori (Smoked Duck)": "훈제오리",
    "Yukhoe (Raw Beef Salad)": "육회",
    "Kongjaban (Soy-Braised Beans)": "콩자반",
    "Bugeo-guk (Dried Pollock Soup)": "북어국",
    "Kongnamul Guk (Bean Sprout Soup)": "콩나물국",
    "Galchi Jorim (Braised Beltfish)": "갈치조림",
    "Gimbap (Korean Sushi Roll)": "김밥",
    "Galbi Gui (Grilled Ribs)": "갈비구이",
    "Chueotang (Loach Soup)": "추어탕",
    "Galbijjim (Braised Short Ribs)": "갈비찜",
    "Sausage Bokkeum (Stir-fried Sausage)": "소시지볶음",
    "Tteokkochi (Rice Cake Skewers)": "떡꼬치",
    "Kkakdugi (Cubed Radish Kimchi)": "깍두기",
    "Mu Saengchae (Seasoned Radish)": "무생채",
    "Pyeonyuk (Sliced Boiled Meat)": "편육",
    "Kongguksu (Cold Noodles in Soy Milk)": "콩국수",
    "Siraegi Guk (Dried Radish Soup)": "시래기국",
    "Bibimbap (Mixed Rice)": "비빔밥",
    "Hwangtaegui (Grilled Dried Pollock)": "황태구이",
    "Oi Sobak-i (Stuffed Cucumber)": "오이소박이",
    "Donggeurangttaeng (Round Patties)": "동그랑땡",
    "Songpyeon (Rice Cake)": "송편",
    "Gyeranmari (Rolled Omelette)": "계란말이",
    "Jokbal (Pig’s Feet)": "족발",
    "Japchae (Stir-fried Glass Noodles)": "잡채",
    "Mulhoe (Cold Raw Fish Soup)": "물회",
    "Miyeokguk (Seaweed Soup)": "미역국",
    "Nurungji (Crispy Rice)": "누룽지",
    "Suyuk (Boiled Pork)": "수육",
    "Yukgaejang (Spicy Beef Soup)": "육개장",
    "Gamja Jeon (Potato Pancake)": "감자전",
    "Hobakjeon (Zucchini Pancake)": "호박전",
    "Tteokgalbi (Grilled Rib Patties)": "떡갈비",
    "Sujeonggwa (Cinnamon Punch)": "수정과",
    "Godeungeo Jorim (Braised Mackerel)": "고등어조림",
    "Gamja Chae Bokkeum (Stir-fried Shredded Potatoes)": "감자채볶음",
    "Ueong Jorim (Braised Burdock Root)": "우엉조림",
    "Gyeran Guk (Egg Soup)": "계란국",
    "Jjolmyeon (Chewy Noodles)": "쫄면",
    "Fried Chicken": "후라이드치킨",
    "Godeungeo Gui (Grilled Mackerel)": "고등어구이",
    "Dubujorim (Braised Tofu)": "두부조림",
    "Saeuw Twigim (Shrimp Tempura)": "새우튀김",
    "Jangeo Gui (Grilled Eel)": "장어구이",
    "Gyeongdan (Sweet Rice Balls)": "경단",
    "Bulgogi (Marinated Beef)": "불고기",
    "Meongge (Sea Pineapple)": "멍게",
    "Geon Saeu Bokkeum (Stir-fried Dried Shrimp)": "건새우볶음",
    "Gat Kimchi (Mustard Leaf Kimchi)": "갓김치",
    "Hobakjuk (Pumpkin Porridge)": "호박죽",
    "Saeu Bokkeumbap (Shrimp Fried Rice)": "새우볶음밥",
    "Japgokbap (Mixed Grain Rice)": "잡곡밥",
    "Chonggak Kimchi (Young Radish Kimchi)": "총각김치",
    "Pajeon (Green Onion Pancake)": "파전",
    "Baek Kimchi (White Kimchi)": "백김치",
    "Jumeokbap (Rice Balls)": "주먹밥",
    "Kimchi Jjim (Braised Kimchi)": "김치찜",
    "Maeuntang (Spicy Fish Soup)": "매운탕",
    "Galbitang (Short Rib Soup)": "갈비탕",
    "Sigumchi Namul (Seasoned Spinach)": "시금치나물",
    "Dakgaejang (Spicy Chicken Soup)": "닭개장",
    "Jjimdak (Braised Chicken)": "찜닭",
    "Dubukimchi (Tofu with Kimchi)": "두부김치",
    "Gyeranjjim (Steamed Egg)": "계란찜",
    "Seolleongtang (Ox Bone Soup)": "설렁탕",
    "Ojingeo Twigim (Squid Tempura)": "오징어튀김",
    "Saengseonjeon (Fish Pancakes)": "생선전",
    "Kkul-tteok (Honey Rice Cake)": "꿀떡",
    "Kalguksu (Knife-cut Noodles)": "칼국수",
    "Yubu Chobap (Tofu Rice Balls)": "유부초밥",
    "Buchu Kimchi (Chive Kimchi)": "부추김치",
    "Gaji Bokkeum (Stir-fried Eggplant)": "가지볶음",
    "Mandu (Dumplings)": "만두",
    "Kimchi Bokkeumbap (Kimchi Fried Rice)": "김치볶음밥",
    "Gopchang Gui (Grilled Intestines)": "곱창구이",
    "Gosari Namul (Fernbrake Salad)": "고사리나물",
    "Gopchang Jeongol (Beef Intestine Hot Pot)": "곱창전골",
    "Yangnyeom Gejang (Marinated Crab)": "양념게장",
    "Jjamppong (Spicy Seafood Noodle Soup)": "짬뽕",
    "Sundubu Jjigae (Soft Tofu Stew)": "순두부찌개",
    "Dotori Muk (Acorn Jelly)": "도토리묵",
    "Tteokguk (Rice Cake Soup)": "떡국",
    "Hoe Muchim (Raw Fish Salad)": "회무침",
    "Kkomak Jjim (Steamed Cockle)": "꼬막찜",
    "Kodari Jorim (Braised Dried Pollock)": "코다리조림",
    "Guamegi (Dried Pollock)": "과메기",
    "Jinmi Chae Bokkeum (Stir-fried Dried Squid)": "진미채볶음",
    "Yakbap (Sweet Rice with Nuts)": "약밥",
    "Sundae (Korean Sausage)": "순대",
    "Jajangmyeon (Black Bean Noodles)": "짜장면",
    "Pa Kimchi (Scallion Kimchi)": "파김치",
    "Sujebi (Hand-Torn Noodle Soup)": "수제비",
    "Galchi Gui (Grilled Beltfish)": "갈치구이",
    "Makguksu (Buckwheat Noodles)": "막국수",
    "Kkaennip Jangajji (Pickled Perilla Leaves)": "깻잎장아찌",
    "Hangwa (Traditional Sweets)": "한과",
    "Myeolchi Bokkeum (Stir-fried Anchovies)": "멸치볶음",
    "Jukku-mi Bokkeum (Stir-fried Baby Octopus)": "주꾸미볶음",
    "Haemul Jjim (Steamed Seafood)": "해물찜",
    "Gochu Twigim (Stuffed Chili Pepper)": "고추튀김",
    "Kkongchi Jorim (Braised Pacific Saury)": "꽁치조림",
    "Jogae Gui (Grilled Clams)": "조개구이",
    "Dakbokkeumtang (Spicy Chicken Stew)": "닭볶음탕",
    "Baechu Kimchi (Napa Cabbage Kimchi)": "배추김치",
    "Bossam (Pork Wrap)": "보쌈",
    "Aehobak Bokkeum (Stir-fried Zucchini)": "애호박볶음",
    "Kimchijeon (Kimchi Pancake)": "김치전",
    "Ttangkong Jorim (Braised Peanuts)": "땅콩조림",
    "Albap (Egg Rice)": "알밥",
    "Yeongeun Jorim (Braised Lotus Root)": "연근조림",
    "Sannakji (Live Octopus)": "산낙지",
    "Jeyuk Bokkeum (Spicy Stir-fried Pork)": "제육볶음",
    "Bibim Naengmyeon (Spicy Cold Noodles)": "비빔냉면",
    "Rabokki (Spicy Tteokbokki)": "라볶이",
    "Kongnamul Muchim (Seasoned Bean Sprouts)": "콩나물무침",
}


def _safe_dir(name: str) -> str:
    return name.replace("/", "_").replace(" ", "")


def prepare(val_per_class: int = 3, force: bool = False) -> dict:
    """parquet 받아서 이미지 저장하고 분할 인덱스까지 만든다. 이미 만들어 뒀으면 그거 재사용."""
    import pandas as pd
    from huggingface_hub import hf_hub_download
    from PIL import Image

    if INDEX_PATH.exists() and not force:
        return json.loads(INDEX_PATH.read_text(encoding="utf-8"))

    files = [
        "data/train-00000-of-00002.parquet",
        "data/train-00001-of-00002.parquet",
    ]
    dfs = []
    for f in files:
        p = hf_hub_download(config.KFOOD_DATASET, f, repo_type="dataset")
        dfs.append(pd.read_parquet(p))
    df = pd.concat(dfs, ignore_index=True)

    # 한글 매핑 빠진 라벨이 있으면 바로 알려주고 멈춘다
    missing = sorted(set(df["label"]) - set(LABEL_KO))
    if missing:
        raise RuntimeError(f"한글 매핑 누락 {len(missing)}개: {missing[:5]}")

    IMG_DIR.mkdir(parents=True, exist_ok=True)
    index = {"train": [], "val": [], "classes_ko": []}

    # 클래스마다 15장 있는데 0,5,10번째처럼 일정 간격으로 골라 val로 뺀다
    val_positions = set(range(0, 15, max(1, 15 // val_per_class)))

    df = df.sort_values("label").reset_index(drop=True)
    per_class_counter: dict[str, int] = {}
    classes_seen: list[str] = []
    for _, row in df.iterrows():
        en = row["label"]
        ko = LABEL_KO[en]
        if ko not in classes_seen:
            classes_seen.append(ko)
        k = per_class_counter.get(ko, 0)
        per_class_counter[ko] = k + 1
        # 바이트 풀어서 jpg로 저장
        img_dict = row["image"]
        raw = img_dict["bytes"] if isinstance(img_dict, dict) else img_dict
        im = Image.open(io.BytesIO(raw)).convert("RGB")
        cls_dir = IMG_DIR / _safe_dir(ko)
        cls_dir.mkdir(parents=True, exist_ok=True)
        fpath = cls_dir / f"{k:02d}.jpg"
        if force or not fpath.exists():
            im.save(fpath, "JPEG", quality=92)
        rec = {"path": str(fpath.relative_to(config.ROOT)), "label_ko": ko, "label_en": en}
        index_target = "val" if k in val_positions else "train"
        index[index_target].append(rec)

    index["classes_ko"] = classes_seen
    INDEX_PATH.write_text(json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8")
    return index


def load_index() -> dict:
    if not INDEX_PATH.exists():
        return prepare()
    return json.loads(INDEX_PATH.read_text(encoding="utf-8"))


def load_split(split: str):
    """'train' 또는 'val'을 주면 (이미지, 한글라벨, 경로) 튜플 리스트로 돌려준다."""
    from PIL import Image

    idx = load_index()
    out = []
    for rec in idx[split]:
        p = config.ROOT / rec["path"]
        out.append((Image.open(p).convert("RGB"), rec["label_ko"], rec["path"]))
    return out


if __name__ == "__main__":
    idx = prepare()
    print("classes:", len(idx["classes_ko"]))
    print("train:", len(idx["train"]), "val:", len(idx["val"]))
    from collections import Counter

    vc = Counter(r["label_ko"] for r in idx["val"])
    print("val/class (min,max):", min(vc.values()), max(vc.values()))
