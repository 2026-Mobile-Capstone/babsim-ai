"""한식 143-클래스 데이터셋 다운로드 + 이미지 저장 + train/val 분할."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from babsim import data  # noqa: E402


def main() -> None:
    idx = data.prepare()
    print(f"클래스: {len(idx['classes_ko'])}개")
    print(f"train: {len(idx['train'])}장  /  val: {len(idx['val'])}장")
    print("저장 위치: data/kfood_images/<한글메뉴>/NN.jpg")
    print("인덱스: data/kfood_index.json")


if __name__ == "__main__":
    main()
