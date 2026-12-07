
from pathlib import Path

from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "best.pt"
DATA_PATH = ROOT / "evaluation" / "data.yaml"
TEST_IMAGES = ROOT / "evaluation" / "yolo_test" / "images"


def main():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Файл модели не найден: {MODEL_PATH}")

    if not DATA_PATH.is_file():
        raise FileNotFoundError(f"Файл датасета не найден: {DATA_PATH}")

    image_count = sum(
        1 for path in TEST_IMAGES.iterdir()
        if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    )

    if image_count == 0:
        raise FileNotFoundError(
            f"В папке тестовых изображений ничего не найдено: {TEST_IMAGES}"
        )

    print(f"Тестовых изображений: {image_count}")
    print("Загрузка модели...")

    model = YOLO(str(MODEL_PATH))

    print("Оценка на независимой тестовой выборке...")

    results = model.val(
        data=str(DATA_PATH),
        split="test",
        device="cpu",
        plots=True
    )

    print("\n========== РЕЗУЛЬТАТЫ ОЦЕНКИ ==========")

    print("\nМЕТРИКИ МАСОК:")
    print(f"Precision:  {results.seg.mp:.4f}")
    print(f"Recall:     {results.seg.mr:.4f}")
    print(f"mAP50:      {results.seg.map50:.4f}")
    print(f"mAP50-95:   {results.seg.map:.4f}")

    print("\nМЕТРИКИ РАМОК:")
    print(f"Precision:  {results.box.mp:.4f}")
    print(f"Recall:     {results.box.mr:.4f}")
    print(f"mAP50:      {results.box.map50:.4f}")
    print(f"mAP50-95:   {results.box.map:.4f}")

    print("\nОценка завершена.")


if __name__ == "__main__":
    main()
