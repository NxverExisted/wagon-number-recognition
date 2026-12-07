
import json
import zipfile
import shutil
from pathlib import Path, PureWindowsPath

# Папка проекта
PROJECT_DIR = Path(__file__).resolve().parent.parent

# Архив Label Studio
ARCHIVE_PATH = PROJECT_DIR / "evaluation" / "labelstudio_export.zip"

# Папка с результатами преобразования
OUTPUT_DIR = PROJECT_DIR / "evaluation" / "yolo_test"
IMAGES_DIR = OUTPUT_DIR / "images"
LABELS_DIR = OUTPUT_DIR / "labels"

# Создаём необходимые папки
IMAGES_DIR.mkdir(parents=True, exist_ok=True)
LABELS_DIR.mkdir(parents=True, exist_ok=True)

if not ARCHIVE_PATH.exists():
    raise FileNotFoundError(
        f"Не найден архив: {ARCHIVE_PATH}"
    )

with zipfile.ZipFile(ARCHIVE_PATH, "r") as archive:

    # Читаем JSON с разметкой
    coco = json.loads(archive.read("result.json"))

    images = coco["images"]
    annotations = coco["annotations"]
    categories = coco["categories"]

    # ID категории -> ID класса YOLO
    categories = sorted(categories, key=lambda x: x["id"])
    category_to_class = {
        category["id"]: index
        for index, category in enumerate(categories)
    }

    # Группируем аннотации по фотографиям
    annotations_by_image = {}

    for annotation in annotations:
        image_id = annotation["image_id"]

        annotations_by_image.setdefault(
            image_id, []
        ).append(annotation)

    # Список файлов внутри ZIP
    archive_files = {
        name.replace("\\", "/").lower(): name
        for name in archive.namelist()
    }

    processed = 0

    for image_info in images:

        image_id = image_info["id"]
        width = image_info["width"]
        height = image_info["height"]

        # Имя фотографии
        filename = PureWindowsPath(
            image_info["file_name"]
        ).name

        # Ищем фотографию внутри ZIP
        archive_name = f"images/{filename}".lower()

        if archive_name not in archive_files:
            raise FileNotFoundError(
                f"Фотография не найдена в ZIP: {filename}"
            )

        # Извлекаем фотографию
        source = archive.open(
            archive_files[archive_name]
        )

        with source, open(IMAGES_DIR / filename, "wb") as target:
            shutil.copyfileobj(source, target)

        # Создаём TXT-файл разметки
        label_path = LABELS_DIR / (
            Path(filename).stem + ".txt"
        )

        lines = []

        for annotation in annotations_by_image.get(
            image_id, []
        ):

            class_id = category_to_class[
                annotation["category_id"]
            ]

            segmentation = annotation["segmentation"]

            if len(segmentation) != 1:
                raise ValueError(
                    f"Неожиданное число полигонов: {filename}"
                )

            polygon = segmentation[0]

            if len(polygon) < 6 or len(polygon) % 2:
                raise ValueError(
                    f"Некорректный полигон: {filename}"
                )

            # Нормализуем координаты от 0 до 1
            normalized = []

            for i in range(0, len(polygon), 2):

                x = polygon[i] / width
                y = polygon[i + 1] / height

                if not (0 <= x <= 1 and 0 <= y <= 1):
                    raise ValueError(
                        f"Координата за пределами изображения: {filename}"
                    )

                normalized.append(f"{x:.6f}")
                normalized.append(f"{y:.6f}")

            line = str(class_id) + " " + " ".join(normalized)
            lines.append(line)

        label_path.write_text(
            "\n".join(lines),
            encoding="utf-8"
        )

        processed += 1
        print(f"Готово: {filename}")

# Создаём data.yaml
yaml_path = PROJECT_DIR / "evaluation" / "data.yaml"

yaml_content = f"""path: {OUTPUT_DIR.as_posix()}
train: images
val: images
test: images

names:
  0: wagon_number
"""

yaml_path.write_text(
    yaml_content,
    encoding="utf-8"
)

print("\nПРЕОБРАЗОВАНИЕ ЗАВЕРШЕНО!")
print(f"Обработано фотографий: {processed}")
print(f"Аннотаций: {len(annotations)}")
print(f"Изображения: {IMAGES_DIR}")
print(f"Разметка: {LABELS_DIR}")
print(f"Конфигурация: {yaml_path}")
