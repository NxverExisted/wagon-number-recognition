
from pathlib import Path
from ultralytics import YOLO
import cv2

# Папка проекта
PROJECT_DIR = Path(__file__).resolve().parent.parent

# Пути к модели и тестовым фотографиям
MODEL_PATH = PROJECT_DIR / "models" / "best.pt"
INPUT_DIR = PROJECT_DIR / "evaluation" / "images"
OUTPUT_DIR = PROJECT_DIR / "evaluation" / "predictions"

# Проверяем наличие модели
if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Модель не найдена: {MODEL_PATH}")

# Проверяем наличие тестовых фотографий
if not INPUT_DIR.exists():
    raise FileNotFoundError(f"Папка с фотографиями не найдена: {INPUT_DIR}")

# Создаём папку для результатов
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Загружаем обученную модель
model = YOLO(str(MODEL_PATH))

# Получаем список фотографий
image_extensions = ["*.jpg", "*.jpeg", "*.png", "*.bmp"]
images = []

for extension in image_extensions:
    images.extend(INPUT_DIR.glob(extension))

if not images:
    raise RuntimeError("Тестовые фотографии не найдены!")

print(f"Найдено фотографий: {len(images)}")

total_objects = 0
processed_images = 0

# Обрабатываем фотографии
for image_path in images:
    print(f"Обработка: {image_path.name}")

    # Проверяем возможность чтения изображения
    image = cv2.imread(str(image_path))

    if image is None:
        print(f"Не удалось прочитать: {image_path.name}")
        continue

    # Выполняем предсказание
    results = model.predict(
        source=image,
        conf=0.25,
        verbose=False
    )

    result = results[0]

    # Подсчитываем найденные объекты
    object_count = len(result.boxes)
    total_objects += object_count

    # Рисуем маски и рамки
    annotated_image = result.plot()

    # Сохраняем результат
    output_path = OUTPUT_DIR / image_path.name
    cv2.imwrite(str(output_path), annotated_image)

    processed_images += 1
    print(f"Найдено номеров: {object_count}")

print("\nТестирование завершено!")
print(f"Обработано фотографий: {processed_images}")
print(f"Всего найдено объектов: {total_objects}")
print(f"Результаты сохранены в: {OUTPUT_DIR}")

