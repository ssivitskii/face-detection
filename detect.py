"""Поиск лиц на фото, видео и с веб-камеры: OpenCV и нейросеть YuNet."""

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2

MODEL = Path(__file__).parent / "models" / "face_detection_yunet_2026may.onnx"
WINDOW = "Face Detection"
GREEN = (80, 220, 60)


@dataclass
class Face:
    x: int
    y: int
    width: int
    height: int
    score: float
    landmarks: list[tuple[int, int]]  # глаза, кончик носа, уголки рта


class FaceDetector:
    def __init__(self, min_score=0.6, max_side=1280):
        self.max_side = max_side
        self.model = cv2.FaceDetectorYN.create(str(MODEL), "", (320, 320), min_score)

    def detect(self, image):
        """Возвращает лица в координатах исходного кадра, слева направо."""
        height, width = image.shape[:2]
        # YuNet обучена на лицах примерно до 300 px, поэтому большие кадры уменьшаем.
        scale = min(1.0, self.max_side / max(height, width))
        if scale < 1:
            size = (max(1, round(width * scale)), max(1, round(height * scale)))
            image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
        self.model.setInputSize((image.shape[1], image.shape[0]))
        _, rows = self.model.detect(image)

        faces = []
        for row in rows if rows is not None else []:
            values = [round(float(v) / scale) for v in row[:14]]
            points = list(zip(values[4::2], values[5::2]))
            faces.append(Face(*values[:4], float(row[14]), points))
        return sorted(faces, key=lambda face: face.x)


def draw_faces(image, faces):
    result = image.copy()
    line = max(1, round(max(image.shape[:2]) / 600))
    for face in faces:
        corner = (face.x + face.width, face.y + face.height)
        cv2.rectangle(result, (face.x, face.y), corner, GREEN, line)
        for point in face.landmarks:
            cv2.circle(result, point, line, GREEN, -1)
        label_at = (face.x, max(12 * line, face.y - 3 * line))
        cv2.putText(result, f"{face.score:.2f}", label_at,
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4 * line, GREEN, line, cv2.LINE_AA)
    return result


def window_closed(delay):
    """Показывает кадр delay мс. True, если нажали q или Esc либо закрыли окно."""
    key = cv2.waitKey(delay) & 0xFF
    return key in (27, ord("q")) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1


def process_image(detector, source, output):
    image = cv2.imread(source)
    if image is None:
        sys.exit(f"Не удалось прочитать изображение: {source}")
    faces = detector.detect(image)
    result = draw_faces(image, faces)
    print(f"Найдено лиц: {len(faces)}")
    if output:
        if not cv2.imwrite(str(output), result):
            sys.exit(f"Не удалось записать файл: {output}")
        print(f"Сохранено: {output}")
    else:
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        cv2.imshow(WINDOW, result)
        while not window_closed(50):
            pass


def process_video(detector, source, output):
    is_camera = source.isdigit()
    capture = cv2.VideoCapture(int(source) if is_camera else source)
    if not capture.isOpened():
        hint = "Проверьте номер камеры и доступ к ней в настройках системы." if is_camera \
            else "Файл повреждён или формат не поддерживается."
        sys.exit(f"Не удалось открыть {source}. {hint}")

    show = is_camera or not output
    fps = capture.get(cv2.CAP_PROP_FPS) or 30
    writer = None
    frames = most_faces = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            faces = detector.detect(frame)
            result = draw_faces(frame, faces)
            frames += 1
            most_faces = max(most_faces, len(faces))
            if output:
                if writer is None:
                    codec = cv2.VideoWriter_fourcc(*"mp4v")
                    size = (frame.shape[1], frame.shape[0])
                    writer = cv2.VideoWriter(str(output), codec, fps, size)
                    if not writer.isOpened():
                        sys.exit(f"Не удалось записать файл: {output}")
                writer.write(result)
            if show:
                cv2.imshow(WINDOW, result)
                if window_closed(1):
                    break
    except KeyboardInterrupt:
        pass  # Ctrl+C: сохраняем то, что успели обработать
    finally:
        capture.release()
        if writer:
            writer.release()

    if not frames:
        sys.exit(f"Не удалось прочитать ни одного кадра: {source}")
    print(f"Обработано кадров: {frames}, больше всего лиц в кадре: {most_faces}")
    if output:
        print(f"Сохранено: {output}")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", help="путь к фото или видео либо номер камеры, например 0")
    parser.add_argument("-o", "--output", type=Path,
                        help="куда сохранить результат; без него откроется окно")
    parser.add_argument("--min-score", type=float, default=0.6,
                        help="минимальная уверенность от 0 до 1 (по умолчанию 0.6)")
    parser.add_argument("--max-side", type=int, default=1280,
                        help="до какой длинной стороны уменьшать кадр (по умолчанию 1280)")
    args = parser.parse_args()
    if not 0 <= args.min_score <= 1:
        parser.error("--min-score должен быть от 0 до 1")
    if args.max_side < 32:
        parser.error("--max-side должен быть не меньше 32")
    return args


def main():
    args = parse_args()
    # Скрывает служебное предупреждение OpenCV 5 о выборе устройства.
    cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)

    is_camera = args.source.isdigit()
    if not is_camera and not Path(args.source).is_file():
        sys.exit(f"Файл не найден: {args.source}")
    is_image = not is_camera and cv2.haveImageReader(args.source)
    if args.output:
        if args.output.resolve() == Path(args.source).resolve():
            sys.exit("Результат нельзя записать поверх исходного файла.")
        if is_image and not cv2.haveImageWriter(str(args.output)):
            sys.exit("Для фото укажите файл .jpg или .png.")
        if not is_image and args.output.suffix.lower() != ".mp4":
            sys.exit("Для видео укажите файл .mp4.")
        args.output.parent.mkdir(parents=True, exist_ok=True)

    detector = FaceDetector(args.min_score, args.max_side)
    process = process_image if is_image else process_video
    process(detector, args.source, args.output)


if __name__ == "__main__":
    main()
