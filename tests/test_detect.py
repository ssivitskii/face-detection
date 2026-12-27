import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from detect import FaceDetector

ROOT = Path(__file__).parent.parent
SAMPLES = ROOT / "samples"


@pytest.mark.parametrize("name, people", [("apollo-11.jpg", 3), ("solvay-1927.jpg", 29)])
def test_finds_everyone_in_photo(name, people):
    assert len(FaceDetector().detect(cv2.imread(str(SAMPLES / name)))) == people


def test_no_faces_in_empty_image():
    assert FaceDetector().detect(np.zeros((480, 640, 3), np.uint8)) == []


def test_large_photo_keeps_original_coordinates():
    photo = cv2.imread(str(SAMPLES / "apollo-11.jpg"))
    large = cv2.resize(photo, None, fx=3, fy=3)
    detector = FaceDetector()
    small_faces, large_faces = detector.detect(photo), detector.detect(large)
    assert len(large_faces) == len(small_faces)
    for small, big in zip(small_faces, large_faces):
        assert (big.x, big.y) == pytest.approx((small.x * 3, small.y * 3), abs=20)
        assert big.landmarks[0] == pytest.approx([v * 3 for v in small.landmarks[0]], abs=20)


def test_video_from_command_line(tmp_path):
    source, output = tmp_path / "in.mp4", tmp_path / "result" / "out.mp4"
    photo = cv2.resize(cv2.imread(str(SAMPLES / "apollo-11.jpg")), (640, 480))
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"mp4v"), 25, (640, 480))
    for _ in range(5):
        writer.write(photo)
    writer.release()

    run = subprocess.run([sys.executable, ROOT / "detect.py", source, "-o", output],
                         capture_output=True, text=True, encoding="utf-8", cwd=tmp_path)

    assert run.returncode == 0, run.stderr
    assert "кадров: 5, больше всего лиц в кадре: 3" in run.stdout
    video = cv2.VideoCapture(str(output))
    assert video.get(cv2.CAP_PROP_FRAME_COUNT) == 5
    assert video.get(cv2.CAP_PROP_FPS) == 25
