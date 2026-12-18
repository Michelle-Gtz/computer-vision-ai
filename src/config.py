"""Configuración central del proyecto."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"
DB_DIR = DATA_DIR / "db"
EMBEDDINGS_FILE = DB_DIR / "embeddings.pkl"

ATTENDANCE_DIR = BASE_DIR / "attendance"
ATTENDANCE_FILE = ATTENDANCE_DIR / "attendance.csv"
PROCESSED_DIR = ATTENDANCE_DIR / "processed"

MODEL_NAME = "Facenet"
DETECTOR_BACKEND = "opencv"
DISTANCE_THRESHOLD = 0.40

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
VIDEO_EXTS = (".mp4", ".avi", ".mov", ".mkv")


def ensure_dirs() -> None:
    """Crea los directorios de trabajo si no existen."""
    DB_DIR.mkdir(parents=True, exist_ok=True)
    ATTENDANCE_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
