"""Toma de asistencia desde webcam, imagen, carpeta o video."""

import os
from pathlib import Path
from typing import Any, Dict, List

import cv2

from .attendance import mark_attendance
from .config import DISTANCE_THRESHOLD, IMAGE_EXTS, PROCESSED_DIR, VIDEO_EXTS
from .database import load_db, match_embedding
from .recognizer import analyze_frame

UNKNOWN = "Desconocido"


def _annotate(
    frame: Any,
    detections: List[Dict[str, Any]],
    db: Dict[str, Any],
    source_label: str,
) -> Any:
    """Dibuja cajas/etiquetas y registra la asistencia de los rostros reconocidos."""
    for det in detections:
        x, y, w, h = det["box"]
        name = UNKNOWN
        distance = None

        if db:
            matched_name, distance = match_embedding(
                det["embedding"], db, DISTANCE_THRESHOLD
            )
            if matched_name is not None:
                name = matched_name
                mark_attendance(name, distance, source=source_label)

        color = (0, 200, 0) if name != UNKNOWN else (0, 0, 255)
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        label = name if distance is None else f"{name} ({1.0 - distance:.2f})"
        cv2.putText(
            frame,
            label,
            (x, max(20, y - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            color,
            2,
        )
    return frame


def _run_live(cam_index: int, db: Dict[str, Any]) -> None:
    cap = cv2.VideoCapture(cam_index)
    if not cap.isOpened():
        raise RuntimeError(f"No se pudo abrir la camara {cam_index}.")

    print("Asistencia en vivo. Presiona 'q' para salir.")
    while True:
        ok, frame = cap.read()
        if not ok:
            print("No se pudo leer un frame de la camara.")
            break

        detections = analyze_frame(frame)
        _annotate(frame, detections, db, "webcam")
        cv2.imshow("Sistema de Asistencia - DeepFace", frame)

        if (cv2.waitKey(1) & 0xFF) == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


def _save_result(frame: Any, source_path: str) -> Path:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out_path = PROCESSED_DIR / f"{Path(source_path).stem}_resultado.jpg"
    cv2.imwrite(str(out_path), frame)
    return out_path


def _run_single_image(path: str, db: Dict[str, Any]) -> None:
    frame = cv2.imread(path)
    if frame is None:
        raise RuntimeError(f"No se pudo leer la imagen: {path}")

    detections = analyze_frame(frame)
    if not detections:
        print(f"No se detectaron rostros en: {path}")
        return

    _annotate(frame, detections, db, path)
    out_path = _save_result(frame, path)
    print(f"Imagen procesada. Resultado guardado en: {out_path}")


def _run_images_dir(directory: str, db: Dict[str, Any]) -> None:
    images = [
        os.path.join(directory, fn)
        for fn in sorted(os.listdir(directory))
        if fn.lower().endswith(IMAGE_EXTS)
    ]
    if not images:
        print(f"No se encontraron imagenes en: {directory}")
        return

    for path in images:
        frame = cv2.imread(path)
        if frame is None:
            print(f"  No se pudo leer: {path}")
            continue
        detections = analyze_frame(frame)
        if not detections:
            print(f"  Sin rostros: {path}")
            continue
        _annotate(frame, detections, db, path)
        out_path = _save_result(frame, path)
        print(f"  Procesado: {path} -> {out_path}")


def _run_video(path: str, db: Dict[str, Any]) -> None:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f"No se pudo abrir el video: {path}")

    print("Procesando video. Presiona 'q' para detener.")
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        detections = analyze_frame(frame)
        _annotate(frame, detections, db, path)
        cv2.imshow("Sistema de Asistencia - DeepFace", frame)

        if (cv2.waitKey(1) & 0xFF) == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("Video procesado.")


def run_attendance(source: str) -> None:
    """Punto de entrada para la toma de asistencia."""
    db = load_db()
    if not db:
        print("No hay personas registradas.")
        print("Registra primero con: python main.py register --name \"Nombre\"")
        return

    src = str(source)
    if src.isdigit():
        _run_live(int(src), db)
    elif os.path.isdir(src):
        _run_images_dir(src, db)
    elif src.lower().endswith(VIDEO_EXTS):
        _run_video(src, db)
    else:
        _run_single_image(src, db)
