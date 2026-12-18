"""Registro de nuevas personas (desde webcam o desde imágenes)."""

import os
from typing import List, Dict, Any

import cv2

from .config import IMAGE_EXTS
from .database import add_embeddings
from .recognizer import analyze_frame


def _largest_detection(detections: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Devuelve la detección con la caja más grande (rostro más cercano)."""
    return max(detections, key=lambda d: d["box"][2] * d["box"][3])


def register_from_webcam(name: str, cam_index: int, samples: int) -> None:
    """Captura varias muestras del rostro de una persona usando la webcam."""
    cap = cv2.VideoCapture(cam_index)
    if not cap.isOpened():
        raise RuntimeError(f"No se pudo abrir la camara {cam_index}.")

    collected: List[Any] = []
    print(f"Registrando a '{name}'.")
    print(f"ESPACIO = capturar, 'q' = cancelar. Necesitas {samples} muestras.")
    print("Consejo: varia ligeramente el angulo/expresion entre capturas.")

    while len(collected) < samples:
        ok, frame = cap.read()
        if not ok:
            print("No se pudo leer un frame de la camara.")
            break

        preview = frame.copy()
        cv2.putText(
            preview,
            f"Muestras: {len(collected)}/{samples}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2,
        )
        cv2.putText(
            preview,
            "ESPACIO=capturar  q=cancelar",
            (10, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2,
        )
        cv2.imshow("Registro - DeepFace", preview)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == 32:  # barra espaciadora
            detections = analyze_frame(frame)
            if not detections:
                print("  No se detecto ningun rostro, intenta de nuevo.")
                continue
            det = _largest_detection(detections)
            collected.append(det["embedding"])
            print(f"  Muestra {len(collected)}/{samples} capturada.")

    cap.release()
    cv2.destroyAllWindows()

    if collected:
        add_embeddings(name, collected)
        print(f"'{name}' registrado con {len(collected)} muestra(s).")
    else:
        print("No se capturaron muestras; no se registro a nadie.")


def register_from_path(name: str, source: str) -> None:
    """Registra a una persona a partir de una imagen o una carpeta de imágenes."""
    paths: List[str] = []
    if os.path.isdir(source):
        for filename in sorted(os.listdir(source)):
            if filename.lower().endswith(IMAGE_EXTS):
                paths.append(os.path.join(source, filename))
    else:
        paths.append(source)

    if not paths:
        print(f"No se encontraron imagenes en: {source}")
        return

    collected: List[Any] = []
    for path in paths:
        frame = cv2.imread(path)
        if frame is None:
            print(f"  No se pudo leer la imagen: {path}")
            continue

        detections = analyze_frame(frame)
        if not detections:
            print(f"  Sin rostro detectado: {path}")
            continue

        det = _largest_detection(detections)
        collected.append(det["embedding"])
        print(f"  Embedding obtenido: {path}")

    if collected:
        add_embeddings(name, collected)
        print(f"'{name}' registrado con {len(collected)} imagen(es).")
    else:
        print("No se obtuvieron embeddings; no se registro a nadie.")
