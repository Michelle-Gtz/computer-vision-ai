"""Detección de rostros y extracción de embeddings con DeepFace."""

from typing import List, Dict, Any

import numpy as np
from deepface import DeepFace

from .config import MODEL_NAME, DETECTOR_BACKEND


def analyze_frame(frame_bgr: np.ndarray) -> List[Dict[str, Any]]:
    """Detecta todos los rostros de un frame y devuelve embedding + caja de cada uno.

    Args:
        frame_bgr: Imagen en formato BGR (formato nativo de OpenCV).

    Returns:
        Lista de diccionarios con las claves ``embedding`` y ``box``.
    """
    try:
        representations = DeepFace.represent(
            img_path=frame_bgr,
            model_name=MODEL_NAME,
            detector_backend=DETECTOR_BACKEND,
            enforce_detection=True,
            align=True,
        )
    except ValueError:
        return []

    detections: List[Dict[str, Any]] = []
    for rep in representations:
        area = rep["facial_area"]
        detections.append(
            {
                "embedding": np.asarray(rep["embedding"], dtype=np.float32),
                "box": (
                    int(area["x"]),
                    int(area["y"]),
                    int(area["w"]),
                    int(area["h"]),
                ),
            }
        )
    return detections


def cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Distancia coseno entre dos embeddings (0 = idénticos)."""
    a_norm = a / (np.linalg.norm(a) + 1e-10)
    b_norm = b / (np.linalg.norm(b) + 1e-10)
    return float(1.0 - np.dot(a_norm, b_norm))
