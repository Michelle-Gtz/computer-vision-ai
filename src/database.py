"""Base de datos de embeddings faciales (persistida en disco con pickle)."""

import pickle
from typing import Dict, List, Optional, Tuple

import numpy as np

from .config import EMBEDDINGS_FILE, ensure_dirs
from .recognizer import cosine_distance


def load_db() -> Dict[str, List[np.ndarray]]:
    """Carga el diccionario ``nombre -> lista de embeddings``."""
    ensure_dirs()
    if EMBEDDINGS_FILE.exists():
        with open(EMBEDDINGS_FILE, "rb") as fh:
            return pickle.load(fh)
    return {}


def save_db(db: Dict[str, List[np.ndarray]]) -> None:
    """Guarda el diccionario de embeddings en disco."""
    ensure_dirs()
    with open(EMBEDDINGS_FILE, "wb") as fh:
        pickle.dump(db, fh)


def add_embeddings(name: str, embeddings: List[np.ndarray]) -> None:
    """Añade (o acumula) embeddings para una persona."""
    db = load_db()
    db.setdefault(name, [])
    db[name].extend(embeddings)
    save_db(db)


def match_embedding(
    embedding: np.ndarray,
    db: Dict[str, List[np.ndarray]],
    threshold: float,
) -> Tuple[Optional[str], float]:
    """Busca la persona más parecida a un embedding.

    Returns:
        (nombre, distancia). ``nombre`` es ``None`` si no supera el umbral.
    """
    best_name: Optional[str] = None
    best_distance = float("inf")

    for name, embeddings in db.items():
        for known in embeddings:
            distance = cosine_distance(embedding, known)
            if distance < best_distance:
                best_distance = distance
                best_name = name

    if best_name is not None and best_distance <= threshold:
        return best_name, best_distance
    return None, best_distance
