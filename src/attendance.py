"""Registro de asistencia en CSV y notificaciones simuladas."""

import csv
from datetime import datetime
from typing import Set, Tuple

from .config import ATTENDANCE_FILE, ensure_dirs

FIELDS = ["date", "time", "name", "confidence", "source"]

_marked_cache: Set[Tuple[str, str]] = set()


def _already_marked(name: str, date_str: str) -> bool:
    """Indica si la persona ya fue registrada en esa fecha."""
    key = (date_str, name)
    if key in _marked_cache:
        return True
    if not ATTENDANCE_FILE.exists():
        return False

    with open(ATTENDANCE_FILE, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row.get("date") == date_str and row.get("name") == name:
                _marked_cache.add(key)
                return True
    return False


def mark_attendance(name: str, distance: float, source: str = "webcam") -> bool:
    """Registra la asistencia de una persona (una vez por día).

    Returns:
        ``True`` si se registró ahora, ``False`` si ya estaba registrada.
    """
    ensure_dirs()
    now = datetime.now()
    date_str = now.strftime("%Y-%m-%d")
    time_str = now.strftime("%H:%M:%S")

    if _already_marked(name, date_str):
        return False

    is_new_file = not ATTENDANCE_FILE.exists()
    with open(ATTENDANCE_FILE, "a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        if is_new_file:
            writer.writeheader()
        writer.writerow(
            {
                "date": date_str,
                "time": time_str,
                "name": name,
                "confidence": f"{1.0 - distance:.3f}",
                "source": source,
            }
        )

    _marked_cache.add((date_str, name))
    print(
        f"[ASISTENCIA] {name} registrado a las {time_str} "
        f"(confianza {1.0 - distance:.1%})"
    )
    print(
        f"[NOTIFICACION SIMULADA] Se envio una notificacion al supervisor/padre "
        f"confirmando la asistencia de {name}."
    )
    return True
