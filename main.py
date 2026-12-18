"""CLI del sistema de asistencia con reconocimiento facial (DeepFace).

Uso:
    python main.py register --name "Ana" --source 0
    python main.py register --name "Ana" --source fotos/ana
    python main.py attend --source 0
    python main.py attend --source foto.jpg
    python main.py list
"""

import argparse
import sys

from src.config import ensure_dirs
from src.database import load_db
from src.recognize import run_attendance
from src.register import register_from_path, register_from_webcam


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Sistema de asistencia automatizada con reconocimiento facial (DeepFace)."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_register = sub.add_parser("register", help="Registrar una nueva persona.")
    p_register.add_argument("--name", required=True, help="Nombre de la persona.")
    p_register.add_argument(
        "--source",
        default="0",
        help="Camara (0) o ruta a una imagen/carpeta de imagenes.",
    )
    p_register.add_argument(
        "--samples",
        type=int,
        default=5,
        help="Numero de muestras a capturar con la webcam (default: 5).",
    )

    p_attend = sub.add_parser("attend", help="Tomar asistencia.")
    p_attend.add_argument(
        "--source",
        default="0",
        help="Camara (0), imagen, carpeta de imagenes o archivo de video.",
    )

    sub.add_parser("list", help="Listar las personas registradas.")

    return parser


def main() -> int:
    parser = _build_parser()
    args = parser.parse_args()
    ensure_dirs()

    try:
        if args.command == "register":
            if str(args.source).isdigit():
                register_from_webcam(args.name, int(args.source), args.samples)
            else:
                register_from_path(args.name, args.source)

        elif args.command == "attend":
            run_attendance(args.source)

        elif args.command == "list":
            db = load_db()
            if not db:
                print("No hay personas registradas.")
            else:
                print("Personas registradas:")
                for name, embeddings in db.items():
                    print(f"  - {name} ({len(embeddings)} muestra(s))")
    except RuntimeError as exc:
        print(f"Error: {exc}")
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
