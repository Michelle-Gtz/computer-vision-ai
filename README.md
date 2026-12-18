# Sistema de Asistencia Automatizada con Reconocimiento Facial

Sistema que detecta y registra automáticamente la asistencia de las personas
reconociendo sus rostros con la librería [DeepFace](https://github.com/serengil/deepface).

El sistema **registra** a cada persona una sola vez (guardando sus *embeddings*
faciales) y después, al ver su rostro por la cámara (o en una imagen/video),
**marca su asistencia** en un archivo CSV con fecha y hora, sin duplicados por día.
Además simula el envío de una notificación al supervisor o padre de familia.

## Funcionalidades

- Registro de personas con la webcam o desde imágenes.
- Detección de rostros y extracción de *embeddings* con DeepFace (modelo `Facenet`).
- Reconocimiento facial por similitud coseno contra la base de datos de rostros.
- Toma de asistencia en **tiempo real** (webcam), o desde una **imagen**, una
  **carpeta de imágenes** o un **video**.
- Registro de asistencia en `attendance/attendance.csv` (una vez por persona por día).
- Notificación simulada en consola al registrar a una persona.
- Salida de imágenes procesadas (con las cajas y nombres) en `attendance/processed/`.

## Requisitos

- **Python 3.10 – 3.12** (recomendado 3.11; TensorFlow aún no soporta 3.13).
- Webcam (opcional: también funciona con imágenes o video).
- Conexión a internet la **primera vez**, para descargar los pesos del modelo (~90 MB).
- En Windows usa el **Python oficial de [python.org](https://www.python.org/downloads/)**
  o Anaconda, **no** el Python de MSYS2/Git Bash (no tiene wheels de NumPy/TensorFlow).

## Instalación

1. Clona o descarga este repositorio y entra a la carpeta del proyecto.

2. Crea y activa un entorno virtual.

   **Windows (PowerShell):**
   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   ```

   **Windows (CMD):**
   ```bat
   python -m venv .venv
   .venv\Scripts\activate.bat
   ```

   **macOS / Linux:**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

3. Instala las dependencias:
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

## Uso

Todos los comandos se ejecutan desde la raíz del proyecto (con el entorno virtual activo).

### 1. Registrar personas

Con la webcam (captura interactiva):
```bash
python main.py register --name "Ana" --source 0 --samples 5
```
- Se abre una ventana con la cámara.
- Presiona **ESPACIO** para capturar cada muestra (se recomiendan 5, variando el ángulo).
- Presiona **q** para cancelar.

Desde imágenes (una foto o una carpeta con fotos de la persona):
```bash
python main.py register --name "Ana" --source fotos/ana
python main.py register --name "Ana" --source fotos/ana.jpg
```
En cada imagen se toma el rostro más grande detectado.

### 2. Tomar asistencia

En tiempo real con la webcam:
```bash
python main.py attend --source 0
```

Desde una imagen:
```bash
python main.py attend --source foto_grupo.jpg
```

Desde una carpeta de imágenes:
```bash
python main.py attend --source fotos/grupo
```

Desde un video:
```bash
python main.py attend --source clase.mp4
```

### 3. Listar personas registradas
```bash
python main.py list
```

## Salidas

- **Asistencia:** `attendance/attendance.csv`
  Columnas: `date, time, name, confidence, source`.
- **Imágenes procesadas:** `attendance/processed/*_resultado.jpg`
  (solo cuando la entrada es imagen o carpeta).
- **Base de embeddings:** `data/db/embeddings.pkl` (se crea automáticamente).

Ejemplo de salida en consola al reconocer a alguien:
```
[ASISTENCIA] Ana registrado a las 09:15:42 (confianza 97.3%)
[NOTIFICACION SIMULADA] Se envio una notificacion al supervisor/padre confirmando la asistencia de Ana.
```

## Cómo funciona

1. **Detección:** DeepFace localiza los rostros en cada frame.
2. **Embedding:** cada rostro se convierte en un vector numérico con el modelo `Facenet`.
3. **Reconocimiento:** se compara el vector contra los embeddings registrados usando
   distancia coseno. Si la distancia es menor al umbral (`0.40`), se considera la misma persona.
4. **Asistencia:** si la persona es reconocida y no había sido registrada hoy, se
   escribe una fila en el CSV y se simula la notificación.

## Prueba rápida sin webcam

1. Coloca 1–3 fotos de una persona en `fotos/ana/`.
2. Regístrala:
   ```bash
   python main.py register --name "Ana" --source fotos/ana
   ```
3. Toma asistencia sobre otra foto de esa persona:
   ```bash
   python main.py attend --source fotos/prueba_ana.jpg
   ```
4. Revisa `attendance/attendance.csv`.

## Configuración

Los parámetros principales están en `src/config.py`:

| Parámetro            | Descripción                                   | Default    |
|----------------------|-----------------------------------------------|------------|
| `MODEL_NAME`         | Modelo de DeepFace para embeddings            | `Facenet`  |
| `DETECTOR_BACKEND`   | Detector de rostros de DeepFace               | `opencv`   |
| `DISTANCE_THRESHOLD` | Umbral de distancia coseno para aceptar match | `0.40`     |

- Si hay **falsos positivos** (confunde personas), baja el umbral (p. ej. `0.35`).
- Si **no reconoce** a personas registradas, súbelo (p. ej. `0.45`) o registra más muestras.

## Solución de problemas

- **"No se pudo abrir la camara"**: verifica que la webcam no esté en uso por otra app
  y que el índice sea correcto (prueba `--source 1`).
- **No detecta rostros**: mejora la iluminación, mira de frente a la cámara y evita fondos
  muy cargados.
- **La primera ejecución tarda**: DeepFace descarga el modelo; es normal.
- **Reconocimiento lento**: es esperado en CPU. Puedes usar imágenes/video en lugar de
  tiempo real, o reducir la resolución del video.
- **Error de TensorFlow con Python 3.13**: usa Python 3.10–3.12.
- **`ValueError: ... requires tf-keras package`**: `pip install tf-keras` (ya está en `requirements.txt`).
- **Error de NumPy (C-API 0x12 vs 0x11)**: falta NumPy 2; ejecuta `pip install "numpy>=2"`.

## Estructura del proyecto

```
.
├── main.py              # CLI (register / attend / list)
├── requirements.txt
├── README.md
├── src/
│   ├── config.py        # Rutas y parámetros
│   ├── recognizer.py    # Detección + embeddings (DeepFace)
│   ├── database.py      # Persistencia de embeddings y matching
│   ├── attendance.py    # Registro CSV + notificación simulada
│   ├── register.py      # Registro desde webcam / imágenes
│   └── recognize.py     # Toma de asistencia (webcam/imagen/carpeta/video)
├── data/db/             # (generado) base de embeddings
└── attendance/          # (generado) CSV y resultados
```

## Notas

- El reconocimiento facial tiene implicaciones de privacidad: usa el sistema solo con
  el consentimiento de las personas registradas.
- Las "notificaciones" son simuladas con mensajes en consola, tal como permite el proyecto.
