# ProyectoCascoFinal — Detección de Cascos de Seguridad en Tiempo Real

Sistema de visión por computadora basado en **YOLOv8** (`ultralytics`) y **OpenCV** para detectar en tiempo real si una persona porta casco de seguridad (`Con Casco`, `Ignorar`, `¡ALERTA! Sin Casco`).

## Archivos principales

- `camara_tiempo_real.py` — Inferencia en vivo desde cámara web usando `experto_cascos.pt`.
- `entrenar_final_h.py` — Script de entrenamiento del modelo YOLO (`epochs=50`, `imgsz=640`).
- `auto_etiquetado_pro.py` — Utilidad de auto-etiquetado para el dataset.
- `data.yaml` — Configuración de clases y rutas del dataset.
- `experto_cascos.pt` — Pesos entrenados del modelo.

## Requisitos e instalación

```bash
pip install ultralytics opencv-python
```

## Uso

Para iniciar la detección en tiempo real con cámara web:

```bash
python camara_tiempo_real.py
```

Para reentrenar el modelo:

```bash
python entrenar_final_h.py
```
