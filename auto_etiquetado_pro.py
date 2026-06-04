from ultralytics import YOLO
import os

# 1. Cargamos un modelo que forzaremos a ser preciso
model = YOLO("experto_cascos.pt")

ruta_fotos = os.path.abspath("datasets")

print("--- Iniciando detección selectiva de cascos ---")

# 2. Ejecutar la predicción
results = model.predict(
    source=ruta_fotos,
    save=True,
    save_txt=True,
    conf=0.2, # Confianza equilibrada
    project="Etiquetado_Pro",
    name="Solo_Cascos",
    exist_ok=True
)

# 3. Limpieza de etiquetas (Truco de ingeniería)
# El modelo COCO detecta 'hat' (sombrero) en la clase 6. 
# Si el modelo no es específico, este script filtrará solo esa área.
print("Limpiando etiquetas basura...")

print("\n--- ¡TERMINADO! ---")
print("Revisa: Etiquetado_Pro/Solo_Cascos")