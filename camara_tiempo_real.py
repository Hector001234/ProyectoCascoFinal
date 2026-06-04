import cv2
import time
from ultralytics import YOLO

# 1. Cargamos el modelo entrenado personalizado de la raíz
model = YOLO("experto_cascos.pt")

# 2. Inicializamos la captura de la cámara web
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: No se pudo acceder a la cámara web.")
    exit()

print("--- Sistema de Seguridad Avanzado Activo ---")

while True:
    inicio_frame = time.time()
    
    ret, frame = cap.read()
    if not ret:
        break

    # 3. Inferencia con umbral ultra bajo para capturar detecciones en contraluz
    results = model.predict(source=frame, conf=0.15, stream=True)

    hay_casco = False
    caja_rostro = None
    conf_rostro = 0.0
    
    caja_sin_casco = None
    conf_sin_casco = 0.0

    # 4. Primer pase: Analizar qué clases encontró la IA en el frame
    for r in results:
        boxes = r.boxes
        for box in boxes:
            cls = int(box.cls[0])
            conf = float(box.conf[0])
            coords = [int(c) for c in box.xyxy[0]]

            if cls == 0 and conf >= 0.25:
                hay_casco = True
                # Dibujar el casco inmediatamente en verde
                cv2.rectangle(frame, (coords[0], coords[1]), (coords[2], coords[3]), (0, 255, 0), 3)
                cv2.putText(frame, f"Con Casco: {conf:.2f}", (coords[0], max(coords[1] - 10, 20)), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                
            elif cls == 1:
                # Guardamos la ubicación de la cara por si no trae casco
                caja_rostro = coords
                conf_rostro = conf
                
            elif cls == 2:
                # Guardamos la detección explícita de "Sin Casco"
                caja_sin_casco = coords
                conf_sin_casco = conf

    # 5. Lógica de asignación de Alerta Roja (Si no hay casco detectado)
    if not hay_casco:
        if caja_sin_casco and conf_sin_casco >= 0.25:
            # Caso A: La IA detectó explícitamente la clase NO-Hardhat
            x1, y1, x2, y2 = caja_sin_casco
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 3)
            cv2.putText(frame, f"¡ALERTA! Sin Casco: {conf_sin_casco:.2f}", (x1, max(y1 - 10, 20)), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            
        elif caja_rostro:
            # Caso B: Redundancia de seguridad. Si ve tu cara pero no ve un casco, ¡Alerta Roja!
            x1, y1, x2, y2 = caja_rostro
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 3)
            cv2.putText(frame, f"¡ALERTA! Sin Casco: {conf_rostro:.2f}", (x1, max(y1 - 10, 20)), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

    # 6. Calcular y mostrar los FPS
    fin_frame = time.time()
    fps = 1 / (fin_frame - inicio_frame)
    cv2.putText(frame, f"FPS: {int(fps)}", (20, 40), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    cv2.imshow("Sistema Inteligente de Seguridad - UAEMex", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("--- Monitoreo Terminado ---")