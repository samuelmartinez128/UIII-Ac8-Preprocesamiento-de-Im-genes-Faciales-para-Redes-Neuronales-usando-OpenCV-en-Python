import os
import numpy as np
import cv2
import math
## Samuel Martinez NC 0096
# =====================================================================
# CONFIGURACIÓN DE RUTAS SEGÚN TU ESTRUCTURA DE CARPETAS
# =====================================================================
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ruta_imagen = os.path.join(base_dir, 'resultados', 'oliveira.jpg')
ruta_guardado = os.path.join(base_dir, 'resultados', 'crop_0096.jpg')

# =====================================================================
# 1. IMAGEN ORIGINAL Y CANALES RGB (VERDE, AZUL Y ROJO)
# =====================================================================
img_color = cv2.imread(ruta_imagen, cv2.IMREAD_COLOR)

if img_color is None:
    print(f"Error: No se encontró la imagen en {ruta_imagen}")
    exit()

cv2.imshow('1. Original 0096', img_color)
cv2.waitKey(0)

# Canal verde (apagando canal 0=Azul y 2=Rojo)
img_verde = img_color.copy()
img_verde[:, :, 0] = 0
img_verde[:, :, 2] = 0
cv2.imshow('2. Canal Verde 0096', img_verde)
cv2.waitKey(0)

# Canal azul (apagando canal 1=Verde y 2=Rojo)
img_azul = img_color.copy()
img_azul[:, :, 1] = 0
img_azul[:, :, 2] = 0
cv2.imshow('3. Canal Azul 0096', img_azul)
cv2.waitKey(0)

# Canal rojo (apagando canal 0=Azul y 1=Verde)
img_rojo = img_color.copy()
img_rojo[:, :, 0] = 0
img_rojo[:, :, 1] = 0
cv2.imshow('4. Canal Rojo 0096', img_rojo)
cv2.waitKey(0)

# =====================================================================
# 2. VERSIÓN EN ESCALA DE GRISES
# =====================================================================
img_gray = cv2.imread(ruta_imagen, cv2.IMREAD_GRAYSCALE)
cv2.imshow('5. Escala de Grises 0096', img_gray)
cv2.waitKey(0)

# =====================================================================
# 3. DETECCIÓN DE ROSTRO Y OJOS
# =====================================================================
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
eyes_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')

img_deteccion = img_color.copy()
faces_detected = face_cascade.detectMultiScale(img_gray, scaleFactor=1.1, minNeighbors=5)

if len(faces_detected) > 0:
    (x, y, w, h) = faces_detected[0]
    cv2.rectangle(img_deteccion, (x, y), (x + w, y + h), (0, 255, 0), 2)
    cv2.imshow('6. Rostro Detectado 0096', img_deteccion)
    cv2.waitKey(0)

    # Detección de ojos dentro del rectángulo del rostro
    eyes = eyes_cascade.detectMultiScale(img_gray[y:y+h, x:x+w])
    for (ex, ey, ew, eh) in eyes:
        cv2.rectangle(img_deteccion, (x+ex, y+ey), (x+ex+ew, y+ey+eh), (255, 255, 255), 2)
    
    cv2.imshow('7. Rostro y Ojos 0096', img_deteccion)
    cv2.waitKey(0)

    # =====================================================================
    # 4. ENDEREZAR LA IMAGEN (ROTACIÓN)
    # =====================================================================
    angle = 0
    if len(eyes) >= 2:
        ojo1_centro = (eyes[0][0] + eyes[0][2] / 2, eyes[0][1] + eyes[0][3] / 2)
        ojo2_centro = (eyes[1][0] + eyes[1][2] / 2, eyes[1][1] + eyes[1][3] / 2)
        
        if ojo1_centro[0] > ojo2_centro[0]:
            ojo1_centro, ojo2_centro = ojo2_centro, ojo1_centro
            
        dy = ojo2_centro[1] - ojo1_centro[1]
        dx = ojo2_centro[0] - ojo1_centro[0]
        angle = math.degrees(math.atan2(dy, dx))

    rows, cols = img_color.shape[:2]
    M = cv2.getRotationMatrix2D((cols / 2, rows / 2), angle, 1)
    img_rotated = cv2.warpAffine(img_color, M, (cols, rows))
    
    cv2.imshow('8. Imagen Enderezada 0096', img_rotated)
    cv2.waitKey(0)

    # =====================================================================
    # 5. RECORTE DE LA CARA (CON PADDING)
    # =====================================================================
    p = 20  # Padding
    y1 = max(0, y - p + 1)
    y2 = min(rows, y + h + p)
    x1 = max(0, x - p + 1)
    x2 = min(cols, x + w + p)
    
    img_crop = img_rotated[y1:y2, x1:x2]
    cv2.imwrite(ruta_guardado, img_crop)
    
    cv2.imshow('9. Recorte de Cara 0096', img_crop)
    cv2.waitKey(0)
else:
    print("No se detectó ningún rostro en la imagen. Saltando pasos 4 al 7.")
    img_crop = img_color.copy()

# =====================================================================
# 6. REDIMENSIONAMIENTO DE IMÁGENES
# =====================================================================
width, height = 300, 300
img_resized = cv2.resize(img_crop, (width, height), interpolation=cv2.INTER_LINEAR)
cv2.imshow('10. Redimensionada 300x300 0096', img_resized)
cv2.waitKey(0)

# =====================================================================
# 7. NORMALIZACIÓN
# =====================================================================
norm_img = np.zeros((300, 300))
norm_img = cv2.normalize(img_resized, norm_img, 0, 255, cv2.NORM_MINMAX)
cv2.imshow('11. Normalizada 0096', norm_img)
cv2.waitKey(0)

cv2.destroyAllWindows()
print("Samuel Martinez NC 0096")