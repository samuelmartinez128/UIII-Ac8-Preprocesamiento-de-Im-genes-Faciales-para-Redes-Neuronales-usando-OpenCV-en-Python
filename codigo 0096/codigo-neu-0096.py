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

# Mostrar tipo y dimensiones (alto, ancho, canales) como indica la guía
print(f"Tipo de dato: {type(img_color)}")
print(f"Dimensiones imagen original (alto, ancho, canales): {img_color.shape}")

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
print(f"Dimensiones escala de grises (alto, ancho): {img_gray.shape}")

cv2.imshow('5. Escala de Grises 0096', img_gray)
cv2.waitKey(0)

# =====================================================================
# 3. DETECCIÓN DE ROSTRO Y OJOS (CON CLASIFICADORES DE RESPALDO)
# =====================================================================
clasificadores_rostro = [
    'haarcascade_frontalface_default.xml',
    'haarcascade_frontalface_alt.xml',
    'haarcascade_frontalface_alt2.xml',
    'haarcascade_frontalface_alt_tree.xml'
]

faces_detected = ()
for xml_rostro in clasificadores_rostro:
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + xml_rostro)
    faces_detected = face_cascade.detectMultiScale(img_gray, scaleFactor=1.1, minNeighbors=5)
    if len(faces_detected) > 0:
        print(f"Rostro detectado usando: {xml_rostro}")
        break

img_deteccion = img_color.copy()

if len(faces_detected) > 0:
    (x, y, w, h) = faces_detected[0]
    cv2.rectangle(img_deteccion, (x, y), (x + w, y + h), (0, 255, 0), 2)
    cv2.imshow('6. Rostro Detectado 0096', img_deteccion)
    cv2.waitKey(0)

    # Detección de ojos (intenta normal y luego con soporte para gafas)
    eyes_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')
    eyes = eyes_cascade.detectMultiScale(img_gray[y:y+h, x:x+w])

    if len(eyes) < 2:
        print("Probando clasificador de ojos con gafas (haarcascade_eye_tree_eyeglasses.xml)...")
        eyes_glasses_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye_tree_eyeglasses.xml')
        eyes_alt = eyes_glasses_cascade.detectMultiScale(img_gray[y:y+h, x:x+w])
        if len(eyes_alt) >= len(eyes):
            eyes = eyes_alt

    # Filtrar solo los 2 ojos más grandes en caso de falsos positivos (como detectar 3 o 4)
    if len(eyes) > 2:
        eyes = sorted(eyes, key=lambda e: e[2] * e[3], reverse=True)[:2]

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
        print(f"Ángulo de inclinación corregido: {angle:.2f}°")
    else:
        print("No se detectaron 2 ojos claros; no se aplicará rotación.")

    rows, cols = img_color.shape[:2]
    M = cv2.getRotationMatrix2D((cols / 2, rows / 2), angle, 1)
    img_rotated = cv2.warpAffine(img_color, M, (cols, rows))
    
    cv2.imshow('8. Imagen Enderezada 0096', img_rotated)
    cv2.waitKey(0)
# =====================================================================
    # 5. RE-DETECCIÓN Y RECORTE DE LA CARA (CUADRO PEQUEÑO / EXACTO)
    # =====================================================================
    img_rotated_gray = cv2.cvtColor(img_rotated, cv2.COLOR_BGR2GRAY)
    faces_rotated = face_cascade.detectMultiScale(img_rotated_gray, scaleFactor=1.1, minNeighbors=5)
    
    if len(faces_rotated) > 0:
        (x, y, w, h) = faces_rotated[0]

    p = 20  # Padding (solo para comparar visualmente el cuadro grande)
    y1 = max(0, y - p + 1)
    y2 = min(rows, y + h + p)
    x1 = max(0, x - p + 1)
    x2 = min(cols, x + w + p)

    # Copia para visualizar ambos cuadros verdes
    img_cuadros = img_rotated.copy()
    cv2.rectangle(img_cuadros, (x, y), (x + w, y + h), (0, 255, 0), 2)     # Cuadro pequeño (el que se recortará)
    cv2.rectangle(img_cuadros, (x1, y1), (x2, y2), (0, 255, 0), 2)         # Cuadro grande (con padding)

    cv2.imshow('8.5. Vista Previa Cuadros 0096', img_cuadros)
    cv2.waitKey(0)
    
    # Recorte usando el CUADRO MÁS PEQUEÑO (sin padding)
    img_crop = img_rotated[y:y+h, x:x+w]
    cv2.imwrite(ruta_guardado, img_crop)
    print(f"Recorte exacto (cuadro pequeño) guardado en: {ruta_guardado}")
    
    cv2.imshow('9. Recorte de Cara (Cuadro Pequeño) 0096', img_crop)
    cv2.waitKey(0)
# =====================================================================
# 6. REDIMENSIONAMIENTO DE IMÁGENES (DEL RECORTE PEQUEÑO)
# =====================================================================
width, height = 300, 300
orig_h, orig_w = img_crop.shape[:2]

# 6A. Comparación visual de los 4 métodos de interpolación del artículo
interp_nearest = cv2.resize(img_crop, (width, height), interpolation=cv2.INTER_NEAREST)
interp_linear  = cv2.resize(img_crop, (width, height), interpolation=cv2.INTER_LINEAR)
interp_cubic   = cv2.resize(img_crop, (width, height), interpolation=cv2.INTER_CUBIC)
interp_area    = cv2.resize(img_crop, (width, height), interpolation=cv2.INTER_AREA)

# Etiquetar cada variante para identificarlas en la ventana comparativa
cv2.putText(interp_nearest, "INTER_NEAREST", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
cv2.putText(interp_linear,  "INTER_LINEAR",  (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
cv2.putText(interp_cubic,   "INTER_CUBIC",   (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
cv2.putText(interp_area,    "INTER_AREA",    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

# Unir en una sola ventana 2x2 para comparar calidad
fila_superior = np.hstack((interp_nearest, interp_linear))
fila_inferior = np.hstack((interp_cubic, interp_area))
comparacion_interp = np.vstack((fila_superior, fila_inferior))

cv2.imshow('10. Comparacion Interpolacion (Recorte Pequeno) 0096', comparacion_interp)
cv2.waitKey(0)

# 6B. Redimensionamiento óptimo según el tamaño del recorte pequeño
if orig_w > width or orig_h > height:
    metodo_interp = cv2.INTER_AREA    # Recomendado por OpenCV para reducir
    nombre_interp = "INTER_AREA (reducción)"
else:
    metodo_interp = cv2.INTER_CUBIC   # Recomendado por OpenCV para ampliar con mejor detalle
    nombre_interp = "INTER_CUBIC (ampliación)"

print(f"Redimensionando recorte pequeño ({orig_w}x{orig_h}) a {width}x{height} con {nombre_interp}")
img_resized = cv2.resize(img_crop, (width, height), interpolation=metodo_interp)

cv2.imshow('11. Redimensionada Optima 300x300 0096', img_resized)
cv2.waitKey(0)

# =====================================================================
# 7. NORMALIZACIÓN VISUAL (CORRECCIÓN DE CONTRASTE / ILUMINACIÓN)
# =====================================================================
norm_img = np.zeros((width, height), dtype=np.uint8)
norm_img = cv2.normalize(img_resized, norm_img, 0, 255, cv2.NORM_MINMAX)

# Mostrar antes (redimensionada) vs después (normalizada) lado a lado
comparacion_norm = np.hstack((img_resized, norm_img))
cv2.imshow('12. Antes vs Normalizada (NORM_MINMAX) 0096', comparacion_norm)
cv2.waitKey(0)

# Guardar también la imagen final lista para red neuronal (300x300 normalizada)
ruta_final = os.path.join(base_dir, 'resultados', 'final_normalizada_0096.jpg')
cv2.imwrite(ruta_final, norm_img)
print(f"Imagen final normalizada guardada en: {ruta_final}")

cv2.destroyAllWindows()
print("Samuel Martinez NC 0096")