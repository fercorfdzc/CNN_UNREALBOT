import os
import cv2

# Configuración
VIDEO_PATH = "session1.avi"
RAW_IMAGES_DIR = "raw_images"
TARGET_FPS = 5

# Crear directorio si no existe
os.makedirs(RAW_IMAGES_DIR, exist_ok=True)

# Abrir video
cap = cv2.VideoCapture(VIDEO_PATH)
if not cap.isOpened():
    print(f"Error: No se pudo abrir el video {VIDEO_PATH}")
    exit(1)

# Obtener información del video
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
video_fps = cap.get(cv2.CAP_PROP_FPS)

if video_fps <= 0:
    # Fallback si no se lee bien la tasa del video
    video_fps = 30.0

# Calcular el paso de fotogramas para lograr los FPS objetivo
# Ej: 30 fps / 5 fps = extraer 1 de cada 6 fotogramas
frame_step = max(1, round(video_fps / TARGET_FPS))
expected_extractions = total_frames // frame_step

print("\n=== EXTRACCIÓN DE FOTOGRAMAS ===")
print(f"Archivo de video: {VIDEO_PATH}")
print(f"FPS del video original: {video_fps:.2f}")
print(f"Total de fotogramas en el video: {total_frames}")
print(f"Muestreando a: {TARGET_FPS} FPS de video")
print(f"Paso de fotograma: Se extraerá 1 de cada {frame_step} fotogramas.")
print(f"Se espera extraer aproximadamente: {expected_extractions} imágenes.")
print("Comenzando extracción. Esto puede tardar un momento...\n")

extracted_count = 0
frame_idx = 0

while frame_idx < total_frames:
    # Posicionar captura en el fotograma deseado
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ret, frame = cap.read()
    
    if not ret:
        break
        
    # Guardar fotograma
    filename = f"frame_{frame_idx:06d}.jpg"
    filepath = os.path.join(RAW_IMAGES_DIR, filename)
    cv2.imwrite(filepath, frame)
    extracted_count += 1
    
    if extracted_count % 100 == 0:
        print(f"Progreso: {frame_idx}/{total_frames} fotogramas analizados. {extracted_count} imágenes extraídas.")
        
    # Avanzar al siguiente paso
    frame_idx += frame_step

cap.release()
print("\n=== EXTRACCIÓN COMPLETADA ===")
print(f"Total de imágenes guardadas en '{RAW_IMAGES_DIR}': {extracted_count}")
print("¡Listo! Ahora puedes ejecutar 'python detect_ball.py' para procesar el dataset.")
