import os
import cv2
import csv
import shutil
from ultralytics import YOLO

# Configuración de rutas
RAW_IMAGES_DIR = "raw_images"
DATASET_DIR = "dataset"
IMAGES_DIR = os.path.join(DATASET_DIR, "images")
VISUAL_DIR = os.path.join(DATASET_DIR, "visual_detections")
CSV_PATH = os.path.join(DATASET_DIR, "metadata.csv")

# Verificar si existen imágenes extraídas
if not os.path.exists(RAW_IMAGES_DIR):
    print(f"Error: La carpeta '{RAW_IMAGES_DIR}' no existe. Por favor ejecuta 'python extract_frames.py' primero.")
    exit(1)

# Listar y ordenar imágenes
image_files = sorted([f for f in os.listdir(RAW_IMAGES_DIR) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
num_images = len(image_files)

if num_images == 0:
    print(f"Error: No se encontraron imágenes en '{RAW_IMAGES_DIR}'.")
    exit(1)

# Crear directorios de salida
os.makedirs(IMAGES_DIR, exist_ok=True)
os.makedirs(VISUAL_DIR, exist_ok=True)

print("\n=== CARGANDO MODELO YOLOv8 ===")
# Inicializar modelo YOLOv8 Nano (se descargará automáticamente en la primera ejecución, pesa ~6MB)
try:
    model = YOLO("yolov8n.pt")
    print("Modelo YOLOv8 cargado con éxito.")
except Exception as e:
    print(f"Error al cargar el modelo: {e}")
    exit(1)

# Clase COCO para pelota deportiva (sports ball) es 32
SPORTS_BALL_CLASS_ID = 32
CONFIDENCE_THRESHOLD = 0.20 # Ajustado para capturar pelotas pequeñas

print("\n=== INICIANDO DETECCIÓN AUTOMÁTICA CON YOLOv8 ===")
print(f"Total de imágenes a procesar: {num_images}")
print("Procesando en segundo plano...")

# Crear el archivo CSV y escribir el encabezado
with open(CSV_PATH, 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['image', 'x', 'y', 'present'])

processed_count = 0
detected_count = 0

for img_name in image_files:
    img_path = os.path.join(RAW_IMAGES_DIR, img_name)
    frame = cv2.imread(img_path)
    if frame is None:
        continue

    # Ejecutar inferencia de YOLOv8
    results = model(frame, verbose=False)
    
    best_box = None
    max_conf = 0.0
    x, y = -1, -1
    present = 0

    # Analizar resultados de la detección
    for result in results:
        boxes = result.boxes
        for box in boxes:
            cls = int(box.cls[0].item())
            conf = float(box.conf[0].item())
            # Filtrar por clase 32 (sports ball) y confianza mínima
            if cls == SPORTS_BALL_CLASS_ID and conf >= CONFIDENCE_THRESHOLD:
                if conf > max_conf:
                    max_conf = conf
                    best_box = box

    visual_frame = frame.copy()

    if best_box is not None:
        # Extraer coordenadas de la caja delimitadora [x1, y1, x2, y2]
        xyxy = best_box.xyxy[0].tolist()
        x1, y1, x2, y2 = int(xyxy[0]), int(xyxy[1]), int(xyxy[2]), int(xyxy[3])
        
        # Calcular el centroide (x, y) de la caja delimitadora
        x = int((x1 + x2) / 2)
        y = int((y1 + y2) / 2)
        present = 1
        detected_count += 1
        
        # Dibujar marcas de depuración en la imagen visual
        cv2.rectangle(visual_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.circle(visual_frame, (x, y), 5, (0, 0, 255), -1)
        cv2.putText(visual_frame, f"Pelota: {max_conf:.2f} ({x}, {y})", (15, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    else:
        cv2.putText(visual_frame, "No detectada", (15, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    # 1. Copiar imagen original LIMPIA al dataset final
    shutil.copy2(img_path, os.path.join(IMAGES_DIR, img_name))
    
    # 2. Guardar imagen marcada en la carpeta de control visual
    cv2.imwrite(os.path.join(VISUAL_DIR, img_name), visual_frame)
    
    # 3. Registrar anotación en CSV
    with open(CSV_PATH, 'a', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([img_name, x, y, present])
        
    processed_count += 1
    if processed_count % 100 == 0:
        print(f"Progreso: {processed_count}/{num_images} imágenes procesadas. Detecciones YOLO: {detected_count}")

print(f"\n=== PROCESAMIENTO COMPLETADO ===")
print(f"Total imágenes procesadas: {processed_count}")
print(f"Pelotas detectadas por YOLOv8: {detected_count} ({detected_count/processed_count*100:.1f}%)")
print(f"Imágenes de entrenamiento: '{IMAGES_DIR}'")
print(f"Imágenes de control visual: '{VISUAL_DIR}'")
print(f"Archivo de metadatos: '{CSV_PATH}'")
