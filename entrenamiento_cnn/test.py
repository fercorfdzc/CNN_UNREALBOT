import os
import cv2
import torch
import pandas as pd
import numpy as np
from PIL import Image
import torchvision.transforms as transforms
import random

# Importar componentes locales
from model import BallDetectorCNN

# Configuración de rutas
CSV_FILE = "../preprocesamiento/dataset/metadata.csv"
IMAGES_DIR = "../preprocesamiento/dataset/images"
MODEL_PATH = "cnn_ball_detector.pth"
OUTPUT_TEST_DIR = "test_results"

# Crear directorio de resultados de prueba
os.makedirs(OUTPUT_TEST_DIR, exist_ok=True)

# Transformaciones estándar de la imagen (debe coincidir con dataset.py)
img_size = (64, 64)
transform = transforms.Compose([
    transforms.Resize(img_size),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                         std=[0.229, 0.224, 0.225])
])

def test_inference(num_samples=10):
    # 1. Verificar archivos requeridos
    if not os.path.exists(MODEL_PATH):
        print(f"Error: No se encontró el modelo entrenado en '{MODEL_PATH}'.")
        print("Por favor, entrena la red ejecutando 'python train.py' primero.")
        return

    if not os.path.exists(CSV_FILE):
        print(f"Error: No se encontró el archivo de metadatos en '{CSV_FILE}'.")
        return

    # 2. Cargar modelo y pesos
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = BallDetectorCNN().to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()
    print(f"Modelo cargado de '{MODEL_PATH}' en {device}. Inferencia en modo evaluación.")

    # 3. Leer base de datos y seleccionar muestras aleatorias
    df = pd.read_csv(CSV_FILE)
    if len(df) == 0:
        print("El archivo CSV está vacío.")
        return
        
    sample_indices = random.sample(range(len(df)), min(num_samples, len(df)))
    print(f"\nSeleccionados aleatoriamente {len(sample_indices)} fotogramas para prueba visual.")

    # Obtener dimensiones originales cargando la primera imagen de prueba
    sample_img = cv2.imread(os.path.join(IMAGES_DIR, df.iloc[0]['image']))
    orig_h, orig_w, _ = sample_img.shape

    print(f"Resolución original detectada: {orig_w}x{orig_h}\n")
    print("-" * 85)
    print(f"{'Imagen':<20} | {'Real (x, y, Pres)':<20} | {'Predicción (x, y, Conf)':<25} | {'Resultado'}")
    print("-" * 85)

    # 4. Inferencia en cada muestra
    with torch.no_grad():
        for idx in sample_indices:
            row = df.iloc[idx]
            img_name = row['image']
            gt_x = int(row['x'])
            gt_y = int(row['y'])
            gt_present = int(row['present'])

            # Cargar y preprocesar imagen
            img_path = os.path.join(IMAGES_DIR, img_name)
            img_cv = cv2.imread(img_path)
            if img_cv is None:
                continue

            # Preparar tensor para PyTorch
            pil_img = Image.open(img_path).convert('RGB')
            img_tensor = transform(pil_img).unsqueeze(0).to(device)

            # Inferencia
            pred_coords, pred_presence = model(img_tensor)

            # Extraer probabilidad de presencia
            prob_presence = torch.sigmoid(pred_presence).item()
            pred_present = 1 if prob_presence > 0.5 else 0

            # Desnormalizar coordenadas predichas a píxeles de la imagen original
            pred_x_norm = pred_coords[0][0].item()
            pred_y_norm = pred_coords[0][1].item()
            pred_x = int(pred_x_norm * orig_w)
            pred_y = int(pred_y_norm * orig_h)

            # Dibujar resultados sobre una copia de la imagen original
            output_img = img_cv.copy()

            # Dibujar Verdades de Terreno (Ground Truth) en AZUL
            if gt_present == 1:
                cv2.drawMarker(output_img, (gt_x, gt_y), (255, 0, 0), cv2.MARKER_CROSS, 15, 2)
                cv2.circle(output_img, (gt_x, gt_y), 8, (255, 0, 0), 1)

            # Dibujar Predicciones en VERDE (solo si predice presencia > 50%)
            if pred_present == 1:
                cv2.drawMarker(output_img, (pred_x, pred_y), (0, 255, 0), cv2.MARKER_TILTED_CROSS, 15, 2)
                cv2.circle(output_img, (pred_x, pred_y), 8, (0, 255, 0), 1)

            # Escribir información en la imagen
            info_gt = f"GT: present={gt_present} ({gt_x if gt_present else '-'}, {gt_y if gt_present else '-'})"
            info_pred = f"Pred: conf={prob_presence:.2f} ({pred_x if pred_present else '-'}, {pred_y if pred_present else '-'})"
            
            cv2.putText(output_img, info_gt, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
            cv2.putText(output_img, info_pred, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

            # Guardar la imagen de resultado en test_results/
            save_path = os.path.join(OUTPUT_TEST_DIR, f"result_{img_name}")
            cv2.imwrite(save_path, output_img)

            # Formatear salida para consola
            real_str = f"({gt_x}, {gt_y}), Pres={gt_present}" if gt_present else "N/A, Pres=0"
            pred_str = f"({pred_x}, {pred_y}), Conf={prob_presence:.2f}" if pred_present else f"N/A, Conf={prob_presence:.2f}"
            status = "ACIERTO" if gt_present == pred_present else "FALLO"
            
            print(f"{img_name:<20} | {real_str:<20} | {pred_str:<25} | {status}")

    print("-" * 85)
    print(f"\nPruebas visuales completadas. Imágenes guardadas en la carpeta: '{OUTPUT_TEST_DIR}/'")

if __name__ == "__main__":
    test_inference()
