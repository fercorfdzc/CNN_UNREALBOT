import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
import torch.optim as optim
import matplotlib.pyplot as plt
import numpy as np

# Importar nuestros componentes locales
from dataset import BallDataset
from model import BallDetectorCNN

# Configuración de rutas y parámetros
CSV_FILE = "../preprocesamiento/dataset/metadata.csv"
IMAGES_DIR = "../preprocesamiento/dataset/images"
MODEL_SAVE_PATH = "cnn_ball_detector.pth"

BATCH_SIZE = 32
LEARNING_RATE = 0.001
EPOCHS = 20
VAL_SPLIT = 0.2

# Seleccionar dispositivo (GPU si está disponible)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Dispositivo de entrenamiento seleccionado: {device}")

def train():
    # 1. Cargar el Dataset
    if not os.path.exists(CSV_FILE):
        print(f"Error: No se encontró el archivo de metadatos {CSV_FILE}.")
        print("Por favor, asegúrate de que el dataset esté generado en 'preprocesamiento/dataset/'.")
        return

    full_dataset = BallDataset(csv_file=CSV_FILE, images_dir=IMAGES_DIR)
    dataset_size = len(full_dataset)
    
    if dataset_size == 0:
        print("Error: El dataset está vacío.")
        return
        
    print(f"Dataset cargado con éxito. Tamaño total: {dataset_size} imágenes.")
    
    # Obtener resolución original
    orig_w = full_dataset.orig_w
    orig_h = full_dataset.orig_h
    print(f"Resolución original de video para cálculo de error: {orig_w}x{orig_h} píxeles.")
    
    # 2. Dividir en Entrenamiento y Validación
    val_size = int(dataset_size * VAL_SPLIT)
    train_size = dataset_size - val_size
    
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, drop_last=False)
    
    print(f"Tamaño del set de entrenamiento: {train_size} imágenes.")
    print(f"Tamaño del set de validación: {val_size} imágenes.")
    
    # 3. Inicializar Modelo, Optimizador y Funciones de Pérdida
    model = BallDetectorCNN().to(device)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    criterion_presence = nn.BCEWithLogitsLoss()
    criterion_coords = nn.MSELoss(reduction='none')

    # Guardar métricas de pérdidas y rendimiento para graficar
    history = {
        'train_loss': [], 'val_loss': [],
        'val_accuracy': [], 'val_f1': [],
        'val_avg_distance_px': []
    }
    
    best_val_loss = float('inf')
    
    # 4. Bucle de Entrenamiento
    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0.0
        running_class_loss = 0.0
        running_coord_loss = 0.0
        
        for images, targets_coords, targets_presence in train_loader:
            images = images.to(device)
            targets_coords = targets_coords.to(device)
            targets_presence = targets_presence.to(device)
            
            optimizer.zero_grad()
            
            pred_coords, pred_presence = model(images)
            
            # Pérdida de presencia
            loss_presence = criterion_presence(pred_presence, targets_presence)
            
            # Pérdida de coordenadas enmascarada
            loss_coords_raw = criterion_coords(pred_coords, targets_coords)
            loss_coords = (loss_coords_raw * targets_presence).sum() / (targets_presence.sum() * 2 + 1e-8)
            
            # Pérdida combinada
            loss = loss_presence + loss_coords * 2.0
            
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * BATCH_SIZE
            running_class_loss += loss_presence.item() * BATCH_SIZE
            running_coord_loss += loss_coords.item() * BATCH_SIZE
            
        epoch_train_loss = running_loss / train_size
        
        # 5. Validación y Evaluación de Métricas
        model.eval()
        running_val_loss = 0.0
        
        # Inicializar acumuladores para métricas
        tp, fp, tn, fn = 0, 0, 0, 0
        total_pixel_distance = 0.0
        valid_coords_count = 0
        
        with torch.no_grad():
            for images, targets_coords, targets_presence in val_loader:
                images = images.to(device)
                targets_coords = targets_coords.to(device)
                targets_presence = targets_presence.to(device)
                
                pred_coords, pred_presence = model(images)
                
                # Pérdidas
                loss_presence = criterion_presence(pred_presence, targets_presence)
                loss_coords_raw = criterion_coords(pred_coords, targets_coords)
                loss_coords = (loss_coords_raw * targets_presence).sum() / (targets_presence.sum() * 2 + 1e-8)
                loss = loss_presence + loss_coords * 2.0
                
                running_val_loss += loss.item() * images.size(0)
                
                # Clasificación binaria (Presencia)
                probs = torch.sigmoid(pred_presence)
                preds_bin = (probs > 0.5).float()
                
                # Calcular True Positives, False Positives, True Negatives, False Negatives
                tp += ((preds_bin == 1.0) & (targets_presence == 1.0)).sum().item()
                fp += ((preds_bin == 1.0) & (targets_presence == 0.0)).sum().item()
                tn += ((preds_bin == 0.0) & (targets_presence == 0.0)).sum().item()
                fn += ((preds_bin == 0.0) & (targets_presence == 1.0)).sum().item()
                
                # Calcular error de distancia real en píxeles (solo si la pelota está presente en la etiqueta)
                present_mask = (targets_presence == 1.0).squeeze(1)
                if present_mask.sum() > 0:
                    p_coords = pred_coords[present_mask]
                    t_coords = targets_coords[present_mask]
                    
                    # Desnormalizar coordenadas a píxeles del video original
                    pred_x = p_coords[:, 0] * orig_w
                    pred_y = p_coords[:, 1] * orig_h
                    target_x = t_coords[:, 0] * orig_w
                    target_y = t_coords[:, 1] * orig_h
                    
                    # Distancia euclidiana
                    distances = torch.sqrt((pred_x - target_x)**2 + (pred_y - target_y)**2)
                    
                    total_pixel_distance += distances.sum().item()
                    valid_coords_count += present_mask.sum().item()
                    
        # Calcular promedios finales de validación
        epoch_val_loss = running_val_loss / val_size
        
        # Métricas de Clasificación
        val_acc = (tp + tn) / (tp + fp + tn + fn + 1e-8)
        val_prec = tp / (tp + fp + 1e-8)
        val_rec = tp / (fn + tp + 1e-8)
        val_f1 = 2 * (val_prec * val_rec) / (val_prec + val_rec + 1e-8)
        
        # Métricas de Regresión (Error de Distancia promedio en píxeles)
        val_avg_distance = total_pixel_distance / (valid_coords_count + 1e-8)
        
        # Registrar en el historial
        history['train_loss'].append(epoch_train_loss)
        history['val_loss'].append(epoch_val_loss)
        history['val_accuracy'].append(val_acc)
        history['val_f1'].append(val_f1)
        history['val_avg_distance_px'].append(val_avg_distance)
        
        print(f"Época {epoch+1:02d}/{EPOCHS:02d} | "
              f"Train Loss: {epoch_train_loss:.4f} | Val Loss: {epoch_val_loss:.4f} | "
              f"Val Acc: {val_acc*100:.1f}% | Val F1: {val_f1:.3f} | "
              f"Error Distancia: {val_avg_distance:.2f} px")
        
        # Guardar el mejor modelo según la pérdida de validación
        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            torch.save(model.state_dict(), MODEL_SAVE_PATH)
            print(f"  --> ¡Mejor modelo guardado en '{MODEL_SAVE_PATH}' con Pérdida Val: {best_val_loss:.4f}!")

    # 6. Graficar curvas de pérdida y métricas
    plt.figure(figsize=(15, 5))
    
    # Subplot 1: Pérdida total
    plt.subplot(1, 3, 1)
    plt.plot(history['train_loss'], label='Train Loss', color='blue')
    plt.plot(history['val_loss'], label='Val Loss', color='orange')
    plt.title('Pérdida Combinada')
    plt.xlabel('Épocas')
    plt.ylabel('Pérdida')
    plt.legend()
    plt.grid(True)
    
    # Subplot 2: Precisión de Clasificación y F1-Score
    plt.subplot(1, 3, 2)
    plt.plot(history['val_accuracy'], label='Accuracy', color='green')
    plt.plot(history['val_f1'], label='F1-Score', color='purple')
    plt.title('Métricas de Detección de Pelota')
    plt.xlabel('Épocas')
    plt.ylabel('Valor (0.0 - 1.0)')
    plt.legend()
    plt.grid(True)
    
    # Subplot 3: Error de distancia promedio (en píxeles originales)
    plt.subplot(1, 3, 3)
    plt.plot(history['val_avg_distance_px'], label='Error Promedio (px)', color='red')
    plt.title('Error de Ubicación de Pelota')
    plt.xlabel('Épocas')
    plt.ylabel('Píxeles de Error')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig('loss_curves.png')
    print("\nGráficos de pérdida y métricas guardados en 'loss_curves.png'.")
    print(f"Mejor pérdida de validación: {best_val_loss:.4f}")

if __name__ == "__main__":
    train()
