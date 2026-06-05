import os
import cv2
import pandas as pd
import torch
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms as transforms

class BallDataset(Dataset):
    def __init__(self, csv_file, images_dir, img_size=(64, 64)):
        """
        Args:
            csv_file (string): Ruta al archivo CSV con las anotaciones.
            images_dir (string): Carpeta donde están guardadas las imágenes.
            img_size (tuple): Tamaño al que se redimensionarán las imágenes para la CNN.
        """
        self.images_dir = images_dir
        self.img_size = img_size
        
        # Leer el CSV
        self.df = pd.read_csv(csv_file)
        
        # Determinar el tamaño original del primer frame de forma dinámica
        if len(self.df) > 0:
            sample_img_path = os.path.join(self.images_dir, self.df.iloc[0]['image'])
            sample_img = cv2.imread(sample_img_path)
            if sample_img is not None:
                self.orig_h, self.orig_w, _ = sample_img.shape
            else:
                self.orig_h, self.orig_w = 480, 640  # Fallback a resolución común
        else:
            self.orig_h, self.orig_w = 480, 640
            
        # Definir transformaciones estándar (Redimensionar a 64x64, Tensor y Normalizar)
        self.transform = transforms.Compose([
            transforms.Resize(self.img_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                                 std=[0.229, 0.224, 0.225])
        ])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_name = row['image']
        x_px = float(row['x'])
        y_px = float(row['y'])
        present = float(row['present'])

        img_path = os.path.join(self.images_dir, img_name)
        image = Image.open(img_path).convert('RGB')
        
        image_tensor = self.transform(image)
        
        if present == 1.0:
            x_norm = x_px / self.orig_w
            y_norm = y_px / self.orig_h
        else:
            x_norm = 0.0
            y_norm = 0.0
            
        coords = torch.tensor([x_norm, y_norm], dtype=torch.float32)
        present_label = torch.tensor([present], dtype=torch.float32)

        return image_tensor, coords, present_label
