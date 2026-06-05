import torch
import torch.nn as nn
import torch.nn.functional as F

class BallDetectorCNN(nn.Module):
    def __init__(self):
        super(BallDetectorCNN, self).__init__()
        
        # Extractor de características convolucional ultra-liviano
        # Entrada: (3, 64, 64)
        self.conv1 = nn.Conv2d(3, 8, kernel_size=3, padding=1)    # Salida: (8, 64, 64)
        self.pool1 = nn.MaxPool2d(2, 2)                           # Salida: (8, 32, 32)
        
        self.conv2 = nn.Conv2d(8, 16, kernel_size=3, padding=1)   # Salida: (16, 32, 32)
        self.pool2 = nn.MaxPool2d(2, 2)                           # Salida: (16, 16, 16)
        
        self.conv3 = nn.Conv2d(16, 32, kernel_size=3, padding=1)  # Salida: (32, 16, 16)
        self.pool3 = nn.MaxPool2d(2, 2)                           # Salida: (32, 8, 8)
        
        # Capa densa compartida (reducida de 256 a 64 unidades)
        # 32 filtros * 8 de ancho * 8 de alto = 2048 características
        self.fc_shared = nn.Linear(32 * 8 * 8, 64)
        self.dropout = nn.Dropout(0.2)
        
        # Cabeza 1: Clasificación de presencia (1 logit)
        self.fc_presence = nn.Linear(64, 1)
        
        # Cabeza 2: Regresión de coordenadas (2 salidas: x, y)
        self.fc_coords = nn.Linear(64, 2)

    def forward(self, x):
        # Convoluciones + Pooling + ReLU
        x = self.pool1(F.relu(self.conv1(x)))
        x = self.pool2(F.relu(self.conv2(x)))
        x = self.pool3(F.relu(self.conv3(x)))
        
        # Aplanar para capas completamente conectadas
        x = x.view(x.size(0), -1)
        
        # Capa oculta compartida
        x = F.relu(self.fc_shared(x))
        x = self.dropout(x)
        
        # Cabeza de presencia (retorna logits sin Sigmoid)
        presence = self.fc_presence(x)
        
        # Cabeza de coordenadas (Sigmoid para restringir a [0, 1])
        coords = torch.sigmoid(self.fc_coords(x))
        
        return coords, presence

if __name__ == "__main__":
    # Prueba de dimensiones
    model = BallDetectorCNN()
    dummy_input = torch.randn(1, 3, 64, 64)  # 1 imagen de 64x64
    pred_coords, pred_presence = model(dummy_input)
    print("Prueba de dimensiones para Raspberry Pi 5:")
    print("  Coords predichas (debe ser 1, 2):", pred_coords.shape)
    print("  Presencia predicha (debe ser 1, 1):", pred_presence.shape)
    
    # Calcular cantidad de parámetros
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Total de parámetros entrenables: {total_params:,}")
