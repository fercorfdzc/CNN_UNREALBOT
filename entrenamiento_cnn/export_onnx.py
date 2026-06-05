import os
import torch
from model import BallDetectorCNN

MODEL_PATH = "cnn_ball_detector.pth"
ONNX_PATH = "cnn_ball_detector.onnx"

def export_to_onnx():
    if not os.path.exists(MODEL_PATH):
        print(f"Error: No se encontró el modelo entrenado en '{MODEL_PATH}'.")
        print("Por favor, entrena la red primero con 'python train.py'.")
        return
        
    # 1. Cargar modelo con pesos entrenados (forzar CPU para exportación)
    model = BallDetectorCNN()
    model.load_state_dict(torch.load(MODEL_PATH, map_location=torch.device('cpu')))
    model.eval()
    print(f"Modelo cargado de '{MODEL_PATH}'.")

    # 2. Definir una entrada de prueba (dummy input) con el tamaño correcto (1, 3, 64, 64)
    dummy_input = torch.randn(1, 3, 64, 64)

    # 3. Exportar a formato ONNX
    print(f"Exportando modelo a formato ONNX en '{ONNX_PATH}'...")
    torch.onnx.export(
        model, 
        dummy_input, 
        ONNX_PATH, 
        export_params=True,      # Guardar los pesos entrenados dentro del archivo
        opset_version=11,        # Versión de operadores compatible con Raspberry Pi 5
        do_constant_folding=True,# Optimizar operaciones constantes
        input_names=['input'],   # Nombre de la entrada
        output_names=['coords', 'presence'], # Nombres de las salidas
        dynamic_axes=None        # Tamaño de batch fijo para máxima optimización en hardware edge
    )
    
    print("\n=== EXPORTACIÓN EXITOSA ===")
    print(f"Modelo ONNX guardado en: '{os.path.abspath(ONNX_PATH)}'")
    print("\nPara ejecutar este modelo a máxima velocidad en tu Raspberry Pi 5:")
    print("1. Instala el runtime ultra-rápido de ONNX:")
    print("   pip install onnxruntime")
    print("2. Ejemplo de inferencia básica en Python:")
    print("   -------------------------------------------------------------")
    print("   import onnxruntime as ort")
    print("   import numpy as np")
    print("   ")
    print(f"   # Cargar el modelo ONNX")
    print(f"   session = ort.InferenceSession('{ONNX_PATH}')")
    print("   ")
    print("   # Crear entrada aleatoria (reemplazar por tu imagen de 64x64 normalizada)")
    print("   dummy_img = np.random.randn(1, 3, 64, 64).astype(np.float32)")
    print("   ")
    print("   # Ejecutar inferencia (¡Tardará menos de 0.5 milisegundos!)")
    print("   outputs = session.run(None, {'input': dummy_img})")
    print("   pred_coords, pred_presence = outputs[0], outputs[1]")
    print("   -------------------------------------------------------------")

if __name__ == "__main__":
    export_to_onnx()
