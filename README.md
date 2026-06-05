# CNN Ball Detector (Detector de Pelota con Redes Neuronales Convolucionales)

Este subproyecto implementa una Red Neuronal Convolucional (CNN) en PyTorch entrenada para realizar dos tareas simultáneamente sobre fotogramas de video:
1. **Clasificación:** Detectar si la pelota está presente en el fotograma o no.
2. **Regresión:** Estimar las coordenadas `(x, y)` del centro de la pelota en la imagen (normalizadas entre 0.0 y 1.0) en caso de que esté presente.

---

## Estructura del Proyecto

El proyecto está organizado en las siguientes carpetas:

```text
CNN_prueba_dos/
├── preprocesamiento/                # Extracción de fotogramas y detección inicial con YOLO
│   ├── detect_ball_yolo.py          # Generador de dataset usando YOLOv8 como anotador
│   ├── extract_frames.py            # Script auxiliar para separar video en fotogramas
│   └── dataset/                     # Set de datos generado
│       ├── images/                  # Fotogramas extraídos del video (.jpg)
│       └── metadata.csv             # Coordenadas reales (GT) y presencia de la pelota
│
├── entrenamiento_cnn/               # Código de la red neuronal PyTorch
│   ├── model.py                     # Arquitectura de la CNN (BallDetectorCNN)
│   ├── dataset.py                   # PyTorch Dataset Loader (BallDataset)
│   ├── train.py                     # Script para entrenar el modelo
│   ├── test.py                      # Script para probar inferencia en imágenes aleatorias
│   ├── export_onnx.py               # Exportador a formato ONNX para integración OpenCV C++
│   ├── cnn_ball_detector.pth        # Pesos entrenados del mejor modelo
│   └── evaluacion_modelo.ipynb      # Notebook de Jupyter interactivo con visualización
│
├── recursos_readme/                 # Recursos visuales utilizados en el README (PNG)
│   ├── loss_curves.png
│   ├── result_frame_001050.png
│   └── result_frame_001710.png
│
└── README.md                        # Este archivo
```

---

##  Cómo Ejecutar el Proyecto

### 1. Requisitos de Dependencias
Asegúrate de contar con el entorno virtual activado (`conda activate robot` o tu entorno preferido) e instala:
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install opencv-python pandas matplotlib pillow onnx
```

### 2. Entrenamiento de la CNN
Para poner a entrenar el modelo desde cero usando el dataset guardado en `preprocesamiento/`:
```bash
cd entrenamiento_cnn
python train.py
```
*Esto entrenará la red por 20 épocas, guardará los mejores pesos en `cnn_ball_detector.pth` y exportará las gráficas a `loss_curves.png`.*

### 3. Pruebas y Evaluación
Para correr una inferencia de prueba visual sobre 10 imágenes aleatorias:
```bash
python test.py
```
*Este comando listará una tabla de aciertos/fallos y guardará los fotogramas resultantes en `test_results/` con círculos verdes (predicciones del modelo) y cruces azules (etiqueta real).*

Para realizar la evaluación de manera interactiva celda por celda y graficar los resultados directamente en tu pantalla, puedes usar el Notebook:
* `evaluacion_modelo.ipynb`

---

## Resultados del Entrenamiento y Test

### Curvas de Aprendizaje (Pérdidas y Métricas)
El modelo entrenó por 20 épocas en CPU/GPU logrando su mejor desempeño de validación en la **Época 11**:

![Curvas de Pérdidas y Métricas](recursos_readme/loss_curves.png)
*(Si la imagen no carga, puedes [Abrir la imagen de curvas aquí](recursos_readme/loss_curves.png))*

### Resumen de Métricas (Mejor Época)
* **Pérdida de Validación Mínima (Val Loss):** 0.2932
* **Precisión de Clasificación (Val Acc):** 87.7%
* **F1-Score de Detección:** 0.838
* **Error de Distancia Promedio en Píxeles:** 42.86 píxeles (en resolución original de 640x480)
* **Tiempo de Inferencia (por fotograma):**
  * **PC de Desarrollo (CPU):** ~0.0012 segundos (1.2 ms), equivalente a ~780 FPS.
  * **Proyección en Raspberry Pi 5 (Cortex-A76 @ 2.4GHz):**
    * **Con PyTorch (CPU estándar):** ~0.005 a 0.008 segundos (5 a 8 ms), equivalente a ~120 - 200 FPS.
    * **Con ONNX Runtime (CPU optimizado con NEON):** ~0.0015 a 0.003 segundos (1.5 a 3.0 ms), equivalente a ~330 - 660 FPS.

### Metodología de Cálculo y Proyección para Raspberry Pi 5

Para estimar los tiempos de procesamiento en la Raspberry Pi 5, realizamos un desglose analítico basado en las operaciones del modelo y la capacidad de cómputo del chip Broadcom BCM2712 (Cortex-A76 a 2.4 GHz):

1. **Complejidad del Modelo (Cálculo de Operaciones / FLOPs):**
   Un paso hacia adelante (forward pass) en nuestra arquitectura requiere calcular las operaciones de convolución y multiplicación de matrices:
   * **Conv1:** $8 \text{ filtros} \times (64 \times 64 \text{ pixeles}) \times (3 \times 3 \times 3 \text{ pesos}) \approx 884,736 \text{ MACs}$ (Multiply-Accumulate).
   * **Conv2:** $16 \text{ filtros} \times (32 \times 32 \text{ pixeles}) \times (8 \times 3 \times 3 \text{ pesos}) \approx 1,179,648 \text{ MACs}$.
   * **Conv3:** $32 \text{ filtros} \times (16 \times 16 \text{ pixeles}) \times (16 \times 3 \times 3 \text{ pesos}) \approx 1,179,648 \text{ MACs}$.
   * **Capas Lineales:** $\approx 131,264 \text{ MACs}$.
   * **Total de Operaciones:** $\approx 3.37 \text{ millones de MACs} \approx 6.74 \text{ millones de FLOPs}$ (2 FLOPs por cada MAC).

2. **Capacidad de Cómputo del CPU (Cortex-A76):**
   * Cada núcleo Cortex-A76 a 2.4 GHz posee unidades vectoriales (NEON SIMD) capaces de ejecutar hasta **16 FLOPs por ciclo de reloj** usando instrucciones FMA de precisión simple.
   * Rendimiento Teórico Pico (1 núcleo): $2.4\text{ GHz} \times 16\text{ FLOPs/ciclo} = 38.4\text{ GFLOPS}$ (38,400 millones de operaciones por segundo).
   * Proyectando una eficiencia práctica conservadora del **10%** debido a transferencias de memoria, llamadas del sistema y overhead de Python: el rendimiento real ronda los **3.84 GFLOPS** (3,840 millones de operaciones por segundo).

3. **Cálculo de Latencia Proyectada:**
   * $\text{Tiempo de procesamiento teóricamente estimado} = \frac{6.74\text{ millones de FLOPs}}{3,840\text{ millones de FLOPs/s}} \approx 0.00175\text{ segundos} \approx 1.75\text{ ms}$.
   * **Ajuste por librerías:** 
     * Con **ONNX Runtime (C++)**, el overhead del framework es extremadamente bajo, resultando en un tiempo de **~1.5 a 3.0 ms** por fotograma (~330 - 660 FPS).
     * Con **PyTorch**, el overhead de ejecución de Python y asignación de memoria dinámica eleva el tiempo real a **~5 a 8 ms** por fotograma (~120 - 200 FPS).

### Tabla de Resultados de Prueba Visual (Muestra de 10 fotogramas aleatorios)

| Imagen | Real (x, y, Pres) | Predicción (x, y, Conf) | Resultado |
| :--- | :--- | :--- | :--- |
| frame_010182.jpg | N/A, Pres=0 | N/A, Conf=0.06 | **ACIERTO** |
| frame_001710.jpg | (273, 258), Pres=1 | (304, 262), Conf=0.98 | **ACIERTO** |
| frame_007560.jpg | N/A, Pres=0 | N/A, Conf=0.01 | **ACIERTO** |
| frame_001050.jpg | (499, 276), Pres=1 | (476, 275), Conf=0.96 | **ACIERTO** |
| frame_003726.jpg | (406, 205), Pres=1 | (405, 182), Conf=0.97 | **ACIERTO** |
| frame_000396.jpg | (174, 276), Pres=1 | (216, 269), Conf=0.97 | **ACIERTO** |
| frame_002982.jpg | (493, 113), Pres=1 | (475, 147), Conf=1.00 | **ACIERTO** |
| frame_001320.jpg | (291, 227), Pres=1 | (319, 223), Conf=0.92 | **ACIERTO** |
| frame_003564.jpg | N/A, Pres=0 | (86, 91), Conf=0.85 | **FALLO (Falso Positivo)** |
| frame_002640.jpg | (399, 256), Pres=1 | (367, 254), Conf=0.99 | **ACIERTO** |

*El modelo muestra una alta precisión en la localización de la pelota cuando está presente (confianza de presencia > 90%) y bajo nivel de falsos positivos.*

### Visualización de Detecciones (Real vs Predicho)

A continuación se muestran ejemplos visuales de las predicciones del modelo:
* **Cruz y círculo azul:** Posición real de la pelota (Ground Truth).
* **Cruz y círculo verde:** Posición predicha por la CNN.

| Ejemplo 1 (Fotograma 001050) | Ejemplo 2 (Fotograma 001710) |
| :---: | :---: |
| ![Ejemplo Detección 1](recursos_readme/result_frame_001050.png)<br>[Abrir Imagen 1 (PNG)](recursos_readme/result_frame_001050.png) | ![Ejemplo Detección 2](recursos_readme/result_frame_001710.png)<br>[Abrir Imagen 2 (PNG)](recursos_readme/result_frame_001710.png) |
