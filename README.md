# 🦓 Zebra Crossing Detector OpenCV

Detector de cruces peatonales tipo cebra usando **Python** y **OpenCV**.  
El sistema busca franjas blancas en la imagen, recorta candidatos, aplica filtros de preprocesamiento y compara cada ROI con el modelo `zebra.pkl`.

## Vista previa de detección

Al clonar el repositorio, puedes ver un ejemplo del resultado esperado del detector:

![Ejemplo de detección de cruce peatonal tipo cebra](image.png)

🛠 Requisitos
- Python 3.8+
- opencv-python
- numpy
- scikit-image
- scikit-learn
- joblib

Instala los paquetes con:

```bash
pip install -r requirements.txt
```

🚀 Cómo funciona
1. Entrenamiento (`resources/model.py`)
   - Carga imágenes desde `resources/dataset/Zebra`.
   - Extrae características HOG de cada imagen.
   - Entrena un `OneClassSVM` para el patrón de cebra.
   - Guarda el modelo y estadísticas de calibración de score en `resources/zebra.pkl`.

2. Detección en tiempo real (`resources/detection.py`)
   - Si se ejecuta sin argumentos, abre automáticamente la cámara `0`.
   - También puede analizar una imagen pasada por argumento.
   - Encuentra áreas claras mediante filtros de gris, CLAHE, umbral adaptativo, HSV y morfología.
   - Recorta candidatos y usa la imagen completa como respaldo cuando conviene.
   - Extrae HOG del ROI y clasifica con `zebra.pkl`.
   - Muestra detecciones con rectángulos, confianza calibrada, score del modelo y cantidad de franjas.

▶️ Uso

1. Entrena el modelo:

```bash
python resources/model.py
```

2. Ejecuta el detector:

```bash
python resources/detection.py
```

Presiona `q` para salir.

3. Analiza una imagen puntual:

```bash
python resources/detection.py resources/dataset/Zebra/imagen_00050.jpg
```

4. Guarda una imagen anotada:

```bash
python resources/detection.py resources/dataset/Zebra/imagen_00050.jpg -o salida.jpg
```

5. Usa otra cámara:

```bash
python resources/detection.py --camera 1
```

📁 Estructura
- `resources/model.py` — genera `zebra.pkl`
- `resources/detection.py` — detector en tiempo real
- `resources/dataset/Zebra` — imágenes de entrenamiento
- `resources/zebra.pkl` — modelo entrenado
# Zebra-Crossing-Detection-OpenCV-main
