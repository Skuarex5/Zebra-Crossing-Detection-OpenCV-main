# 🦓 Zebra Crossing Detector OpenCV

Zebra-crossing detector using **Python** and **OpenCV**.  
The system searches for white stripes in the image, crops candidates, applies preprocessing filters, and compares each ROI with the `zebra.pkl` model.

## Detection Preview

After cloning the repository, you can see an example of the expected detector output:

![Example of zebra crossing detection](image.png)

🛠 Requirements
- Python 3.8+
- opencv-python
- numpy
- scikit-image
- scikit-learn
- joblib

Install the packages with:

```bash
pip install -r requirements.txt
```

🚀 How it works
1. Training (`resources/model.py`)
   - Loads images from `resources/dataset/Zebra`.
   - Extracts HOG features from each image.
   - Trains a `OneClassSVM` on the zebra pattern.
   - Saves the model and score calibration statistics to `resources/zebra.pkl`.

2. Real-time detection (`resources/detection.py`)
   - When run without arguments, it opens camera `0` automatically.
   - It can also analyze an image passed as an argument.
   - Finds bright areas using grayscale, CLAHE, adaptive thresholding, HSV, and morphology.
   - Crops candidates and uses the full image as fallback when convenient.
   - Extracts HOG from the ROI and classifies it with `zebra.pkl`.
   - Displays detections with rectangles, calibrated confidence, model score, and stripe count.

▶️ Usage

1. Train the model:

```bash
python resources/model.py
```

2. Run the detector:

```bash
python resources/detection.py
```

Press `q` to exit.

3. Analyze a single image:

```bash
python resources/detection.py resources/dataset/Zebra/image_00050.jpg
```

4. Save an annotated image:

```bash
python resources/detection.py resources/dataset/Zebra/image_00050.jpg -o output.jpg
```

5. Use a different camera:

```bash
python resources/detection.py --camera 1
```

📁 Structure
- `resources/model.py` — generates `zebra.pkl`
- `resources/detection.py` — real-time detector
- `resources/dataset/Zebra` — training images
- `resources/zebra.pkl` — trained model
