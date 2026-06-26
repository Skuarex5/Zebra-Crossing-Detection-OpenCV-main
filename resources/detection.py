import argparse
import os

import cv2
import joblib
import numpy as np
from skimage.feature import hog


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(SCRIPT_DIR, "zebra.pkl")
INPUT_SIZE = (64, 64)


def load_model():
    if not os.path.isfile(MODEL_PATH):
        raise FileNotFoundError(f"No se encontro el modelo: {MODEL_PATH}")
    return joblib.load(MODEL_PATH)


def get_classifier(model_bundle):
    if isinstance(model_bundle, dict) and "model" in model_bundle:
        return model_bundle["model"]
    return model_bundle


def get_score_stats(model_bundle):
    if isinstance(model_bundle, dict):
        return model_bundle.get("score_stats")
    return None


def confidence_from_score(score, score_stats):
    if not score_stats:
        return 80.0 if score > 0 else 0.0

    low = score_stats["p05"]
    high = score_stats["p95"]
    if high <= low:
        return 80.0 if score > 0 else 0.0

    normalized = (score - low) / float(high - low)
    normalized = float(np.clip(normalized, 0.0, 1.0))
    return 50.0 + (normalized * 49.0)


def confidence_from_stripes(stripes):
    return float(np.clip(45.0 + (stripes * 9.0), 0.0, 99.0))


def combined_confidence(model_confidence, stripe_count):
    stripe_confidence = confidence_from_stripes(stripe_count)
    return (model_confidence * 0.55) + (stripe_confidence * 0.45)


def resize_keep_aspect(image, max_width=900):
    height, width = image.shape[:2]
    if width <= max_width:
        return image.copy()

    scale = max_width / float(width)
    new_size = (max_width, int(height * scale))
    return cv2.resize(image, new_size, interpolation=cv2.INTER_AREA)


def build_white_marking_mask(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)

    adaptive = cv2.adaptiveThreshold(
        enhanced,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        -6,
    )

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    white = cv2.inRange(hsv, (0, 0, 135), (180, 90, 255))
    mask = cv2.bitwise_and(adaptive, white)

    close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 9))
    open_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close_kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, open_kernel, iterations=1)
    mask = cv2.dilate(mask, open_kernel, iterations=1)
    return mask


def find_candidate_boxes(mask):
    contours = cv2.findContours(mask.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = contours[0] if len(contours) == 2 else contours[1]

    boxes = []
    image_area = mask.shape[0] * mask.shape[1]
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < max(600, image_area * 0.002):
            continue

        x, y, w, h = cv2.boundingRect(contour)
        if w < 45 or h < 25:
            continue

        aspect = w / float(h)
        fill_ratio = area / float(w * h)
        if aspect < 0.25 or aspect > 12.0 or fill_ratio < 0.08:
            continue

        boxes.append((x, y, w, h))

    if not boxes:
        return []

    return merge_nearby_boxes(boxes, mask.shape)


def merge_nearby_boxes(boxes, image_shape):
    height, width = image_shape[:2]
    expanded = []
    for x, y, w, h in boxes:
        pad_x = int(w * 0.25)
        pad_y = int(h * 0.45)
        x1 = max(0, x - pad_x)
        y1 = max(0, y - pad_y)
        x2 = min(width, x + w + pad_x)
        y2 = min(height, y + h + pad_y)
        expanded.append((x1, y1, x2, y2))

    changed = True
    while changed:
        changed = False
        merged = []
        used = [False] * len(expanded)
        for i, box_a in enumerate(expanded):
            if used[i]:
                continue

            ax1, ay1, ax2, ay2 = box_a
            used[i] = True
            for j in range(i + 1, len(expanded)):
                if used[j]:
                    continue

                bx1, by1, bx2, by2 = expanded[j]
                if boxes_overlap_or_touch((ax1, ay1, ax2, ay2), (bx1, by1, bx2, by2)):
                    ax1 = min(ax1, bx1)
                    ay1 = min(ay1, by1)
                    ax2 = max(ax2, bx2)
                    ay2 = max(ay2, by2)
                    used[j] = True
                    changed = True

            merged.append((ax1, ay1, ax2, ay2))
        expanded = merged

    result = []
    for x1, y1, x2, y2 in expanded:
        result.append((x1, y1, x2 - x1, y2 - y1))
    return result


def boxes_overlap_or_touch(box_a, box_b):
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    return ax1 <= bx2 and ax2 >= bx1 and ay1 <= by2 and ay2 >= by1


def extract_hog_features(image):
    resized = cv2.resize(image, INPUT_SIZE)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    return hog(
        gray,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        transform_sqrt=True,
    )


def count_white_stripes(mask_roi):
    contours = cv2.findContours(mask_roi.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = contours[0] if len(contours) == 2 else contours[1]

    stripe_count = 0
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < 80:
            continue

        x, y, w, h = cv2.boundingRect(contour)
        if max(w, h) < 12:
            continue

        stripe_count += 1
    return stripe_count


def classify_crop(model_bundle, crop):
    model = get_classifier(model_bundle)
    score_stats = get_score_stats(model_bundle)
    features = extract_hog_features(crop)
    prediction = int(model.predict([features])[0])
    score = float(model.decision_function([features])[0])
    confidence = confidence_from_score(score, score_stats)
    return prediction == 1, score, confidence


def detect_zebra(image, model):
    image = resize_keep_aspect(image)
    mask = build_white_marking_mask(image)
    boxes = find_candidate_boxes(mask)

    full_box = (0, 0, image.shape[1], image.shape[0])
    if full_box not in boxes:
        boxes.append(full_box)

    detections = []
    for x, y, w, h in boxes:
        crop = image[y:y + h, x:x + w]
        if crop.size == 0:
            continue

        mask_roi = mask[y:y + h, x:x + w]
        stripes = count_white_stripes(mask_roi)
        is_zebra, score, model_confidence = classify_crop(model, crop)
        if is_zebra and stripes >= 2:
            confidence = combined_confidence(model_confidence, stripes)
            detections.append(
                {
                    "box": (x, y, w, h),
                    "score": score,
                    "model_confidence": model_confidence,
                    "confidence": confidence,
                    "stripes": stripes,
                    "is_zebra": True,
                }
            )

    return image, mask, detections


def draw_detections(image, detections):
    output = image.copy()
    if not detections:
        cv2.putText(
            output,
            "NO CEBRA",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 0, 255),
            2,
        )
        return output

    for detection in detections:
        x, y, w, h = detection["box"]
        label = f"CEBRA {detection['confidence']:.0f}%"
        cv2.rectangle(output, (x, y), (x + w, y + h), (0, 220, 0), 2)
        cv2.putText(
            output,
            label,
            (max(8, x), max(25, y - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 220, 0),
            2,
        )
    return output


def process_image(args, model):
    image = cv2.imread(args.image)
    if image is None:
        raise FileNotFoundError(f"No se pudo leer la imagen: {args.image}")

    image, mask, detections = detect_zebra(image, model)
    output = draw_detections(image, detections)

    if detections:
        best = max(detections, key=lambda item: item["confidence"])
        x, y, w, h = best["box"]
        print(
            "CEBRA: si | "
            f"confianza={best['confidence']:.1f}% | "
            f"modelo={best['model_confidence']:.1f}% | "
            f"franjas={best['stripes']} | "
            f"score_raw={best['score']:.4f} | "
            f"recorte=({x},{y},{w},{h})"
        )
    else:
        print("CEBRA: no")

    if args.output:
        cv2.imwrite(args.output, output)
        print(f"Imagen anotada guardada en: {args.output}")

    if args.show:
        cv2.imshow("Mascara", mask)
        cv2.imshow("Detector de cebra", output)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def process_camera(args, model):
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError(f"No se pudo abrir la camara: {args.camera}")

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        image, mask, detections = detect_zebra(frame, model)
        output = draw_detections(image, detections)
        cv2.imshow("Mascara", mask)
        cv2.imshow("Detector de cebra", output)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


def parse_args():
    parser = argparse.ArgumentParser(
        description="Detecta si una imagen contiene un cruce cebra usando filtros + zebra.pkl."
    )
    parser.add_argument("image", nargs="?", help="Ruta de la imagen a analizar.")
    parser.add_argument("--output", "-o", help="Ruta donde guardar la imagen anotada.")
    parser.add_argument("--show", action="store_true", help="Muestra la mascara y el resultado.")
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="Indice de camara a usar. Por defecto usa la camara 0.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    model = load_model()
    if args.image is not None:
        process_image(args, model)
    else:
        process_camera(args, model)


if __name__ == "__main__":
    main()
