"""
Flask Web Application for Handwritten Math Expression Recognition
Uses SymbolNetV2 CNN model to predict symbols, assemble equations, and compute derivatives.
"""

import os
import re
import uuid
import shutil
from collections import defaultdict

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms
from flask import Flask, render_template, request, jsonify

# ============================================================
#  MODEL ARCHITECTURE — SymbolNetV2 (from model.ipynb)
# ============================================================

class SEBlock(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)


class SymbolNetV2(nn.Module):
    def __init__(self, num_classes=13):
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.MaxPool2d(2), nn.Dropout2d(0.25),
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.MaxPool2d(2), nn.Dropout2d(0.25),
        )
        self.block3 = nn.Sequential(
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.MaxPool2d(2), nn.Dropout2d(0.25),
        )
        self.block4 = nn.Sequential(
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            SEBlock(256, reduction=8),
            nn.MaxPool2d(2), nn.Dropout2d(0.25),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512, 256), nn.BatchNorm1d(256), nn.ReLU(inplace=True), nn.Dropout(0.5),
            nn.Linear(256, 128), nn.ReLU(inplace=True), nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x1 = nn.AdaptiveAvgPool2d(1)(x)
        x2 = nn.AdaptiveMaxPool2d(1)(x)
        x = torch.cat((x1, x2), dim=1)
        return self.classifier(x)


# ============================================================
#  LOAD MODEL
# ============================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "best.pth")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = SymbolNetV2(num_classes=13)
checkpoint = torch.load(MODEL_PATH, map_location=device, weights_only=False)
model.load_state_dict(checkpoint["model_state"])
model.to(device)
model.eval()

idx_to_class = checkpoint["idx_to_class"]
print(f"[INFO] Model loaded on {device}. Classes: {idx_to_class}")


# ============================================================
#  IMAGE TRANSFORMS (matching training)
# ============================================================


transform = transforms.Compose([
    transforms.Grayscale(),
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5])
])


# ============================================================
#  SEGMENTATION HELPERS (from model.ipynb)
# ============================================================

def preprocess_symbol(crop_binary, cnn_size=128, padding=4,
                      thin=True, is_minus=False):
    crop = 255 - crop_binary
    _, crop = cv2.threshold(crop, 127, 255, cv2.THRESH_BINARY)

    coords = cv2.findNonZero(255 - crop)
    if coords is None:
        return np.ones((cnn_size, cnn_size), dtype=np.uint8) * 255

    rx, ry, rw, rh = cv2.boundingRect(coords)
    x1 = max(rx - padding, 0);  y1 = max(ry - padding, 0)
    x2 = min(rx + rw + padding, crop.shape[1])
    y2 = min(ry + rh + padding, crop.shape[0])
    crop = crop[y1:y2, x1:x2]

    # Skip thinning for minus — its stroke is already 2-4 px thin
    if thin and not is_minus:
        sym = 255 - crop
        k   = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
        sym = cv2.erode(sym, k, iterations=1)
        crop = 255 - sym

    h_c, w_c = crop.shape
    if h_c == 0 or w_c == 0:
        return np.ones((cnn_size, cnn_size), dtype=np.uint8) * 255

    target  = int(cnn_size * 0.80)
    scale   = min(target / w_c, target / h_c)
    new_w   = max(int(w_c * scale), 1)
    new_h   = max(int(h_c * scale), 1)
    resized = cv2.resize(crop, (new_w, new_h), interpolation=cv2.INTER_AREA)
    _, resized = cv2.threshold(resized, 127, 255, cv2.THRESH_BINARY)

    inv = 255 - resized
    M   = cv2.moments(inv)
    cx  = int(M["m10"] / M["m00"]) if M["m00"] > 0 else new_w // 2
    cy  = int(M["m01"] / M["m00"]) if M["m00"] > 0 else new_h // 2

    canvas = np.ones((cnn_size, cnn_size), dtype=np.uint8) * 255
    x_off  = cnn_size // 2 - cx
    y_off  = cnn_size // 2 - cy

    sx1 = max(0, -x_off);  sy1 = max(0, -y_off)
    sx2 = min(new_w, cnn_size - x_off)
    sy2 = min(new_h, cnn_size - y_off)
    dx1 = max(0, x_off);   dy1 = max(0, y_off)
    dx2 = dx1 + (sx2 - sx1)
    dy2 = dy1 + (sy2 - sy1)

    if dx2 > dx1 and dy2 > dy1:
        canvas[dy1:dy2, dx1:dx2] = resized[sy1:sy2, sx1:sx2]

    return canvas


def is_minus_sign(w, h, area, med_h):
    if h == 0:
        return False
    return (
        w / h    > 2.5   and
        h        < med_h * 0.45 and
        w        > med_h * 0.40 and
        area     > 20
    )


def is_plus_sign(w, h, area, med_h):
    if h == 0:
        return False
    aspect = w / h
    return (
        0.6 < aspect < 1.6   and
        h > med_h * 0.35     and
        area > 40
    )


def bbox_iou(a, b):
    ix1 = max(a["x"], b["x"]);  iy1 = max(a["y"], b["y"])
    ix2 = min(a["x"]+a["w"], b["x"]+b["w"])
    iy2 = min(a["y"]+a["h"], b["y"]+b["h"])
    inter = max(0, ix2-ix1) * max(0, iy2-iy1)
    union = a["w"]*a["h"] + b["w"]*b["h"] - inter
    return inter / union if union > 0 else 0.0

def remove_overlapping(syms, iou_thresh=0.35):
    syms = sorted(syms, key=lambda s: s["w"]*s["h"], reverse=True)
    keep = []
    for s in syms:
        if not any(bbox_iou(s, k) > iou_thresh for k in keep):
            keep.append(s)
    return keep


def segment_image(image_path):
    """Segment a math expression image into individual symbol images."""
    cnn_size   = 128
    padding    = 4
    thin       = True
    TARGET_DIM = 800

    MIN_AREA   = 30
    MIN_WIDTH  = 6
    MIN_HEIGHT = 2

    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return []

    h0, w0  = img.shape
    sf      = TARGET_DIM / max(h0, w0)
    IMG_W   = int(w0 * sf)
    IMG_H   = int(h0 * sf)
    img     = cv2.resize(img, (IMG_W, IMG_H))

    blur   = cv2.GaussianBlur(img, (5, 5), 0)
    binary = cv2.adaptiveThreshold(
        blur, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        21, 10
    )

    nk     = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, nk)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        binary, connectivity=8
    )

    raw = []
    for i in range(1, num_labels):
        x, y, w, h, area = (int(v) for v in stats[i])
        if area < MIN_AREA or w < MIN_WIDTH or h < MIN_HEIGHT:
            continue
        raw.append({"x": x, "y": y, "w": w, "h": h, "area": area})

    if not raw:
        return []

    med_h   = float(np.median([s["h"] for s in raw]))
    symbols = []

    for s in raw:
        x, y, w, h, area = s["x"], s["y"], s["w"], s["h"], s["area"]

        if is_minus_sign(w, h, area, med_h):
            symbols.append({"x": x, "y": y, "w": w, "h": h,
                            "is_minus": True, "is_plus": False})
            continue

        if h < med_h * 0.25:
            continue

        if is_plus_sign(w, h, area, med_h):
            symbols.append({"x": x, "y": y, "w": w, "h": h,
                            "is_minus": False, "is_plus": True})
            continue

        symbols.append({"x": x, "y": y, "w": w, "h": h,
                        "is_minus": False, "is_plus": False})

    symbols = remove_overlapping(symbols, iou_thresh=0.35)
    symbols = sorted(symbols, key=lambda s: s["x"])

    processed_images = []

    for s in symbols:
        x, y, w, h = s["x"], s["y"], s["w"], s["h"]

        x1 = max(x - padding, 0);  y1 = max(y - padding, 0)
        x2 = min(x + w + padding, IMG_W)
        y2 = min(y + h + padding, IMG_H)
        crop = binary[y1:y2, x1:x2]

        if crop.size == 0:
            continue

        if s["is_minus"]:
            canvas = np.ones((cnn_size, cnn_size), dtype=np.uint8) * 255
            bar_h  = max(4, cnn_size // 16)
            bar_w  = int(cnn_size * 0.55)
            cy_    = cnn_size // 2
            cx_    = cnn_size // 2
            y1_    = cy_ - bar_h // 2
            y2_    = cy_ + bar_h // 2
            x1_    = cx_ - bar_w // 2
            x2_    = cx_ + bar_w // 2
            canvas[y1_:y2_, x1_:x2_] = 0
        else:
            canvas = preprocess_symbol(
                crop, cnn_size=cnn_size, padding=padding,
                thin=thin, is_minus=False
            )

        processed_images.append(canvas)

    return processed_images


# ============================================================
#  PREDICTION
# ============================================================

def predict_symbols(processed_images):
    """Predict each symbol from its preprocessed image."""
    results = []
    equation = ""

    for img_array in processed_images:
        pil_img = Image.fromarray(img_array)
        img_tensor = transform(pil_img).unsqueeze(0).to(device)

        with torch.no_grad():
            output = model(img_tensor)
            probs = torch.softmax(output, dim=1)
            conf, pred = torch.max(probs, 1)

        symbol = idx_to_class[pred.item()]
        confidence = conf.item()
        equation += symbol
        results.append({"symbol": symbol, "confidence": round(confidence, 4)})

    return equation, results


# ============================================================
#  DERIVATIVE ENGINE (from model.ipynb)
# ============================================================

def clean_equation(expr):
    expr = expr.replace(" ", "")
    expr = re.sub(r'x(\d)', r'x^\1', expr)
    expr = expr.replace("xx", "x^2")
    expr = expr.replace("--", "+")
    expr = expr.replace("+-", "-")
    return expr


def parse_expression(expr):
    expr = expr.replace("-", "+-")
    terms = expr.split("+")
    return [t for t in terms if t != ""]


def derivative_term(term):
    if 'x' not in term:
        return (0, 0)

    match = re.fullmatch(r"(-?\d*)x\^(\d+)", term)
    if match:
        a = match.group(1)
        n = int(match.group(2))
        if a in ("", "+"):
            a = 1
        elif a == "-":
            a = -1
        else:
            a = int(a)
        return (a * n, n - 1)

    match = re.fullmatch(r"(-?\d*)x", term)
    if match:
        a = match.group(1)
        if a in ("", "+"):
            a = 1
        elif a == "-":
            a = -1
        else:
            a = int(a)
        return (a, 0)

    match = re.fullmatch(r"x\^(\d+)", term)
    if match:
        n = int(match.group(1))
        return (n, n - 1)

    if term == "x":
        return (1, 0)

    return (0, 0)


def combine_terms(terms):
    combined = defaultdict(int)
    for coeff, power in terms:
        combined[power] += coeff
    return combined


def build_expression(combined):
    result = []
    for power in sorted(combined.keys(), reverse=True):
        coeff = combined[power]
        if coeff == 0:
            continue
        if power == 0:
            term = f"{coeff}"
        elif power == 1:
            term = f"{coeff}x"
        else:
            term = f"{coeff}x^{power}"
        result.append(term)

    expr = "+".join(result)
    expr = expr.replace("+-", "-")
    return expr if expr else "0"


def compute_derivative(expr):
    expr = clean_equation(expr)
    terms = parse_expression(expr)
    derived_terms = [derivative_term(t) for t in terms]
    combined = combine_terms(derived_terms)
    final_expr = build_expression(combined)
    return expr, final_expr


# ============================================================
#  FLASK APP
# ============================================================
app = Flask(__name__)
UPLOAD_FOLDER = os.environ.get("UPLOAD_FOLDER", "/tmp/uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    file = request.files["image"]
    if file.filename == "":
        return jsonify({"error": "No file selected"}), 400

    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in (".png", ".jpg", ".jpeg", ".bmp"):
        return jsonify({"error": "Unsupported image format. Use PNG, JPG, or BMP."}), 400

    filename = f"{uuid.uuid4().hex}{ext}"
    filepath = os.path.join(UPLOAD_FOLDER, filename)
    file.save(filepath)

    try:
        processed_images = segment_image(filepath)
        if not processed_images:
            return jsonify({"error": "No symbols detected in the image. Please try a clearer image."}), 400

        equation, symbol_details = predict_symbols(processed_images)
        cleaned_eq, derivative_result = compute_derivative(equation)

        return jsonify({
            "predicted_equation": equation,
            "cleaned_equation": cleaned_eq,
            "derivative": derivative_result if derivative_result else "0",
            "symbols": symbol_details,
            "num_symbols": len(symbol_details)
        })

    except Exception as e:
        return jsonify({"error": f"Processing error: {str(e)}"}), 500

    finally:
        if os.path.exists(filepath):
            os.remove(filepath)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    debug_mode = os.environ.get("FLASK_DEBUG", "false").lower() == "true"
    app.run(debug=debug_mode, host="0.0.0.0", port=port)
