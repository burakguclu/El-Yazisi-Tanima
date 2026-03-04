import io
import base64
import torch
import torch.nn as nn
import numpy as np
from flask import Flask, request, jsonify, send_from_directory
from PIL import Image
import torchvision.transforms as transforms


# ─── Model Tanımları ──────────────────────────────────────────

class MNISTNet(nn.Module):
    """Rakam tanıma modeli (0-9)"""
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 7 * 7, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 10),
        )

    def forward(self, x):
        return self.fc(self.conv(x))


EMNIST_LABELS = list("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabdefghnqrt")
NUM_CLASSES = len(EMNIST_LABELS)


class EMNISTNet(nn.Module):
    """Harf + rakam tanıma modeli (47 sınıf)"""
    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.1),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.Conv2d(128, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.2),
        )
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 7 * 7, 512),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.fc(self.conv(x))


# ─── Flask App ────────────────────────────────────────────────

app = Flask(__name__, static_folder="static")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Rakam modeli
digit_model = MNISTNet().to(device)
digit_model.load_state_dict(
    torch.load("mnist_model.pth", map_location=device, weights_only=True)
)
digit_model.eval()

# Harf modeli
letter_model = EMNISTNet(NUM_CLASSES).to(device)
try:
    letter_model.load_state_dict(
        torch.load("emnist_model.pth", map_location=device, weights_only=True)
    )
    letter_model.eval()
    letter_model_ready = True
    print("EMNIST modeli yüklendi.")
except FileNotFoundError:
    letter_model_ready = False
    print("UYARI: emnist_model.pth bulunamadı. Harf tanıma devre dışı.")
    print("Eğitmek için: python train_emnist.py")

# Ön-işleme
digit_transform = transforms.Compose([
    transforms.Resize((28, 28)),
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,)),
])

letter_transform = transforms.Compose([
    transforms.Resize((28, 28)),
    transforms.ToTensor(),
    transforms.Normalize((0.1751,), (0.3332,)),
])


def decode_base64_image(image_data):
    """Base64 string → numpy array (ters çevrilmiş: beyaz yazı, siyah zemin)"""
    if "," in image_data:
        image_data = image_data.split(",")[1]
    image_bytes = base64.b64decode(image_data)
    image = Image.open(io.BytesIO(image_bytes)).convert("L")
    img_array = 255 - np.array(image)
    return img_array


def predict_single_char(img_array, mode="digit"):
    """Tek bir karakter görselini tahmin et."""
    image = Image.fromarray(img_array)

    if mode == "digit":
        tensor = digit_transform(image).unsqueeze(0).to(device)
        with torch.no_grad():
            output = digit_model(tensor)
            probs = torch.softmax(output, dim=1)[0]
            pred = probs.argmax().item()
            conf = probs[pred].item()
        return {
            "char": str(pred),
            "confidence": round(conf * 100, 2),
            "probabilities": [round(p.item() * 100, 2) for p in probs],
            "labels": [str(i) for i in range(10)],
        }
    else:
        tensor = letter_transform(image).unsqueeze(0).to(device)
        with torch.no_grad():
            output = letter_model(tensor)
            probs = torch.softmax(output, dim=1)[0]
            pred = probs.argmax().item()
            conf = probs[pred].item()
        top10 = torch.topk(probs, 10)
        return {
            "char": EMNIST_LABELS[pred],
            "confidence": round(conf * 100, 2),
            "top_predictions": [
                {"label": EMNIST_LABELS[idx], "prob": round(probs[idx].item() * 100, 2)}
                for idx in top10.indices.tolist()
            ],
        }


def segment_characters(img_array, min_char_width=5, gap_threshold=3):
    """Görüntüden karakterleri dikey projeksiyon ile ayır."""
    binary = (img_array > 40).astype(np.uint8)

    row_proj = binary.sum(axis=1)
    rows_with_ink = np.where(row_proj > 0)[0]
    if len(rows_with_ink) == 0:
        return [], []

    row_top = max(0, rows_with_ink[0] - 2)
    row_bot = min(img_array.shape[0], rows_with_ink[-1] + 3)

    col_proj = binary[row_top:row_bot].sum(axis=0)

    in_char = False
    segments = []
    start = 0

    for col in range(len(col_proj)):
        if col_proj[col] > 0 and not in_char:
            in_char = True
            start = col
        elif col_proj[col] == 0 and in_char:
            in_char = False
            if col - start >= min_char_width:
                segments.append((start, col))

    if in_char and len(col_proj) - start >= min_char_width:
        segments.append((start, len(col_proj)))

    merged = []
    for seg in segments:
        if merged and seg[0] - merged[-1][1] < gap_threshold:
            merged[-1] = (merged[-1][0], seg[1])
        else:
            merged.append(seg)

    chars = []
    boxes = []
    for left, right in merged:
        char_img = img_array[row_top:row_bot, left:right]
        h, w = char_img.shape
        size = max(h, w)
        pad = int(size * 0.3)
        square = np.zeros((size + 2 * pad, size + 2 * pad), dtype=np.uint8)
        y_off = (size + 2 * pad - h) // 2
        x_off = (size + 2 * pad - w) // 2
        square[y_off:y_off + h, x_off:x_off + w] = char_img
        chars.append(square)
        boxes.append({"left": int(left), "right": int(right),
                       "top": int(row_top), "bottom": int(row_bot)})

    return chars, boxes


# ─── Endpoint'ler ─────────────────────────────────────────────

@app.route("/")
def index():
    return send_from_directory("static", "index.html")


@app.route("/status")
def status():
    return jsonify({"digit_model": True, "letter_model": letter_model_ready})


@app.route("/predict", methods=["POST"])
def predict():
    """Tek karakter (rakam) tahmin et."""
    data = request.json
    img_array = decode_base64_image(data["image"])
    result = predict_single_char(img_array, mode="digit")
    return jsonify({
        "prediction": int(result["char"]),
        "confidence": result["confidence"],
        "probabilities": result["probabilities"],
    })


@app.route("/predict_char", methods=["POST"])
def predict_char():
    """Tek karakter (harf veya rakam) tahmin et."""
    if not letter_model_ready:
        return jsonify({"error": "Harf modeli yüklenmedi. train_emnist.py çalıştırın."}), 503
    data = request.json
    img_array = decode_base64_image(data["image"])
    result = predict_single_char(img_array, mode="letter")
    return jsonify(result)


@app.route("/predict_text", methods=["POST"])
def predict_text():
    """Canvas'tan kelime/cümle tahmini — otomatik karakter segmentasyonu."""
    if not letter_model_ready:
        return jsonify({"error": "Harf modeli yüklenmedi. train_emnist.py çalıştırın."}), 503

    data = request.json
    img_array = decode_base64_image(data["image"])
    chars, boxes = segment_characters(img_array)

    if not chars:
        return jsonify({"text": "", "characters": [], "error": "Karakter bulunamadı."})

    results = []
    text = ""
    avg_width = np.mean([b["right"] - b["left"] for b in boxes]) if boxes else 30

    for i, (char_img, box) in enumerate(zip(chars, boxes)):
        if i > 0:
            gap = box["left"] - boxes[i - 1]["right"]
            if gap > avg_width * 0.8:
                text += " "

        pred = predict_single_char(char_img, mode="letter")
        text += pred["char"]
        results.append({
            "char": pred["char"],
            "confidence": pred["confidence"],
            "box": box,
            "top_predictions": pred.get("top_predictions", []),
        })

    return jsonify({"text": text, "characters": results})


if __name__ == "__main__":
    print(f"Cihaz: {device}")
    print(f"Sunucu başlatılıyor: http://localhost:5000")
    app.run(debug=True, port=5000)
