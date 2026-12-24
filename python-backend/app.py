import os
import time
os.environ["OPENCV_IO_MAX_IMAGE_PIXELS"] = "8000000"
import numpy as np
import cv2
import torch
import torchvision
from flask import Flask, request, jsonify

example = b""
if os.environ.get("DEMO_SAMPLE"):
    with open(os.environ["DEMO_SAMPLE"], "rb") as stream:
        example = stream.read(10 * 1024 * 1024 + 1)
    if not 0 < len(example) <= 10 * 1024 * 1024:
        raise ValueError("Invalid demo asset")

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 10 * 1024 * 1024

@app.errorhandler(413)
def too_large(_error):
    return jsonify(error="Image exceeds 10 MiB"), 413


print("Loading ResNet18 model...")
model = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
model.eval()
mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape((1, 3, 1, 1))
std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape((1, 3, 1, 1))

print("Warming up...")
dummy = torch.randn(1, 3, 224, 224)
with torch.no_grad():
    for _ in range(10):
        _ = model(dummy)
print("Model ready.")

@app.route('/api/inference', methods=['POST'])
def inference():
    img_data = request.get_data()
    if request.args.get("example") == "1":
        if img_data:
            return jsonify(error="Unexpected request body"), 400
        img_data = example
    if not img_data:
        return jsonify(error="Empty image"), 400
    if not img_data.startswith((b"\xff\xd8", b"\x89PNG\r\n\x1a\n")):
        return jsonify(error="Expected JPEG or PNG"), 400
    begin = time.perf_counter_ns()
    np_arr = np.frombuffer(img_data, np.uint8)
    try:
        img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    except cv2.error:
        img = None

    if img is None or img.shape[0] * img.shape[1] > 8_000_000:
        return jsonify({"error": "Invalid image"}), 400

    decoded = time.perf_counter_ns()
    resized = cv2.resize(img, (224, 224))
    resized = resized.astype(np.float32) / 255.0
    resized = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)

    blob = np.transpose(resized, (2, 0, 1))
    blob = np.expand_dims(blob, axis=0)

    blob -= mean
    blob /= std

    input_tensor = torch.from_numpy(blob)
    with torch.inference_mode():
        start = time.perf_counter_ns()
        output = model(input_tensor)
        end = time.perf_counter_ns()
    time_us = (end - start) // 1000

    output_np = output.numpy().flatten()
    if output_np.size != 1000 or not np.isfinite(output_np).all():
        return jsonify(error="Unexpected ResNet output"), 500
    top5_indices = np.argsort(-output_np, kind="stable")[:5].tolist()
    probabilities = torch.softmax(output.flatten(), dim=0)[top5_indices].tolist()
    top5_values = output_np[top5_indices].tolist()

    finished = time.perf_counter_ns()
    return jsonify({
        "timings_us": {
            "decode": (decoded - begin) // 1000,
            "preprocess": (start - decoded) // 1000,
            "model": time_us,
            "postprocess": (finished - end) // 1000,
        },
        "top5_indices": top5_indices,
        "top5_values": top5_values,
        "top5_probabilities": probabilities,
        "inference_time_us": time_us
    })

@app.route('/health', methods=['GET'])
def health():
    return jsonify(status="ok", model="ResNet18", runtime="PyTorch", classes=1000, profile=1)

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=8081, threaded=False)
