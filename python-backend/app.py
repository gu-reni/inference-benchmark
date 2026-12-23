import time
import numpy as np
import cv2
import torch
import torchvision
from flask import Flask, request, jsonify

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 10 * 1024 * 1024

@app.errorhandler(413)
def too_large(_error):
    return jsonify(error="Image exceeds 10 MiB"), 413


print("Loading ResNet18 model...")
model = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
model.eval()

print("Warming up...")
dummy = torch.randn(1, 3, 224, 224)
with torch.no_grad():
    for _ in range(10):
        _ = model(dummy)
print("Model ready.")

@app.route('/api/inference', methods=['POST'])
def inference():
    img_data = request.get_data()
    if not img_data:
        return jsonify(error="Empty image"), 400
    np_arr = np.frombuffer(img_data, np.uint8)
    try:
        img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    except cv2.error:
        img = None
    
    if img is None:
        return jsonify({"error": "Invalid image"}), 400
    
    resized = cv2.resize(img, (224, 224))
    resized = resized.astype(np.float32) / 255.0
    resized = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    
    blob = np.transpose(resized, (2, 0, 1))
    blob = np.expand_dims(blob, axis=0)
    
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape((1, 3, 1, 1))
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape((1, 3, 1, 1))
    blob = (blob - mean) / std
    
    input_tensor = torch.from_numpy(blob)
    start = time.perf_counter()
    with torch.no_grad():
        output = model(input_tensor)
    end = time.perf_counter()
    time_us = int((end - start) * 1_000_000)
    
    output_np = output.numpy().flatten()
    if output_np.size != 1000 or not np.isfinite(output_np).all():
        return jsonify(error="Unexpected ResNet output"), 500
    top5_indices = np.argsort(-output_np, kind="stable")[:5].tolist()
    probabilities = torch.softmax(output.flatten(), dim=0)[top5_indices].tolist()
    top5_values = output_np[top5_indices].tolist()
    
    return jsonify({
        "top5_indices": top5_indices,
        "top5_values": top5_values,
        "top5_probabilities": probabilities,
        "inference_time_us": time_us
    })

@app.route('/health', methods=['GET'])
def health():
    return jsonify(status="ok", model="ResNet18", runtime="PyTorch", classes=1000)

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=8081, threaded=False)