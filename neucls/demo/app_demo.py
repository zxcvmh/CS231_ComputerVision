"""Zero-install Local Web Demo (http.server) for NEU-CLS 3-Method Comparison."""

import base64
from http.server import BaseHTTPRequestHandler, HTTPServer
import io
import json
from pathlib import Path
import sys
import time
from urllib.parse import parse_qs, urlparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn as nn
from torchvision import models, transforms

PROJECT_DIR = Path(r"C:\CS231\NEU_CLS_Project")
KAGGLE_DIR = PROJECT_DIR / "kaggle_dataset"
RAW_DATA_DIR = Path(r"C:\CS231\NEU-CLS")
RESULTS_DIR = PROJECT_DIR / "results"

sys.path.insert(0, str(KAGGLE_DIR))
from shared_protocol_utils import CLASS_CODES, CLASS_NAMES, compute_uniform_lbp_map, extract_spatial_lbp


def fig_to_b64(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def arr_to_b64(arr: np.ndarray, cmap="gray") -> str:
    fig, ax = plt.subplots(figsize=(2.6, 2.6))
    ax.imshow(arr, cmap=cmap)
    ax.axis("off")
    return fig_to_b64(fig)


class ModelRegistry:
    def __init__(self):
        self.knn = None
        self.cnn = None
        self.r18 = None
        self._load_models()

    def _load_models(self):
        knn_path = RESULTS_DIR / "pp1_lbp_knn" / "lbp_knn_model.npz"
        if knn_path.exists():
            d = np.load(knn_path, allow_pickle=False)
            self.knn = {
                "X_train": d["X_train"],
                "y_train": d["y_train"],
                "k": int(d["k"][0]),
                "metric": str(d["metric"][0]),
            }

        cnn_path = RESULTS_DIR / "pp2_custom_cnn" / "custom_cnn_best.pth"
        if cnn_path.exists():
            ckpt = torch.load(cnn_path, map_location="cpu", weights_only=True)
            class Custom4BlockCNN(nn.Module):
                def __init__(self, use_bn=True, dropout=0.4):
                    super().__init__()
                    def blk(ic, oc):
                        ls = [nn.Conv2d(ic, oc, 3, padding=1)]
                        if use_bn: ls.append(nn.BatchNorm2d(oc))
                        ls.extend([nn.ReLU(inplace=True), nn.MaxPool2d(2)])
                        return nn.Sequential(*ls)
                    self.block1, self.block2 = blk(1, 16), blk(16, 32)
                    self.block3, self.block4 = blk(32, 64), blk(64, 128)
                    self.pool = nn.AdaptiveAvgPool2d((4, 4))
                    self.classifier = nn.Sequential(
                        nn.Flatten(), nn.Dropout(dropout), nn.Linear(2048, 128),
                        nn.ReLU(inplace=True), nn.Dropout(dropout), nn.Linear(128, 6),
                    )
                def forward(self, x):
                    return self.classifier(self.pool(self.block4(self.block3(self.block2(self.block1(x))))))
            m = Custom4BlockCNN(use_bn=ckpt["use_bn"], dropout=ckpt["dropout"])
            m.load_state_dict(ckpt["state_dict"]); m.eval()
            self.cnn = {"model": m, "mean": ckpt["train_mean"], "std": ckpt["train_std"]}

        r18_path = RESULTS_DIR / "pp3_resnet18" / "resnet18_best.pth"
        if r18_path.exists():
            ckpt = torch.load(r18_path, map_location="cpu", weights_only=True)
            m = models.resnet18(weights=None)
            m.fc = nn.Linear(m.fc.in_features, 6)
            m.load_state_dict(ckpt["state_dict"]); m.eval()
            self.r18 = m

    def predict_all(self, img_bytes: bytes) -> dict:
        pil_gray = Image.open(io.BytesIO(img_bytes)).convert("L").resize((200, 200), Image.BILINEAR)
        arr = np.asarray(pil_gray, dtype=np.uint8)
        results = {"input_b64": arr_to_b64(arr, cmap="gray"), "models": []}

        # 1. PP1
        if self.knn is not None:
            t0 = time.perf_counter()
            lbp_map = compute_uniform_lbp_map(arr)
            q = extract_spatial_lbp(arr, grid=(4, 4))
            X_tr, y_tr, k, metric = self.knn["X_train"], self.knn["y_train"], self.knn["k"], self.knn["metric"]
            if metric == "manhattan":
                dists = np.abs(X_tr - q).sum(axis=1)
            elif metric == "chi2":
                dists = 0.5 * (((X_tr - q) ** 2) / (X_tr + q + 1e-8)).sum(axis=1)
            else:
                dists = np.linalg.norm(X_tr - q, axis=1)
            nn_idx = np.argpartition(dists, kth=k - 1)[:k]
            probs = (np.bincount(y_tr[nn_idx], minlength=6) / k).tolist()
            ms = (time.perf_counter() - t0) * 1000.0
            pred_id = int(np.argmax(probs))
            results["models"].append({
                "name": f"PP1: Spatial LBP + KNN (k={k}, {metric})",
                "pred": f"{CLASS_NAMES[CLASS_CODES[pred_id]]} ({CLASS_CODES[pred_id]})",
                "probs": probs,
                "ms": round(ms, 2),
                "viz_title": "Uniform LBP Map",
                "viz_b64": arr_to_b64(lbp_map, cmap="magma"),
            })

        # 2. PP2
        if self.cnn is not None:
            t0 = time.perf_counter()
            tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize([self.cnn["mean"]], [self.cnn["std"]])])
            ten = tf(pil_gray).unsqueeze(0)
            with torch.no_grad():
                f1 = self.cnn["model"].block1(ten).squeeze(0).numpy()
                probs = torch.softmax(self.cnn["model"](ten), dim=1).squeeze(0).tolist()
            ms = (time.perf_counter() - t0) * 1000.0
            pred_id = int(np.argmax(probs))
            results["models"].append({
                "name": "PP2: Custom 4-Block CNN",
                "pred": f"{CLASS_NAMES[CLASS_CODES[pred_id]]} ({CLASS_CODES[pred_id]})",
                "probs": probs,
                "ms": round(ms, 2),
                "viz_title": "Block 1 Feature Map (Ch.1)",
                "viz_b64": arr_to_b64(f1[0], cmap="viridis"),
            })

        # 3. PP3
        if self.r18 is not None:
            t0 = time.perf_counter()
            tf3 = transforms.Compose([
                transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BILINEAR),
                transforms.Grayscale(num_output_channels=3),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ])
            ten = tf3(pil_gray).unsqueeze(0)
            acts, grads = [], []
            h1 = self.r18.layer4.register_forward_hook(lambda m, i, o: acts.append(o.detach()))
            h2 = self.r18.layer4.register_full_backward_hook(lambda m, gi, go: grads.append(go[0].detach()))
            logits = self.r18(ten)
            probs = torch.softmax(logits, dim=1).squeeze(0).detach().tolist()
            pred_id = int(np.argmax(probs))
            self.r18.zero_grad()
            logits[0, pred_id].backward()
            h1.remove(); h2.remove()
            w = grads[0].mean(dim=(2, 3), keepdim=True)
            cam = torch.relu((w * acts[0]).sum(dim=1)).squeeze().numpy()
            cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
            cam_u8 = np.asarray(Image.fromarray((cam * 255).astype(np.uint8)).resize((200, 200), Image.BILINEAR)) / 255.0
            fig, ax = plt.subplots(figsize=(2.6, 2.6))
            ax.imshow(arr, cmap="gray"); ax.imshow(cam_u8, cmap="jet", alpha=0.45); ax.axis("off")
            viz_b64 = fig_to_b64(fig)
            ms = (time.perf_counter() - t0) * 1000.0
            results["models"].append({
                "name": "PP3: ResNet-18 Pretrained (Grad-CAM)",
                "pred": f"{CLASS_NAMES[CLASS_CODES[pred_id]]} ({CLASS_CODES[pred_id]})",
                "probs": probs,
                "ms": round(ms, 2),
                "viz_title": "Grad-CAM Overlay",
                "viz_b64": viz_b64,
            })

        return results


HTML_PAGE = """<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="utf-8"/>
<title>CS231 Demo — Phân loại Khuyết tật Bề mặt Thép (NEU-CLS)</title>
<style>
  body { font-family: Arial, sans-serif; background: #F1F5F9; color: #0F172A; margin: 0; padding: 24px; }
  .header { background: #1E293B; color: #fff; padding: 16px 24px; border-left: 6px solid #0F766E; margin-bottom: 20px; }
  .header h1 { margin: 0 0 4px 0; font-size: 20px; }
  .header p { margin: 0; font-size: 13px; color: #CBD5E1; }
  .controls { background: #fff; padding: 16px; border: 1px solid #CBD5E1; display: flex; gap: 12px; align-items: center; flex-wrap: wrap; margin-bottom: 20px; }
  .btn { background: #0F766E; color: #fff; border: none; padding: 8px 14px; cursor: pointer; font-weight: bold; }
  .btn:hover { background: #115E59; }
  .sample-btn { background: #334155; color: #fff; border: none; padding: 6px 10px; cursor: pointer; font-size: 12px; }
  .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 16px; }
  .card { background: #fff; border: 1px solid #CBD5E1; border-top: 4px solid #0F766E; padding: 14px; }
  .card h3 { margin: 0 0 8px 0; font-size: 15px; color: #1E293B; }
  .pred { font-size: 16px; font-weight: bold; color: #C2410C; margin-bottom: 8px; }
  .bar-row { display: flex; align-items: center; font-size: 12px; margin: 3px 0; }
  .bar-lbl { width: 34px; font-weight: bold; }
  .bar-bg { flex: 1; background: #E2E8F0; height: 10px; margin: 0 8px; }
  .bar-fill { background: #0F766E; height: 10px; }
  img.viz { max-width: 180px; border: 1px solid #CBD5E1; margin-top: 8px; }
</style>
</head>
<body>
  <div class="header">
    <h1>CS231 Demo — Phân loại Khuyết tật Bề mặt Thép (NEU-CLS)</h1>
    <p>So sánh trực tiếp: PP1 (Spatial LBP + KNN) | PP2 (Custom 4-Block CNN) | PP3 (ResNet-18 Pretrained)</p>
  </div>
  <div class="controls">
    <input type="file" id="fileInput" accept="image/*"/>
    <button class="btn" onclick="uploadFile()">Dự đoán ảnh tải lên</button>
    <span style="margin-left:12px;font-size:13px;font-weight:bold;">Hoặc chọn ảnh mẫu Test:</span>
    <button class="sample-btn" onclick="runSample('Cr')">Cr (Crazing)</button>
    <button class="sample-btn" onclick="runSample('In')">In (Inclusion)</button>
    <button class="sample-btn" onclick="runSample('Pa')">Pa (Patches)</button>
    <button class="sample-btn" onclick="runSample('PS')">PS (Pitted)</button>
    <button class="sample-btn" onclick="runSample('RS')">RS (Rolled-in)</button>
    <button class="sample-btn" onclick="runSample('Sc')">Sc (Scratches)</button>
  </div>
  <div id="output" class="grid"></div>
<script>
const CLASSES = ["Cr", "In", "Pa", "PS", "RS", "Sc"];
function render(data) {
  let html = `<div class="card"><h3>Ảnh đầu vào (200x200 Grayscale)</h3><img class="viz" src="data:image/png;base64,${data.input_b64}"/></div>`;
  for (const m of data.models) {
    let bars = m.probs.map((p, i) => `
      <div class="bar-row"><span class="bar-lbl">${CLASSES[i]}</span>
      <div class="bar-bg"><div class="bar-fill" style="width:${(p*100).toFixed(1)}%"></div></div>
      <span>${(p*100).toFixed(1)}%</span></div>`).join("");
    html += `<div class="card"><h3>${m.name}</h3><div class="pred">${m.pred} (${m.ms} ms)</div>${bars}
      <div style="margin-top:8px;font-size:12px;font-weight:bold;">${m.viz_title}</div>
      <img class="viz" src="data:image/png;base64,${m.viz_b64}"/></div>`;
  }
  document.getElementById("output").innerHTML = html;
}
async function uploadFile() {
  const f = document.getElementById("fileInput").files[0];
  if (!f) return;
  const buf = await f.arrayBuffer();
  const res = await fetch("/predict", { method: "POST", body: buf });
  render(await res.json());
}
async function runSample(code) {
  const res = await fetch("/sample?code=" + code);
  render(await res.json());
}
</script>
</body>
</html>
"""

REGISTRY = None
SAMPLE_MAP = {}


class DemoHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == "/":
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(HTML_PAGE.encode("utf-8"))
        elif parsed.path == "/sample":
            qs = parse_qs(parsed.query)
            code = qs.get("code", ["Cr"])[0]
            fpath = SAMPLE_MAP.get(code)
            if fpath is None:
                self.send_error(404, "Sample not found")
                return
            data = REGISTRY.predict_all(Path(fpath).read_bytes())
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(data).encode("utf-8"))
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path == "/predict":
            length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(length)
            data = REGISTRY.predict_all(body)
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(data).encode("utf-8"))
        else:
            self.send_error(404)

    def log_message(self, format, *args):
        pass


def main():
    global REGISTRY, SAMPLE_MAP
    REGISTRY = ModelRegistry()
    splits_df = pd.read_csv(KAGGLE_DIR / "splits.csv")
    for code in CLASS_CODES:
        fname = splits_df[(splits_df["split"] == "test") & (splits_df["class_code"] == code)].iloc[0]["filename"]
        SAMPLE_MAP[code] = str(RAW_DATA_DIR / fname)
    server = HTTPServer(("127.0.0.1", 8000), DemoHandler)
    print("CS231 Demo running at http://127.0.0.1:8000 (Ctrl+C to stop)")
    server.serve_forever()


if __name__ == "__main__":
    main()
