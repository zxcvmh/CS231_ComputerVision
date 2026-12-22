# NEU_CLS_Project — Đồ án CS231 (Nhóm 3 thành viên)

Pipeline chuẩn hóa cho bài toán **Phân loại Khuyết tật Bề mặt Thép (`NEU-CLS`)** với 3 phương pháp:
1. **Thành viên 1 (`pp1_lbp_knn`):** Spatial Uniform LBP (4×4) + KNN *(đã chạy kiểm chứng trên Local)*.
2. **Thành viên 2 (`pp2_custom_cnn`):** Custom 4-Block CNN (`1×200×200`, train from scratch).
3. **Thành viên 3 (`pp3_resnet18`):** ResNet-18 Pretrained (`3×224×224`, fine-tune 2 giai đoạn + Grad-CAM).

---

## Quy trình 4 bước cho cả nhóm

### Bước 1: Tạo Private Kaggle Dataset chung (làm 1 lần)
Nén toàn bộ ảnh `c:\CS231\NEU-CLS` (đặt trong thư mục con `NEU-CLS/`) cùng toàn bộ nội dung thư mục `kaggle_dataset/` (`classes.json`, `manifest.csv`, `splits.csv`, `shared_protocol_utils.py`) thành 1 file ZIP rồi tải lên Kaggle ở chế độ **Private Dataset**.

### Bước 2: 3 thành viên chạy 3 Notebooks trên Kaggle
- TV1 chạy `notebooks/01_tv1_lbp_knn.ipynb` (CPU).
- TV2 chạy `notebooks/02_tv2_custom_4block_cnn.ipynb` (GPU T4).
- TV3 chạy `notebooks/03_tv3_resnet18.ipynb` (GPU T4; nếu tắt Internet thì gắn thêm file weights ResNet-18 và gán `OFFLINE_WEIGHTS_PATH`).

Mỗi bạn tải thư mục kết quả (`/kaggle/working/results/pp*`) và hình ảnh (`/kaggle/working/results/figures/*`) về đặt vào đúng `c:\CS231\NEU_CLS_Project\results\`.

### Bước 3: Tổng hợp số liệu, đo tốc độ & cập nhật Slide tự động
```powershell
python c:\CS231\NEU_CLS_Project\scripts\benchmark_latency.py
python c:\CS231\NEU_CLS_Project\scripts\aggregate_results.py
Set-Location c:\CS231\NEU_CLS_Project\slides
xelatex -interaction=nonstopmode main.tex
xelatex -interaction=nonstopmode main.tex
```
Script `aggregate_results.py` sẽ tự động kiểm tra đủ 270 dòng tập Test, vẽ lại 3 biểu đồ so sánh và cập nhật `slides/generated_metrics.tex`.

### Bước 4: Chạy Web Demo khi bảo vệ
```powershell
python c:\CS231\NEU_CLS_Project\demo\app_demo.py
```
Mở trình duyệt tại `http://127.0.0.1:8000` (chạy bằng thư viện chuẩn Python, không cần cài thêm Streamlit/Gradio).
