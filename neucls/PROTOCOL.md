# Giao thức Đóng băng Chung — NEU-CLS (CS231)

Tài liệu này tóm tắt các quy ước bắt buộc để cả 3 thành viên chạy độc lập trên Kaggle nhưng vẫn so sánh công bằng và tái lập được.

## 1. Dữ liệu & Chia tập (`splits.csv`)
- **Nguồn:** `NEU-CLS` (1.800 ảnh `.bmp` mức xám `200×200`, `uint8`, 6 lớp × 300 ảnh/lớp).
- **Nhãn cố định (`classes.json`):** `Cr=0`, `In=1`, `Pa=2`, `PS=3`, `RS=4`, `Sc=5`.
- **Phát hiện ảnh trùng:** `Pa_101.bmp` và `Pa_105.bmp` trùng nhau 100% SHA-256 (`6833002b8b742894...`). Cả hai được gom vào tập `train` trước khi chia để chặn rò rỉ dữ liệu sang `val`/`test`.
- **Tỉ lệ chia (`seed=42`):**
  - `train`: 1.260 ảnh (210/lớp) — có sẵn cột lồng nhau `train_50` (630 ảnh) và `train_25` (312 ảnh).
  - `val`: 270 ảnh (45/lớp) — dùng để tune tham số và chọn checkpoint tốt nhất.
  - `test`: 270 ảnh (45/lớp) — **khóa cứng**, chỉ chấm đúng 1 lần cuối.

## 2. Biến đổi đầu vào riêng từng phương pháp
- **Đọc ảnh chuẩn (`shared_protocol_utils.load_gray_uint8`):** `PIL.Image.open(p).convert("L")`, kiểm tra `shape == (200, 200)`, `dtype == uint8`.
- **TV1 (LBP + KNN):** Giữ nguyên `200×200` `uint8`, trích Uniform LBP (8 láng giềng, R=1, 59 bins).
- **TV2 (Custom 4-Block CNN):** Giữ `1×200×200`, chuẩn hóa bằng `mean/std` tính **chỉ trên tập `train`**.
- **TV3 (ResNet-18):** Resize PIL bilinear `224×224`, nhân 3 kênh xám, chuẩn hóa theo `mean/std` của ImageNet.

## 3. Tiêu chí chọn mô hình & Định dạng đầu ra
- **Tiêu chí chọn cấu hình / checkpoint trên Val:** `Val Macro-F1` cao nhất (nếu hòa xét `Val Loss` thấp hơn).
- **Độ đo báo cáo:** `Accuracy` kèm `(Số ảnh đúng / 270)`, `Macro-F1`, `Per-class P/R/F1`, `Confusion Matrix 6×6`, `Tốc độ CPU (ms/ảnh)`, `Dung lượng (MB)`.
- **File đầu ra bắt buộc:** `preds_val.csv` và `preds_test.csv` gồm các cột `filename,y_true,y_pred,prob_0..prob_5`.
