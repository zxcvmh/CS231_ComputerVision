# CS231 — Phân loại khuyết tật bề mặt thép cán nóng (`NEU-CLS`)

Đồ án môn **Nhập môn Thị giác Máy tính (CS231 — UIT)** so sánh 3 hướng tiếp cận trên cùng bộ dữ liệu **`NEU-CLS`** (`1.800` ảnh xám `200×200`, 6 lớp: `Cr, In, Pa, PS, RS, Sc`, mỗi lớp `300` ảnh).

---

## Cấu trúc thư mục

```text
CS231_ComputerVision/
├── README.md                              # Tài liệu tổng quan, kết quả & quy ước chung của nhóm
├── data/                                  # 1 bản duy nhất dữ liệu dùng chung
│   ├── NEU-CLS/                           # 1.800 ảnh xám .bmp (200x200)
│   ├── splits.csv                         # Tập chia cố định 70/15/15 (1.260 / 270 / 270) + train_25/train_50
│   ├── classes.json                       # Ánh xạ nhãn cố định Cr=0 .. Sc=5
│   └── manifest.csv                       # SHA-256 kiểm chứng toàn bộ 1.800 ảnh gốc
├── notebooks/                             # 3 notebook thực nghiệm chính thức trên Kaggle
│   ├── pp1_lbp_svm.ipynb                  # PP1: Uniform LBP (lưới 2x2) + SVM (RBF)
│   ├── pp2_custom_cnn.ipynb               # PP2: Custom 4-Block CNN (huấn luyện từ đầu)
│   └── pp3_glcm_sobel_logreg.ipynb        # PP3: GLCM (48d) + Global Sobel (12d) + Logistic Regression
├── src/                                   # Mã nguồn Python dùng chung (đọc dữ liệu, đánh giá, đối chứng)
│   ├── protocol_utils.py                  # Đọc ảnh chuẩn uint8, LBP LUT 59 bins, metrics cơ bản
│   ├── eval_utils.py                      # Wilson 95% CI, Exact McNemar, Robustness 12 mức
│   ├── make_splits.py                     # Tạo splits.csv chống rò rỉ ảnh trùng SHA-256 & ảnh EDA
│   └── compare_methods.py                 # Tổng hợp bảng kết quả 3 phương pháp & McNemar (+ Holm)
├── results/                               # Toàn bộ kết quả chạy chính thức của 3 phương pháp
│   ├── summary_table.csv                  # Bảng tổng hợp Accuracy, Macro-F1, Wilson CI, CPU latency
│   ├── pairwise_mcnemar.csv               # Kiểm định Exact McNemar từng cặp (hiệu chỉnh Holm)
│   ├── eda/                               # 4 hình khám phá dữ liệu chung (NEU-CLS)
│   ├── pp1_lbp_svm/                       # Kết quả, mô hình .npz và figures/ của PP1
│   ├── pp2_custom_cnn/                    # Kết quả, checkpoint .pth và figures/ của PP2
│   └── pp3_glcm_sobel_logreg/             # Kết quả, mô hình .npz và figures/ của PP3
├── webapp/                                # Web Demo Streamlit chạy song song cả 3 phương pháp
│   ├── app.py
│   ├── README.md
│   └── requirements.txt
├── slides/                                # Thư mục slide LaTeX của nhóm
└── tests/
    └── test_eval_utils.py                 # Kiểm thử đơn vị cho bộ hàm đánh giá dùng chung
```

---

## Tổng hợp kết quả chính thức (`Test`, `n = 270`)

| Phương pháp | Đúng / Tổng | Accuracy (95% Wilson CI) | Test Macro-F1 | Số tham số / Dung lượng |
| :--- | :---: | :---: | :---: | :--- |
| **PP1: LBP + SVM** (`pp1_lbp_svm`) | `254/270` | `94.07%` `[90.59%, 96.32%]` | `93.99%` | `297.360` / `1.145 MB` |
| **PP2: Custom 4-Block CNN** (`pp2_custom_cnn`) | `269/270` | `99.63%` `[97.93%, 99.93%]` | `99.63%` | `360.678` / `1.388 MB` |
| **PP3: GLCM + Sobel + LogReg** (`pp3_glcm_sobel_logreg`) | `267/270` | `98.89%` `[96.78%, 99.62%]` | `98.89%` | `366` / `0.006 MB` (`6.4 KB`) |

### Kiểm định cặp đôi (`Exact McNemar`, hiệu chỉnh `Holm`)
- `PP2 (CNN)` vs `PP3 (GLCM+Sobel+LogReg)`: `p_holm = 0.6250` *(chênh lệch `2` ảnh không có ý nghĩa thống kê với `n=270`)*.
- `PP3 (GLCM+Sobel+LogReg)` vs `PP1 (LBP+SVM)`: `p_holm = 0.0047` *(vượt trội có ý nghĩa thống kê)*.
- `PP2 (CNN)` vs `PP1 (LBP+SVM)`: `p_holm = 0.0008` *(vượt trội có ý nghĩa thống kê)*.

---

## Quy ước thực nghiệm chung (Protocol đóng băng)

Để đảm bảo so sánh công bằng và tái lập giữa cả 3 thành viên:

1. **Dữ liệu & nhãn cố định (`data/splits.csv`, `data/classes.json`):**
   - Nhãn cố định theo thứ tự alphabet: `Cr=0`, `In=1`, `Pa=2`, `PS=3`, `RS=4`, `Sc=5`.
   - Đọc ảnh bằng `PIL.Image.open(p).convert("L")` $\to$ `uint8 (200, 200)`.
   - Cặp ảnh trùng tuyệt đối theo SHA-256 (`Pa_101.bmp`, `Pa_105.bmp`) được khóa vào `train` trước khi chia.
   - Tỷ lệ chia `70 / 15 / 15` (`seed=42`): `train=1.260` (`210/lớp`), `val=270` (`45/lớp`), `test=270` (`45/lớp`), kèm tập con lồng nhau `train_25` (`312` ảnh) $\subset$ `train_50` (`630` ảnh).
2. **Kỷ luật đánh giá:**
   - Mọi chuẩn hóa thống kê (Z-score, mean/std), chọn siêu tham số và chọn checkpoint **chỉ thực hiện trên `train` / `val`** theo tiêu chí **`Val Macro-F1`** cao nhất.
   - Tập `test` khóa cứng, chỉ chấm **đúng 1 lần** với cấu hình đã chốt; định dạng chuẩn đầu ra gồm `preds_val.csv` và `preds_test.csv` (`filename,y_true,y_pred,prob_0..prob_5`).
3. **Đánh giá bổ sung bắt buộc:**
   - **Wilson 95% CI** cho Accuracy + **Exact McNemar (+ Holm)** khi so cặp mô hình (`src/compare_methods.py`).
   - **Robustness 12 mức nhiễu cố định (`seed = 42 + index`):** `blur (1, 2, 3)`, `noise (5, 10, 20)`, `brightness (-40, -20, 20, 40)`, `contrast (0.5, 0.75)` áp trực tiếp lên ảnh `uint8 (200, 200)` trước khi trích đặc trưng / tiền xử lý.
   - **Low-Data:** đối chứng trên `25%` (`312`), `50%` (`630`), `100%` (`1.260`) ảnh `train`.

---

## Hướng dẫn chạy

```bash
# 1. Đối chứng cả 3 phương pháp & cập nhật summary_table.csv + pairwise_mcnemar.csv
python src/compare_methods.py

# 2. Chạy kiểm thử đơn vị cho bộ công cụ đánh giá
python tests/test_eval_utils.py

# 3. Chạy Web Demo Streamlit so sánh song song 3 phương pháp
pip install -r webapp/requirements.txt
streamlit run webapp/app.py
```
