# Web Demo NEU-CLS (Streamlit)

Ứng dụng demo phân loại 1 ảnh khuyết tật bề mặt thép (NEU-CLS, 6 lớp: `Cr`, `In`, `Pa`, `PS`, `RS`, `Sc`; không có lớp không khuyết tật) với 3 phương pháp của nhóm chạy song song:

1. **LBP + SVM (TV1)**: Uniform `LBP₈,₁` (59 bins), lưới `2×2` (236 chiều), chuẩn hóa L1 + căn bậc 2 (Hellinger), SVM nhân RBF (`C=10, γ=24`).
2. **Custom 4-Block CNN (TV2)**: `Custom4BlockCNN` (`1×200×200`, 360.678 tham số), kèm Block 1 Feature Map và Grad-CAM (`block4`).
3. **GLCM + Sobel + Logistic Regression (TV3)**: GLCM đa khoảng cách/hướng (Contrast, Homogeneity, Energy, Correlation) + biên độ & histogram hướng cạnh Sobel `3×3` + Logistic Regression (Softmax).

## Chạy ứng dụng
```bash
pip install -r webapp/requirements.txt
streamlit run webapp/app.py
```

`torch` là tùy chọn (chỉ cần cho cột **Custom 4-Block CNN**): nếu chưa cài `torch` hoặc chưa có file trọng số, cột tương ứng sẽ hiển thị rõ nguyên nhân thay vì làm sập ứng dụng.

## Đường dẫn & định dạng file trọng số
- **TV1 — LBP + SVM**: `neucls/results/pp5_lbp_svm/lbp_svm_model.joblib` (hoặc `.pkl`).
  - Hỗ trợ trực tiếp một estimator/Pipeline `scikit-learn` hoặc dict `{"model": clf, "grid": (2, 2), "use_sqrt": True, "scaler": None}`.
  - Khi chưa có file này, app tự fit nhanh model tạm từ `neucls/results/pp1_lbp_knn/lbp_knn_model.npz` theo đúng cấu hình slide (`g=2, C=10, γ=24`) để chạy demo ngay.
- **TV2 — Custom 4-Block CNN**: `neucls/results/pp2_custom_cnn/custom_cnn_best.pth` (khớp kiến trúc `Custom4BlockCNN` trong `neucls/notebooks/cnn_4block_neu_cls.ipynb`).
- **TV3 — GLCM + Sobel + Logistic Regression**: `neucls/results/pp3_glcm_sobel_logreg/glcm_sobel_logreg.joblib` (hoặc `.pkl`).
  - Hỗ trợ trực tiếp một Pipeline/estimator `scikit-learn` hoặc dict `{"model": clf, "scaler": scaler, "glcm_levels": 16, "glcm_distances": (1, 2, 4), "glcm_angles": (0, 45, 90, 135), "sobel_bins": 18}`.
  - Khi chưa có file này, app vẫn hiển thị xem trước bản đồ biên độ cạnh Sobel `|∇I|`, histogram hướng cạnh và 4 chỉ số GLCM trên ảnh đầu vào.

## Luồng hoạt động (Demo)
1. **Đầu vào**: tải ảnh trực tiếp (`png/jpg/jpeg/bmp`) hoặc chọn ảnh mẫu từ tập Test (`data/neu-cls/NEU-CLS` theo `neucls/kaggle_dataset/splits.csv`, có đối chiếu nhãn thực tế).
2. **Tiền xử lý**: chuyển grayscale `uint8` và resize bilinear về `200×200` nếu ảnh khác kích thước.
3. **Dự đoán song song**: mỗi phương pháp trong `METHODS` trả về nhãn dự đoán, xác suất 6 lớp, thời gian suy luận (`ms`) và trực quan hóa đặc trưng tương ứng.
