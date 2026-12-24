# Web Demo NEU-CLS (Streamlit)

Ứng dụng demo phân loại 1 ảnh khuyết tật bề mặt thép (`NEU-CLS`, 6 lớp: `Cr`, `In`, `Pa`, `PS`, `RS`, `Sc`) với 3 phương pháp chạy song song:

1. **PP1 — LBP + SVM**: Uniform `LBP₈,₁` (59 bins), lưới `2×2` (236 chiều, chuẩn hóa L1 từng ô), SVM nhân RBF (`C=10, γ≈23.52`).
2. **PP2 — Custom 4-Block CNN**: `Custom4BlockCNN` (`1×200×200`, 360.678 tham số), kèm Block 1 Feature Map và Grad-CAM (`block4`).
3. **PP3 — GLCM + Sobel + Logistic Regression**: GLCM (`32` mức xám, `d=(1,2,4,8)`, `4` góc, `6` thống kê Haralick = `48` chiều) + Sobel `3×3` (`9` bin hướng cạnh + `3` thống kê biên độ = `12` chiều) + Softmax Logistic Regression (`60` chiều, `366` tham số).

## Chạy ứng dụng
```bash
pip install -r webapp/requirements.txt
streamlit run webapp/app.py
```

`torch` là tùy chọn (chỉ cần cho cột **Custom 4-Block CNN**): nếu chưa cài `torch`, cột này hiển thị rõ hướng dẫn cài đặt thay vì làm lỗi ứng dụng.

## Đường dẫn file trọng số
- **PP1:** `results/pp1_lbp_svm/lbp_svm_model.npz` (nạp từ `notebooks/pp1_lbp_svm.ipynb`).
- **PP2:** `results/pp2_custom_cnn/custom_cnn_best.pth` (khớp kiến trúc `Custom4BlockCNN` trong `notebooks/pp2_custom_cnn.ipynb`).
- **PP3:** `results/pp3_glcm_sobel_logreg/glcm_sobel_logreg_model.npz` (nạp từ `notebooks/pp3_glcm_sobel_logreg.ipynb`).
