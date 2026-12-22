# CS231_ComputerVision

Đồ án CS231 (UIT): phân loại khuyết tật bề mặt thép trên NEU-CLS (6 lớp, 1800 ảnh xám 200x200).

- `neucls/` : notebook (LBP+KNN, 4-block CNN, ResNet-18), script, kết quả, `PROTOCOL.md`, `EVAL_ADDITIONS.md` (CI Wilson, McNemar, robustness).
- `webapp/` : web demo Streamlit cho cả 3 phương pháp (`streamlit run webapp/app.py`).
- `docs/`   : giao thức chung, phân tích, ghi chú lý thuyết (nhiều file do AI soạn, cần tự kiểm lại).

Trạng thái: mới có kết quả LBP+KNN (test 242/270 = 89.63%). CNN và ResNet-18 chưa chạy (Pending Kaggle).
Ảnh dataset không nằm trong repo; tải NEU-CLS từ trang của Song & Yan (2013).
