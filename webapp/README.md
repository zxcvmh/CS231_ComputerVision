# Web demo NEU-CLS (Streamlit)

## Chạy
```
pip install -r webapp/requirements.txt
streamlit run webapp/app.py
```
Torch/torchvision là tùy chọn: thiếu torch hoặc thiếu file `.pth` thì cột CNN/ResNet-18 chỉ báo "Chưa có model", app không sập.
Trọng số: `neucls/results/pp2_custom_cnn/custom_cnn_best.pth`, `neucls/results/pp3_resnet18/resnet18_best.pth`.

## Luồng hoạt động
upload ảnh -> `preprocess` (xám, resize 200x200 nếu cần) -> với mỗi method trong `METHODS`: `get_model` (cache) -> `predict` -> hiển thị nhãn / xác suất / ms. Tab "Experimental results" đọc `neucls/results/summary_table.csv`.

## Thêm một method mới (3 bước)
1. Viết `load_x()` (trả model hoặc `None` nếu chưa có).
2. Viết `predict_x(model, img)` trả `(probs 6 phần tử hoặc None, id lớp)`.
3. Thêm một dòng `("Tên", "thư_mục_results", load_x, predict_x)` vào `METHODS`; thêm 3 dòng mô tả vào `HOW`; thêm cột trong `st.columns(3)` -> `st.columns(4)`.

## 8 câu vấn đáp
1. **Streamlit chạy thế nào?** Mỗi lần tương tác (upload, chọn tab...) toàn bộ `app.py` chạy lại từ trên xuống.
2. **`st.cache_resource` để làm gì?** Giữ model đã nạp trong bộ nhớ giữa các lần rerun, tránh đọc file `.npz`/`.pth` lại mỗi lần.
3. **Vì sao import torch trong `load()`?** Để app vẫn chạy khi không cài torch; lỗi import bị bắt và trả `None`.
4. **Tiền xử lý có giống lúc train không?** Có: `convert("L")`, 200x200 (PROTOCOL.md); CNN dùng mean/std của train, ResNet resize 224, 3 kênh, chuẩn hóa ImageNet.
5. **Vì sao LBP+KNN không vẽ xác suất?** k=1 nên phiếu bầu là one-hot (1 láng giềng), không phải xác suất thật.
6. **Thời gian ms đo gì?** Tiền xử lý đã xong; đo từ trích đặc trưng + dự đoán, trên máy chạy app, 1 lần (không warm-up) nên chỉ mang tính tham khảo; số chính thức ở `latency_summary.csv`.
7. **Có "giả" kết quả khi thiếu model không?** Không: `load()` trả `None` và chỉ hiện thông báo.
8. **Đường dẫn xử lý thế nào?** Tính từ `Path(__file__)`, không hard-code, chạy được trên mọi máy.
