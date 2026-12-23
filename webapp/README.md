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
