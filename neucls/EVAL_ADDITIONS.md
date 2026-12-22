# Phần đánh giá bổ sung (CI, robustness, McNemar)

Chỉ THÊM, không đổi logic train/chọn cấu hình/kết quả cũ (các cell cũ giữ nguyên nội dung; nbformat tự gán thêm `id` cho cell).

## Thêm gì
- `kaggle_dataset/eval_utils.py` (numpy/scipy/PIL + sklearn; cùng thư mục `shared_protocol_utils.py`, notebook import qua `sys.path` có sẵn): `wilson_ci`, `mcnemar_exact`, `corrupt`, `ROBUSTNESS_GRID`, `evaluate_robustness`, `summarize_test`, cộng 2 hàm phụ `mcnemar_vs_others` và `plot_robustness` (để 3 notebook không lặp code).
- Mỗi notebook (01, 02, 03) có thêm 6 cell cuối (3 markdown + 3 code):
  1. Test summary với CI: đọc `preds_test.csv`, ghi `results/<method>/test_ci.csv`.
  2. Robustness: `predict_fn` dùng đúng pipeline eval của method (01: LBP 4x4 + KNN với `best_cfg`; 02/03: `.tf` của Dataset eval + `best_model.eval()` + `no_grad`, batch 64). Ghi `results/<method>/robustness.csv` và `results/figures/robustness_<method>.png` (lbp_knn / custom_cnn / resnet18).
  3. McNemar vs method khác: ghi `results/<method>/mcnemar_vs_others.csv`; nếu chưa có preds của method kia thì in "skip".
- `scripts/compare_methods.py [results_dir]`: bảng accuracy + Wilson CI mọi method, McNemar từng cặp + Holm, ghi `results/pairwise_mcnemar.csv`.
- `tests/test_eval_utils.py`: chạy `python neucls/tests/test_eval_utils.py`.

## Cách chạy
Notebook: Run All như cũ (cell mới nằm cuối, tự skip nếu thiếu biến/file). Trên Kaggle phải upload lại Dataset để có `eval_utils.py`; nếu không, cell in "skip" và phần còn lại vẫn chạy. Để McNemar có tác dụng, copy `preds_test.csv` của method kia vào `results/<tên>/` cùng cấp. So sánh toàn bộ: `python neucls/scripts/compare_methods.py`.

## Bảng robustness (cố định, dùng chung)
blur sigma {1,2,3}; noise sigma {5,10,20} (thang 0-255, seed = 42 + chỉ số ảnh); brightness {-40,-20,+20,+40}; contrast alpha {0.5,0.75}. Chỉ báo cáo, không dùng chọn cấu hình.

## Cách đọc
- CI Wilson 95% với n=270 rộng ~±3-4%: hai accuracy có CI chồng lấp thì không kết luận hơn kém.
- McNemar: b = mình đúng/kia sai, c = ngược lại; cần >=6 ảnh bất đồng cùng chiều mới p<0.05. Nhiều cặp -> dùng cột `p_holm`.
- Robustness: so độ giảm so với dòng `clean`; cell tự in cảnh báo nếu clean acc khác acc trong `preds_test.csv`. Lưu ý LBP về lý thuyết bất biến với brightness đơn điệu (cộng offset chỉ khác do clip), nên test độ sáng nghiêng về LBP; CNN 02/03 có flip augmentation nhưng không có blur/noise/brightness augmentation.

## Hạn chế
- Notebook 02/03 (cần torch) chưa chạy thật, chỉ `nbformat.validate` + `ast.parse`.
- Mới có preds của PP1 trong `results/`; McNemar giữa các method chưa tính trên dữ liệu thật.
- `corrupt` làm trên ảnh 200x200 gốc; ResNet resize 224 sau đó (đúng pipeline eval).
