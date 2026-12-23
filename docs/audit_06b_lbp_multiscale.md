# Audit 06b: 06_lbp_multiscale_svm.ipynb (bản viết lại đơn giản, 2026-12-23)

Target: `CS231_ComputerVision/neucls/notebooks/06_lbp_multiscale_svm.ipynb` (13 cell, 6 code cell, chưa chạy: mọi `execution_count` = None).
Phạm vi: chỉ đọc, `ast.parse`, spot check trên ảnh local (`data/neu-cls/NEU-CLS`) với code cell được `exec` nguyên văn. Không chạy notebook, không có số val/test nào của 06 được kiểm.
Script: `/tmp/claude-1000/s/503287241000/scratchpad/sim.py`, `/tmp/claude-1000/s/503287241000/id.py`.

## Đã kiểm (có bằng chứng)

| # | Hạng mục | Kết quả | Bằng chứng |
|---|---|---|---|
| 1 | Cú pháp | OK | `ast OK 6 code cells` |
| 2 | Leakage / test một lần | OK | Ảnh test đọc lần đầu ở cell 12 (`IM_te = load_imgs(test_df)`), sau khi `VARIANT` khóa ở cell 8. Trước đó `test_df` chỉ dùng cho assert và `y_te` (nhãn, không phải ảnh). `A` = mean triu của `D_tr` (train x train). `K_va`, `K_te` = `sqdist(X, F_tr)`. Không scaler/PCA |
| 3 | Assert cell 4 trên `splits.csv` thật | OK | chạy 3 assert: pass; `{'train': 1260, 'val': 270, 'test': 270}` |
| 4 | Biến thể A trùng 05 | OK | 236 cột đầu của `extract_multiscale_lbp` == `extract_spatial_lbp(im,(2,2)).astype(float64)` của 05 trên 40 ảnh: `bit-identical: True` |
| 5 | Wilson | OK | `wilson(258,270)` -> `[92.39, 97.44]`, khớp giá trị đã biết |
| 6 | Macro-F1, per-class, thứ tự lớp | OK | So `classification_report` với tính tay từ confusion matrix (đã làm hỏng 5 dự đoán): `macroF1 manual 0.86786 = sklearn 0.86786`, P/R khớp. Index = `['Cr','In','Pa','PS','RS','Sc', ...]`; `labels=range(6)` + assert `class_code` khớp `label` + assert `clf.classes_ == 0..5` |
| 7 | joblib round trip float32 | OK | 180 ảnh train (30/lớp) + 90 ảnh val thật, fit đúng như cell 8 cho cả 236/308/412: x float64 với F_train float32 -> `same pred True`, `max|dprob|` <= 1.8e-7; cả hai float32 -> `same pred True`, `max|dprob|` <= 1.5e-6. Refit `probability=True, random_state=42` cho prob giống hệt (`True`) |
| 8 | Web app chỉ cần dict | Gần đủ | dict có `clf, F_train (n_dims cột), gamma, n_dims, classes` + code cell 6 (chép nguyên) là đủ để làm `x[:n_dims]` -> `K` -> `predict_proba`. Thiếu ghi rõ có `sqrt` (xem m3) |
| 9 | Assert chặn lần chạy 2 | OK cho lần chạy đầu | `OUT.mkdir(exist_ok=True)` ở cell 2 chỉ tạo thư mục; cell 10 ghi `preds_val.csv`, không ghi `preds_test.csv`. Assert chỉ kiểm file `preds_test.csv`, nên phiên Kaggle mới (/kaggle/working trống) chạy qua. Xem m5 về trường hợp chạy dở |
| 10 | Fail-fast | OK | không có `try`/`except`; assert ở shape, tổng histogram, cột preds, tổng prob, classes_, round trip |
| 11 | DATA_DIR | OK | trùng đường dẫn mà 05 đã chạy thật (`/kaggle/input/datasets/uynnht/neu-cls-cs231`, thấy trong output của 05) |

## Findings

| ID | Mức | Vấn đề | Bằng chứng | Cách sửa |
|---|---|---|---|---|
| M1 | MAJOR | Notebook không trả lời được câu hỏi chính của nó. Cell 0 hỏi "bán kính lớn hơn có giảm nhầm In<->Sc không", nhưng số lỗi In<->Sc chỉ in cho **biến thể đã khóa** (cell 10/12). Nếu A thắng (khả năng cao: C, c được tune cho A) thì không có con số In<->Sc nào của B/C để so | cell 8 chỉ in `val_acc`; `in_sc_errors` chỉ có trong `report()` | Trong vòng lặp cell 8 thêm `cm = confusion_matrix(y_va, clf.predict(K_va), labels=range(6)); in_sc[v] = int(cm[1,5] + cm[5,1])` và đưa cột `in_sc_val` vào bảng in. Chỉ dùng val nên không rò rỉ. Ghi rõ: val chỉ có ~5 lỗi tổng nên số này rất nhỏ, chỉ mang tính mô tả |
| M2 | MAJOR | Trỏ sai giả thuyết. Cell 0 ghi "dự đoán ở `docs/hypotheses.md` mục **M1**", nhưng M1 (`hypotheses.md:36`) là "val trong ±1 SE của baseline; **không đạt McNemar p<0.05 trên test**". Câu In<->Sc là M3 (C3 vs C2, OOF 5-fold), notebook không làm. Notebook cũng không có McNemar so với 05, nên phần test của M1 không kiểm được nếu B/C được chọn | `docs/hypotheses.md:36,38`; cell 0, cell 12 | Hoặc sửa cell 0 thành "M1 (chỉ phần val)", hoặc thêm McNemar chính xác giữa preds_test của 06 và `pp5_lbp_svm/preds_test.csv` (đính kèm file 05 làm Input, `assert` tồn tại). Nếu `VARIANT == "A"` thì thêm `assert k_test == 258` (phải trùng 05 vì đặc trưng và (C,c) giống hệt). Không viết "M3 đúng/sai" từ notebook này |
| m1 | MINOR | Nhãn trên web có thể khác `y_pred` trong preds. `y_pred` lấy từ `clf.predict` (bỏ phiếu OvO), còn markdown cell 11 bảo web "gọi `clf.predict_proba(K)`" (Platt, CV nội bộ); argmax của prob có thể khác predict | sim: `argmax(prob)!=predict: 1 of 90` (biến thể 236) | Markdown cell 11: "nhãn = `clf.predict(K)`, prob chỉ để hiển thị độ tin cậy". Giải thích một câu prob đến từ đâu (Platt scaling, học thêm bằng CV 5-fold bên trong `SVC`) |
| m2 | MINOR | Round trip chỉ kiểm nhãn của 20 ảnh, không kiểm prob | cell 12 | Thêm `assert np.allclose(re["clf"].predict_proba(K_chk), M["clf"].predict_proba(M["K_va"][:20]), atol=1e-5)` (sai số đo được <= 1.5e-6) |
| m3 | MINOR | Dict model không tự mô tả kernel: `F_train` lưu histogram thô, `sqrt` nằm ẩn trong `sqdist`. Người viết web đọc "sqdist(x, F_train)" dễ quên `sqrt`. Thiếu version sklearn (pickle SVC phụ thuộc version). `grid=(2,2)` được lưu nhưng không dùng (grid cố định trong `_cell_hists`) | cell 12 `model = dict(...)` | Thêm `kernel="exp(-gamma * ||sqrt(x) - sqrt(F_train)||^2)"`, `versions=VERSIONS`; bỏ `grid` hoặc thêm `scales=[(8,1,'nri'),(16,2,'riu2'),(24,3,'riu2')]` |
| m4 | MINOR | `SVC(probability=True)` bị deprecated từ sklearn 1.9, bỏ ở 1.11 | sim in `FutureWarning: The probability parameter was deprecated in 1.9 and will be removed in version 1.11` | Ghi version sklearn của Kaggle vào config (đã có); nếu Kaggle >= 1.11 thì đổi sang `CalibratedClassifierCV`. Không cần sửa ngay |
| m5 | MINOR | Nếu cell 12 lỗi sau `save_preds("test")` (ví dụ ở `report` hay `joblib.dump`) thì `preds_test.csv` đã nằm trên đĩa, chạy lại bị assert chặn, dù chưa có metrics/model. Ngoài ra nếu notebook Kaggle bật persistence cho `/kaggle/working`, một lần chạy thử interactive sẽ chặn bản commit | cell 12 thứ tự: `save_preds` -> `report` -> dump | Chấp nhận được (đúng ý "thi một lần"); ghi một dòng trong markdown: "nếu cell lỗi giữa chừng, xóa preds_test.csv có chủ đích và ghi lại lý do" |
| m6 | MINOR | Đặt tên gây rối cho người mới: biến thể tên **"C"** trùng với tham số SVM **`C`**; A/B/C trong notebook = baseline/C1/C2 trong `hypotheses.md` và `next_step_texture_features.md:64-65`; biến `re` trùng tên module `re` | cell 2 `VARIANTS`, cell 12 `re = joblib.load` | Đổi tên biến thể thành `base`, `C1`, `C2` (khớp tài liệu) hoặc ghi bảng đối chiếu ở cell 0; đổi `re` -> `loaded` |
| m7 | MINOR | Câu chữ markdown chưa chính xác / thiếu giải thích: (a) cell 5 "riu2 gộp các mã chỉ khác nhau do xoay vòng ... còn P+2 loại": thiếu ý riu2 còn gộp **mọi mã không đều** vào một nhóm (chỉ gộp xoay vòng thì P=8 đã có 36 loại, không phải 10); (b) "mã đều" (uniform = vòng bit đổi 0/1 tối đa 2 lần) chỉ định nghĩa trong comment code, không có trong markdown; (c) "không đổi nếu ảnh sáng lên hay tối đi đều" cần thêm "miễn không bị cắt ở 0/255"; (d) Wilson "accuracy thật nhiều khả năng nằm trong đoạn" là cách nói đơn giản hóa, nên nói "nếu lặp lại thí nghiệm nhiều lần, 95% các khoảng như vậy chứa accuracy thật"; (e) cột `prob_*` và `random_state` của SVC không được giải thích | cell 5, cell 9 | Sửa câu như trên; thêm một dòng định nghĩa "uniform" và một dòng về prob (cùng với m1) |
| m8 | MINOR | Không còn assert tái hiện 05 (prior M2): A phải cho val 265/270 như 05 | cell 8 chỉ in | `assert round(val_acc["A"] * 270) == 265, val_acc` |

Không có BLOCKER: không leakage, đặc trưng A trùng 05 tới từng bit, Wilson/macro-F1/thứ tự lớp đúng, round trip float32 cho cùng nhãn và prob lệch <2e-6. Không thấy code chết đáng kể ngoài `grid` trong dict (m3); `import numpy as np` lặp ở cell 6 là có chủ đích (khối chép sang web).

## Không kiểm được
- Mọi số val/test của 06 (chưa chạy).
- Version sklearn/skimage trên Kaggle (local: sklearn 1.9 có FutureWarning, skimage 0.26.0).
- Hành vi thật của persistence `/kaggle/working` trên notebook cụ thể này.

## Verdict: PASS WITH FIXES
Sửa M1 (thêm In<->Sc trên val cho mọi biến thể) và M2 (sửa trỏ giả thuyết hoặc thêm McNemar với 05) trước khi chạy chính thức; m1-m3, m8 là vài dòng, nên làm luôn. Số của 06 chỉ dùng sau khi chạy xong và audit lại output.
