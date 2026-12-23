# Audit: 06_lbp_multiscale_svm.ipynb (2026-12-23)

Target: `CS231_ComputerVision/neucls/notebooks/06_lbp_multiscale_svm.ipynb` (16 cells, chưa chạy: mọi `execution_count` = None, không có output). So với `05_lbp_svm.ipynb` và design đã duyệt.
Phạm vi: chỉ đọc + `ast.parse` + spot check số trên mảng tổng hợp. KHÔNG chạy notebook nên không có số val/test nào của 06 được kiểm.

## Đã kiểm (có bằng chứng)

| # | Hạng mục | Kết quả | Bằng chứng |
|---|---|---|---|
| 1 | Cú pháp | OK | `ast.parse` cả 8 code cell của 05 và 06 đều không lỗi |
| 2 | Cell 0b chép nguyên văn | OK | diff cell 3 của 05 và 06: chỉ khác dòng header do script của tôi (dấu cách cuối). `sha256sum kaggle_dataset/shared_protocol_utils.py` = `77e14d36ec55…`, `eval_utils.py` = `fa77fab144cc…`, khớp prefix |
| 3 | Leakage | OK | Ảnh test đọc lần đầu ở cell 11 dòng `IM_te = load_imgs(test_df)`, sau khi `CFG` đã khóa ở cell 9. Trước đó `test_df` chỉ dùng cho assert split và `y_te`. `A = mean(triu(D_train_train))` chỉ từ train (cell 9). `dist_to_train` luôn tính X so với `F_tr` (val/test x train). Không có scaler/PCA. Robustness (cell 15) chạy sau khi đã chấm test, dùng mô hình đã khóa |
| 4 | A giống hệt 05 | OK | 05 chọn `g=2, rbf_sqrt, C=10, c=1` (`results/pp5_lbp_svm/config.json`), grid_val.csv của 05 dòng 69: val_acc 0.981481 (265/270). 06 dùng `extract_spatial_lbp(im,(2,2)).astype(float64)`, `np.sqrt`, `euclidean_distances(squared=True)`, A = mean triu, giống đường code của 05. Spot check trên 30 ảnh ngẫu nhiên: feature 236 cột đầu của 06 == 05 (`True`), ma trận D `max|diff| = 0.0` |
| 5 | skimage riu2 + padding | OK | skimage 0.26.0 (venv; 05 chạy trên 0.25.2). `method="uniform"` cho giá trị 0..P+1 (16,2: 0..17, 18 bin; 24,3: 0..25, 26 bin). Pad `R+1` kiểu edge rồi cắt `[r:-r, r:-r]` trả về đúng 200x200; vùng trong (cách viền > R) trùng với skimage không pad (`True`), chỉ dải viền R pixel khác (852/892 pixel). Pad R và R+1 cho kết quả giống hệt, nên R+1 chỉ là margin an toàn, không có off-by-one. Đầu vào uint8 (đúng khuyến nghị skimage). `cell_hists` chia cho `h**2 = 10000` (bằng tổng pixel của ô, tương đương L1 của 05 sai lệch cỡ 1e-12); mỗi ô có tổng 1. Số chiều 236/308/412 đúng |
| 6 | 1-SE + tie-break | OK | cell 9: `best_acc = max val_acc` trên cả 27 cấu hình, `se = sqrt(best(1-best)/270)`, `cand = val_acc >= best - se`, sắp xếp `[vr (A<B<C), C, c]` tăng dần, lấy dòng đầu. Đúng design |
| 7 | Định dạng preds | OK | `save_predictions(...).assign(y_pred=predict)` giữ thứ tự cột; assert cột == `filename,y_true,y_pred,prob_0..5`, 270 dòng. `splits.csv`: `label` khớp `CLASS_CODES` Cr,In,Pa,PS,RS,Sc và tiền tố filename (`True True`). `y_tr` là int 0..5 nên `clf.classes_` = 0..5 và cột `predict_proba` thẳng hàng (nhưng không có assert, xem M3) |
| 8 | Wilson / McNemar / AUC / log-loss | OK | Dùng hàm verbatim; `roc_auc_score(multi_class="ovr", average="macro")`, `log_loss(labels=0..5)`. Tôi tính lại độc lập trên preds 05 (dưới) và khớp sklearn |
| 9 | Robustness | OK | `evaluate_robustness(predict_fn, IM_te, y_te, seed=SEED)` = cùng lời gọi như 05, cùng `ROBUSTNESS_GRID`; `predict_fn` dùng `clf.predict`, có assert clean acc == preds_test |
| 10 | Fail-fast | OK (một ngoại lệ, M1) | grep `try:` / `except` không thấy |
| 11 | Markdown số liệu | Phần lớn đúng | SE(p=.98, n=270)=0.00852, SE(.985)=0.00740 (đúng 0.85/0.74); 05 best_val 0.9852, one_se 0.00735. nri_uniform P(P-1)+3: 59/243/555 đúng. riu2 P+2: 18/26 đúng. McNemar b=10,c=3: p=0.0923 đúng. Wilson 242/270: [85.4, 92.7] đúng "85-93%". -log(0.01)=4.6 đúng. Ví dụ Hellinger 0.557/0.583 đúng |

Tính lại số của 05 từ `results/pp5_lbp_svm/preds_test.csv` (`.venv/bin/python -I`, code độc lập):
```
(270, 9) ['filename','y_true','y_pred','prob_0',...,'prob_5'], NaN 0, labels 0..5
correct 258 270  wilson 92.39 97.44
logloss manual 0.122338 = sklearn 0.122338
auc (Mann-Whitney) 0.997909 = sklearn 0.997909
```
Khớp 258/270, Wilson [92.39, 97.44].

## Findings

| ID | Mức | Vấn đề | Bằng chứng | Cách sửa |
|---|---|---|---|---|
| M1 | MAJOR | McNemar với 05 (bắt buộc theo design) sẽ **im lặng bị bỏ qua trên Kaggle**. Đường dẫn tìm chỉ có `DATA_DIR/results/pp5_lbp_svm/preds_test.csv` và `WORK_OUT/pp5_lbp_svm/...`; thư mục `kaggle_dataset/` (nguồn của Dataset) không có `results/`, và file gắn dưới dạng Input riêng sẽ nằm ở `/kaggle/input/<slug>/...`, không khớp. Cell in "SKIPPED" rồi chạy tiếp, trái với fail-fast | cell 11, dòng `P5 = next((q for q in (...) if q.exists()), None)` + `if P5 is None: print(...SKIPPED)`; `ls neucls/kaggle_dataset/` không có `results` | Thay bằng `P5 = next(Path("/kaggle/input").glob("**/pp5_lbp_svm/preds_test.csv"), None) if Path("/kaggle/input").exists() else WORK_OUT/"pp5_lbp_svm/preds_test.csv"` rồi `assert P5 is not None and P5.exists()`. Nếu chọn A thì thêm `assert b == c == 0` (05 đã chọn đúng cấu hình A, C=10, c=1) |
| M2 | MINOR | Kiểm tra tái hiện 05 chỉ được **in ra**, không assert. Design nói A "phải" tái hiện 265/270 | cell 9, `print(f"\nreproduce 05: ...")` | `assert r05["val_correct"] == 265, r05` |
| M3 | MINOR | Không assert thứ tự lớp của `predict_proba` và không kiểm fit cuối (`probability=True`) cho cùng nhãn val như lúc tune | cell 11 | Thêm `assert (clf.classes_ == np.arange(6)).all()` và `assert (pred_va == y_va).sum() == int(best["val_correct"])` |
| M4 | MINOR | Lệch so với giả thuyết đã ghi trước: M2 trong `docs/hypotheses.md:37` ghi đo blur trên **val**, notebook đo trên **test**; M3 (`:38`) cần biến thể C3 + OOF 5-fold, notebook chỉ đếm In<->Sc trên test cho biến thể được chọn. Notebook có tự ghi rõ (cell 0) nhưng như vậy kết quả **không đủ để kết luận đúng/sai M2, M3** như đã đăng ký | `docs/hypotheses.md:37-38` vs cell 0, cell 12, cell 14 | Trong báo cáo: ghi M2 là "đo trên test, protocol lệch", M3 là "chưa kiểm". Không viết "M3 đúng/sai" từ số đếm của notebook này |
| M5 | MINOR | Từ điển: "khoảng cách Euclid bình phương ... chính là khoảng cách Hellinger" là không chính xác: `||sqrt(p)-sqrt(q)||^2 = 2 H^2(p,q)` (quy ước H có 1/sqrt2), tức là tỉ lệ với bình phương Hellinger, không bằng Hellinger. Tương tự "gamma không phụ thuộc số chiều" là nói quá: chia cho A chỉ chuẩn hóa thang khoảng cách (giá trị kernel ở khoảng cách trung bình là e^-c), không phải bất biến theo số chiều theo nghĩa chặt | cell 1, mục Hellinger và RBF | Sửa thành "tỉ lệ với bình phương khoảng cách Hellinger (bằng 2H^2)" và "gamma được chuẩn hóa theo khoảng cách trung bình của train nên c có cùng ý nghĩa cho A/B/C" |
| M6 | MINOR | Thiếu đo tốc độ CPU/params/MB mà CLAUDE.md yêu cầu cho mọi method (05 có, 06 bỏ). Design của caller không nêu nên chỉ ghi nhận | CLAUDE.md "Đo tốc độ..."; 05 cell 15 có latency, 06 không | Chép khối latency của 05 (warm-up 10, trung bình 100, 1 thread) nếu 06 được đưa vào báo cáo |
| M7 | MINOR | `gram()` ghi "config frozen in the defaults" nhưng vẫn đọc biến toàn cục `F_tr` qua `dist_to_train`. Không có cell nào gán lại `F_tr`, và chạy lại cell 7 cho kết quả tất định, nên hiện tại vô hại | cell 9 `dist_to_train`, cell 11 `gram` | Tùy chọn: truyền `Ftr=F_tr` vào default của `gram` |

Không tìm thấy BLOCKER: không có leakage, đường A trùng 05 tới từng bit, logic 1-SE và định dạng preds đúng.

## Không kiểm được
- Mọi số val/test/robustness của 06 (notebook chưa chạy, theo yêu cầu không chạy).
- Kết quả thật trên Kaggle: phiên bản skimage/sklearn ở đó; liệu Dataset `uynnht/neu-cls-cs231` có chứa `results/pp5_lbp_svm` hay không (bản local `kaggle_dataset/` thì không có).
- Near-duplicate giữa các split: 06 không làm lại; 05 đã có `near_dup_flags.csv` trên cùng `splits.csv` (là tính chất của split, không phụ thuộc method), tôi không audit lại file đó.

## Verdict: PASS WITH FIXES
Sửa M1 (bắt buộc trước khi chạy chính thức trên Kaggle), nên sửa thêm M2-M3 (vài dòng assert) và M5 (câu chữ). M4 xử lý trong phần viết báo cáo. Số của 06 chỉ được dùng sau khi chạy xong và audit lại output.
