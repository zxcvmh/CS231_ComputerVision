# 02 - Chất lượng code & tuân thủ giao thức / leakage (neucls_hieume)

Phạm vi: scripts/*.py, kaggle_dataset/shared_protocol_utils.py, demo/app_demo.py, code cell 3 notebook, splits/manifest/preds. Chỉ đọc, không sửa gì trong neucls_hieume.
Ký hiệu: `nbXX cN:L` = notebook XX, cell index N, dòng thứ L trong cell (đếm từ dòng code đầu tiên của cell; với nb03 là xấp xỉ ±2). `[V]` = đã tự kiểm bằng chạy code; `[R]` = chỉ đọc code; `[H]` = hypothesis.
Giới hạn: KHÔNG có ảnh .bmp trên máy (find không thấy), và không có torch => không chạy lại được feature extraction thật, không chạy được notebook PP2/PP3. Cả 3 notebook không lưu output (outputs rỗng), results/ chỉ có pp1_lbp_knn; summary_table.csv ghi PP2/PP3 = "Pending Kaggle". Mọi nhận định về PP2/PP3 là từ đọc code.

## 0. Kết luận ngắn
- Leakage thật trong PP1: không thấy. Fit chỉ trên train, chọn (k, metric) bằng val, test dùng train-only neighbours, không refit train+val. [V/R]
- BLOCKER: 1 (không có kết quả PP2/PP3 để kiểm). MAJOR: 10. MINOR: 12.
- Điểm mạnh thật: splits.csv sạch (mục 1), một script sinh split, evaluate dùng chung compute_metrics, aggregate lấy số từ preds chứ không gõ tay.

## 1. Kiểm tra splits.csv / manifest.csv [V - python]
| Kiểm | Kết quả |
|---|---|
| Số dòng | splits 1800, manifest 1800 |
| filename trùng | 0 |
| split x lớp | train 210 / val 45 / test 45 mỗi lớp, cả 6 lớp (đúng) |
| Ký tự `/` hoặc `\` trong filename | 0 (tên phẳng, không chứa đường dẫn tuyệt đối) |
| label splits vs manifest | 0 lệch |
| sha256 | 1799 giá trị duy nhất; nhóm trùng duy nhất = Pa_101/Pa_105, cả hai `train`; 0 sha nào xuất hiện ở >1 split |
| train_50 / train_25 | 630 / 312, 105 và 52 mỗi lớp, lồng nhau, đều nằm trong train |
| preds_val / preds_test PP1 | 270 dòng, tập filename = split, y_true khớp splits, thứ tự khớp, y_pred = argmax(prob) |
| Tính lại | test 242/270 = 0.8963, macro-F1 0.8936; val 245/270, macro-F1 0.9060 -> khớp summary_table.csv |

Phát hiện:
- [MAJOR-1] Chỉ kiểm trùng chính xác SHA-256 (make_splits.py:50-55), KHÔNG có near-duplicate (perceptual hash / NN trên feature) dù CLAUDE.md và docs/shared_protocol.md:65-69 yêu cầu. Nguy cơ leakage ảnh gần trùng vẫn chưa loại trừ; tôi cũng không kiểm được vì không có ảnh. Sửa: chạy pHash + NN chi-square trên 1800 ảnh, xem bằng mắt top-20 cặp train-test, báo cáo kết quả (kể cả "không có").
- [MINOR-1] Cột tên `filename`, không phải `path` như docs/shared_protocol.md:34. Chấp nhận được nếu cả nhóm thống nhất; ghi rõ.
- [MINOR-2] splits.csv/manifest.csv còn ghi được (rw-r--r--); chưa chmod a-w như CLAUDE.md. Không có log "lần chạm test" (shared_protocol.md:31).
- Tốt: Pa_101/105 gom vào train (make_splits.py:76-79) nên Pa train = 208 ảnh không trùng + 2 trùng; ảnh minh hoạ EDA chỉ lấy từ train (make_splits.py:147,174-177).

## 2. Leakage / protocol theo từng bước fit
| Bước | PP1 | PP2 | PP3 |
|---|---|---|---|
| Scaler/PCA | không có (L1-normalize từng ảnh, nb01 c2) | mean/std chỉ từ split=='train' (utils:99-114, nb02 c1:L58-59) [R] | hằng ImageNet |
| Chọn hyperparam/checkpoint | val macro-F1 (nb01 c3:41-46) | val F1, hoà thì val loss (nb02 c3:52-54) | idem (nb03 c3:~42) |
| Early stopping/ckpt dựa test | không | không [R] | không [R] |
| Refit train+val | không | không | không |
| KNN neighbour có val khi chấm test | không: `eval_knn(X_tr_slbp, y_tr, X_te_slbp...)` nb01 c4:4 | n/a | n/a |
| Augmentation lọt val/test | n/a | chỉ khi augment=True và chỉ dataset train (nb02 c3:31-32, c4:7) [R] | train-only (nb03 c2) [R] |
| Test chạm trước khi chốt | feature test tính ở c2:24 nhưng không dùng nhãn -> vô hại | không | không |

Vi phạm nhỏ nhưng có thật:
- [MAJOR-2] "Test chạm đúng một lần" (shared_protocol.md:31, notebook c4 comment "Chấm Test 1 lần") bị phá bởi low-data: PP1 nb01 c4:17-25 chấm test 3 lần (25/50/100%); PP2 nb02 c4:21-29 và PP3 nb03 c4:13-20 train lại 3 lần và chấm test mỗi lần (te_loader). Kết quả không quay lại chọn cấu hình (đọc code) nên không làm số chính sai, nhưng đúng là vi phạm quy tắc; k/metric của low-data PP1 lại chọn trên full train (best_cfg), không chọn lại theo từng tỉ lệ. Sửa: chấm low-data trên val, hoặc khai báo rõ "post-hoc, test chỉ để báo cáo, không chọn gì".
- [MAJOR-3] Dòng "100%" của low-data PP2/PP3 là một lần train lại (nb02 c4:21-29, nb03 c4:13-20). Với `cudnn.deterministic=True` nhưng không `use_deterministic_algorithms` và không `worker_init_fn` (nb02 c1:45-51, shared_protocol.md:79), giá trị 100% có thể lệch preds_test chính vài ảnh (1 ảnh = 0.37%) -> biểu đồ low-data và bảng chính có thể không khớp. PP1 xác định nên khớp (0.8963 = 0.8963 [V]). Sửa: lấy điểm 100% từ chính lần chạy chính.
- [MAJOR-4] Quy tắc chọn không nhất quán trong PP1: protocol (PROTOCOL.md:21) nói chọn cấu hình theo Val macro-F1 cao nhất. Nhưng ablation_val.csv: global_lbp k5 L2 = 0.9104 > spatial tuned k1 chi2 = 0.9060, mô hình cuối lại là spatial. Lý do chỉ vì global LBP không được tune (nb01 c3 chỉ tune spatial). Chênh 0.004 ~ 1 ảnh val nên không phân biệt được, nhưng (a) quy tắc không được áp dụng thống nhất, (b) ablation ngầm cho thấy lưới 4x4 + L2 k5 (0.8306) TỆ hơn global (0.9104): "lưới vùng giúp ích" không được số liệu val ủng hộ. Người phân tích phải nói rõ. Sửa: tune cùng lưới (k, metric) cho global, hoặc ghi rõ quy tắc "chọn trong họ spatial".
- [MINOR-3] Chọn best-of-15 (PP1), best-of-4 (PP2), best-of-3 (PP3) trên val 270 ảnh, 1 seed: val F1 của người thắng bị lạc quan (winner's curse). Test không bị ảnh hưởng, nhưng không được trích val F1 như ước lượng tổng quát. Hoà val-F1 PP1 dùng `>` nên giữ cấu hình đến trước (euclidean -> manhattan -> chi2, k tăng), không dùng val-loss như PROTOCOL.md:21 (KNN không có loss) -> nên ghi rõ tie-break.
- [MAJOR-5] Một seed duy nhất cho PP2/PP3 (nb02 c3:27 `seed=42` mặc định; nb03 `train_resnet(..., seed=42)`), trong khi CLAUDE.md yêu cầu DL = mean±std qua 3 seed và McNemar. Với test 270, không có std theo seed thì không kết luận được sự khác biệt giữa các mô hình dưới ~2%. Tooling thiếu: không có evaluate.py chung với bootstrap CI / McNemar / Wilson (chỉ có compute_metrics); không có robustness (blur/noise/brightness) ở bất cứ script nào.

## 3. LBP (PP1)
Tự cài bằng numpy (utils:27-89), không dùng skimage trong pipeline, không có đối chiếu skimage trong repo (CLAUDE.md yêu cầu có).
Tự kiểm [V, numpy 2.5.5, ảnh tổng hợp 200x200 vì không có ảnh thật]:
- Bản vectorized (utils:58-67) trùng 100% với vòng lặp 4-lớp ngây thơ viết độc lập (so `>=` tâm, bit i theo offset clockwise bắt đầu góc trên-trái).
- LUT: 58 mã uniform (transitions<=2, vòng 8 bit, utils:33) + 1 bin "non-uniform" = 59 bin; assert uniform_idx==58 đúng. Ảnh phẳng -> code 255 -> bin 57 (uniform), hợp lý.
- Không overflow: `uint8 << 7` = 128, dtype giữ uint8, `|=` trên uint8 an toàn (utils:66).
- Chia lưới 4x4 trên map đã tính cả ảnh (200/4=50, không dư), mỗi ô L1-normalize, eps 1e-8 (utils:88). Vector 944 chiều, tổng mỗi ô ~1 (float32: 0.99999994).
- Chi-square có eps 1e-8 ở mẫu số (nb01 c3:8; benchmark:58; demo:109), công thức 0.5*sum((a-b)^2/(a+b)). bin rỗng cả hai: 0/1e-8 = 0, an toàn.
- Đối chiếu skimage (`local_binary_pattern(P=8,R=1,'nri_uniform')`, lõi 198x198): chỉ 80.4% pixel khớp sau khi ghép bin tốt nhất, 263 cặp nhãn rời nhau (nếu giống hệt phải =59). [H] nguyên nhân: skimage nội suy song tuyến cho 4 hàng xóm chéo (bán kính 1 theo đường tròn, cách 0.707 pixel mỗi trục) còn bản này lấy đúng ô 3x3. Đây là hai định nghĩa LBP khác nhau, không phải bug; nhưng không thể dùng skimage làm "đối chứng khớp 100%". Nếu thầy hỏi: nói rõ đây là LBP 3x3 cổ điển (Ojala 1996 dạng ô vuông), không phải circular-interpolated.
- [MINOR-4] `np.pad(mode="edge")` (utils:60): viền ảnh bị so với chính nó -> bit 1 giả ở 4 cạnh (>=). Ảnh hưởng ~2% pixel, nằm trong các ô lưới biên. skimage không làm vậy. Chấp nhận được, nên ghi.
- [MINOR-5] "Bất biến đơn điệu" chỉ đúng với số thực. Với uint8, gamma 0.5 rồi lượng tử hoá làm 6.5% pixel đổi mã [V] (do ties và `>=`). Đừng nói "bất biến tuyệt đối" trong báo cáo/slide.
- [MINOR-6] KNN tie-break: phiếu hoà -> `argmax` chọn lớp chỉ số thấp (Cr trước) cả nhánh sklearn và chi2 (nb01 c3:25). Cấu hình cuối k=1 (chi2) nên không xảy ra, nhưng chọn k=1 cho prob one-hot toàn bộ (270/270 dòng max prob =1.0 [V]) -> preds_*.csv của PP1 không có thông tin xác suất để vẽ ROC/calibration/ensemble. Phải nói rõ khi so với DL.
- [MINOR-7] `compute_metrics` gọi `precision_recall_fscore_support(average="macro")` không truyền `labels=range(6)` (utils:150) trong khi confusion_matrix có. Với 6 lớp đều có mặt thì giống nhau; nếu một mô hình không dự đoán lớp nào và lớp đó vắng trong y_true thì macro lệch. An toàn hơn: truyền labels.

## 4. DL (PP2, PP3) - chỉ đọc, chưa chạy [R]
Đúng:
- PP2: 1x200x200, Normalize(mean_train,std_train) 1 kênh (nb02 c2:8); số tham số tôi tính lại tay = 360,678, khớp markdown. model.eval()+no_grad khi val/test (c3:3-5). Loss CE, Adam 1e-3, cosine T_max=epochs.
- PP3: Resize PIL bilinear 224 -> flip (chỉ train) -> Grayscale(3) -> ToTensor -> Normalize ImageNet (c2). Nhân 3 kênh xám + stats ImageNet là hợp lý (stats ImageNet cho ảnh xám nhân ba không "sai" nhưng không tối ưu; không phải bug). Eval/no_grad đúng. weights_only=True khi load (benchmark:74, 134).
Vấn đề:
- [MAJOR-6] `{k: v.cpu() ...}` để lưu best checkpoint (nb02 c3:58, nb03 c3:~42). Trên GPU `.cpu()` copy nên đúng; trên CPU `.cpu()` KHÔNG copy (trả cùng tensor) nên "best" thực chất tham chiếu trọng số cuối epoch, silently. Smoke test local/Kaggle không GPU sẽ cho checkpoint cuối chứ không phải best-val. Sửa: `v.detach().clone().cpu()`. [R, dựa trên hành vi đã tài liệu hoá của Tensor.cpu(); chưa chạy vì không có torch]. Chưa biết lần chạy thật dùng thiết bị nào vì không có output.
- [MAJOR-7] "Linear probe / freeze backbone" không đóng băng BN: `run_epoch` gọi `model.train()` (nb03 c3:3) nên BatchNorm của backbone dùng batch statistics và cập nhật running_mean/var dù requires_grad=False. Hệ quả: ablation "linear" và giai đoạn 1 của "finetune" không phải linear probe thuần; kết luận kiểu "fine-tune hơn linear probe vì thay đổi đặc trưng" bị lẫn với việc đổi thống kê BN. Sửa: `model.eval()` cho phần backbone khi freeze.
- [MAJOR-8] Ablation của PP2 lẫn biến: weight_decay=1e-4 chỉ bật khi dropout>0 (nb02 c3:36) -> bước "+Dropout" đồng thời thêm L2; PP3 dùng AdamW còn PP2 dùng Adam (L2 ghép, khác bản chất). So sánh công bằng giữa PP2/PP3 và kết luận "Dropout giúp" không sạch.
- [MAJOR-9] Offline: nb03 mặc định `OFFLINE_WEIGHTS_PATH=None` (c1:~40) -> rơi vào nhánh `ResNet18_Weights.IMAGENET1K_V1` (c2:~35) cần internet; CLAUDE.md ưu tiên Kaggle offline. Cùng lúc cả 3 notebook chọn `candidates[0]` = thư mục đầu tiên trong /kaggle/input (c1:12). Khi attach thêm dataset weights (đúng kịch bản offline) thư mục đầu có thể là dataset khác -> sai IMG_DIR/UTILS_DIR hoặc lỗi. Sửa: chọn theo tên cố định hoặc glob `**/splits.csv`.
- [MINOR-8] Grad-CAM (nb03 c4) dùng nhãn thật `lbl` làm class_idx thay vì lớp dự đoán, và chỉ lấy ảnh test đầu mỗi lớp: không đại diện, dễ bị cherry-pick; nên ghi rõ hoặc lấy cả ảnh sai. Hook full_backward trên layer4 chưa chạy được ở đây, chưa kiểm.
- [MINOR-9] Mỗi notebook 3 lần định nghĩa lại `run_epoch`, `set_seed`, khối import; lớp Custom4BlockCNN sao chép 3 lần (nb02 c2, benchmark:75-91, demo:66-82). Nếu đổi kiến trúc ở 1 nơi, benchmark/demo load_state_dict hỏng hoặc đo sai. Gom vào shared_protocol_utils/models.py.
- [MINOR-10] `Image.fromarray(arr, mode="L")` (nb02/03 c2, benchmark:299,327): tham số `mode` bị deprecate ở Pillow mới; [H] có thể lỗi trên phiên bản Pillow tương lai/Kaggle image mới. Bỏ `mode` (suy ra từ uint8 2D).

## 5. Latency (scripts/benchmark_latency.py) [R + kết quả CSV]
Đúng: OMP/MKL/OPENBLAS=1 đặt TRƯỚC import torch (L3-6), `torch.set_num_threads(1)` (L18), batch 1, warm-up 10, đo 100 (L29-35), CPU nên không cần CUDA sync, `no_grad`, end-to-end gồm decode BMP + tiền xử lý.
Vấn đề:
- [MINOR-12] Lặp lại một ảnh duy nhất (test.iloc[0], L~13) 110 lần: cache ấm, không có std/percentile, chỉ trung bình (CLAUDE.md chấp nhận "trung bình 100 lần" nhưng ít nhất nên báo std). Không ghi CPU model/phiên bản thư viện cạnh con số 15.207 ms.
- [MINOR-11] "model_size_mb" không cùng định nghĩa: PP1 = kích thước file `.npz` nén (chứa 1260x944 train feature, L68), PP2/PP3 = file .pth (state_dict, không nén). KNN không có tham số học; CLAUDE.md yêu cầu báo cả params và MB: params chưa được báo ở đâu (latency_summary.csv chỉ có ms, MB). Chỉ PP1 có số (15.207 ms, 1.329 MB); PP2/PP3 chưa đo.
- PP1 1-NN dùng chi2 trên 944 chiều x 1260 mẫu: độ trễ tuyến tính theo số mẫu train -> điểm cần nêu khi so latency (hypothesis lý thuyết O(N*D), chưa đo scaling).

## 6. Chất lượng chung & tái lập
- [BLOCKER-1] Không có kết quả PP2, PP3: results/ chỉ có pp1_lbp_knn; summary_table.csv "Pending Kaggle"; 3 notebook không lưu output. Mọi so sánh "3 phương pháp", confusion_matrices_3methods.png, low_data_comparison, slide về DL hiện không có số kiểm chứng được từ repo. Cần giao lại preds_{val,test}.csv + log chạy của PP2/PP3 trước khi phân tích/kiểm toán.
- [MAJOR-10] Đường dẫn cứng Windows `C:\CS231\NEU_CLS_Project`, `C:\CS231\NEU-CLS`: make_splits.py:16-17, aggregate_results.py:11, benchmark_latency.py:20-22, demo/app_demo.py:22-24, nhánh local mọi notebook (c1:~20). Các script này không chạy được ngoài máy tác giả (đã thử: không có ảnh). Sửa: `Path(__file__).resolve().parents[1]` + biến môi trường cho thư mục ảnh.
- Metric: dùng chung `shared_protocol_utils.compute_metrics` ở notebook và aggregate (macro-F1 cùng định nghĩa sklearn macro). aggregate lấy y_true từ splits.csv (aggregate_results.py:61,70) và assert tập filename (L59-60), số từ preds/CSV, không gõ tay [V: tái tính khớp]. Điểm yếu: aggregate không assert y_pred ∈ [0,5] hay cột đủ; hình 1 vẽ cột 0 cho phương pháp pending (L139) dễ gây hiểu nhầm; trục y low-data cắt ở 50-102 (L186) làm chênh lệch nhìn lớn hơn.
- Magic numbers: epochs 25, bs 32, lr, T_max=22, 15 epoch linear... rải trong code; PP3 `range(4, 26)` và `T_max=22` phải khớp tay với "3 epoch stage 1". Nên gom config dict đầu cell.
- Seed split: một script duy nhất make_splits.py, seed 42, `RandomState` dùng chung qua vòng lớp nên train_25/50 phụ thuộc thứ tự lớp (tất định, chấp nhận). `train_test_split` trong lớp: stratify tự nhiên vì làm theo lớp. Không phát hiện vấn đề.
- demo/app_demo.py: dùng ảnh test làm mẫu (L304) - chỉ minh hoạ, không huấn luyện lại; upload resize về 200 bilinear (L96) khác pipeline eval; lặp chi2/Custom4BlockCNN (xem MINOR-9). Không ảnh hưởng số báo cáo.
- Dead code: import không dùng (`json, random, compute_uniform_lbp_map...` trong nb02/03, `Tuple/..` trong utils); 3 notebook copy nguyên khối import.

## 7. Danh sách phân loại
BLOCKER (1): B1 thiếu kết quả PP2/PP3.
MAJOR (10): M1 thiếu near-dup check; M2 test bị chạm nhiều lần qua low-data; M3 điểm 100% low-data train lại có thể lệch bảng chính; M4 quy tắc chọn val không thống nhất (global 0.9104 > spatial 0.9060) và ablation không ủng hộ lưới; M5 1 seed + thiếu evaluate/CI/McNemar/robustness; M6 `.cpu()` không copy trên CPU; M7 BN không freeze ở linear probe; M8 ablation lẫn weight_decay/optimizer; M9 offline weights + `candidates[0]`; M10 đường dẫn Windows cứng.
MINOR (12): filename vs path; splits chưa chmod/log test; best-of-N winner's curse + tie-break; edge padding; bất biến đơn điệu với uint8; KNN prob one-hot/tie bias; compute_metrics thiếu labels; Grad-CAM chọn ảnh/nhãn; code lặp; Pillow `mode=`; model_size khác định nghĩa; latency đo 1 ảnh, không std/CPU info.

## 8. Claim yếu nhất của tôi
1. M6 (`.cpu()` không copy) và M7 (BN drift) dựa trên đọc code + hành vi PyTorch đã tài liệu hoá, KHÔNG chạy được (không có torch/ảnh); chưa biết run Kaggle thật dùng GPU nên M6 có thể vô hại.
2. "LBP khớp 80% với skimage vì nội suy chéo" là hypothesis: tôi chưa tái hiện skimage với 4 hàng xóm chéo làm tròn để chứng minh khớp 100%; kiểm trên ảnh tổng hợp, không phải NEU-CLS.
3. "Không leakage PP1" chỉ cover leakage qua code/protocol và trùng SHA; near-duplicate (M1) chưa được ai kiểm, nên không thể khẳng định không có leakage ảnh.
4. Phân loại BLOCKER/MAJOR là phán đoán chủ quan; M2 có thể bị auditor hạ xuống MINOR vì không tác động chọn cấu hình.
