# 03 – Đối chiếu Plan vs Thực tế, kiểm tra trung thực slide/README/demo (neucls_hieume)

Phạm vi: chỉ đối chiếu nhất quán và trung thực. Không tính lại thống kê sâu (agent khác lo), không review code từng dòng. Mọi mốc "file:dòng" tính trên bản đọc ngày 2026-12-23. Đường dẫn gốc: `/home/zxcvmh/Projects/CS231/neucls_hieume` (viết tắt `H/`). Plan = `/home/zxcvmh/Projects/CS231/Ke_hoach_do_an_CV_NEU_CLS.md` (viết tắt `PLAN`). Giao thức đề xuất = `/home/zxcvmh/Projects/CS231/docs/shared_protocol.md` (viết tắt `SP`).

Nhãn: [verified] = tôi tự đọc/đếm từ file; [hypothesis] = suy luận chưa kiểm.

## 0. Phát hiện lớn nhất (đọc cái này trước)

1. **Chỉ có MỘT trong ba phương pháp thực sự được chạy.** `H/results/` chỉ có `pp1_lbp_knn/`; không có `pp2_custom_cnn/` hay `pp3_resnet18/`. `H/results/summary_table.csv` dòng 3–4 ghi `Pending Kaggle`. `H/slides/generated_metrics.tex` dòng 8–19 điền "Chờ Kaggle". Cả 3 notebook không có output nào được lưu (tôi dump từng cell, cột `>>OUT` trống cho cả 3). [verified]
2. Hệ quả: **đồ án hiện không trả lời được câu hỏi nghiên cứu của chính nó** (slide 1.1: "đặc trưng thủ công, CNN từ đầu hay pretrained mang lại cân bằng tốt nhất giữa độ chính xác và tốc độ?"). Không có một phép so sánh nào giữa các phương pháp. Slide 12, 13, 17 chứa ô trống/biểu đồ rỗng ("Pending Kaggle").
3. Mọi file trong `H/` có mtime 2026-12-23 00:48–00:54 (khoảng 6 phút, `ls --time-style=full-iso`). [verified] Suy luận: toàn bộ pipeline được sinh ra trong một phiên và chỉ PP1 được chạy cục bộ. [hypothesis]
4. Đáng khen có thật: split 1260/270/270 đúng 210/45/45 mỗi lớp, y_true trong preds khớp `splits.csv`, tập filename khớp, số liệu slide của PP1 khớp CSV (xem mục 3). [verified]

## 1. Bảng đối chiếu Plan vs Thực tế

Ký hiệu: ĐỦ / MỘT PHẦN / THIẾU / LỆCH.

| # | Hạng mục trong PLAN | Thực tế trong `H/` | Trạng thái | Hệ quả |
|---|---|---|---|---|
| 1 | TV1: LBP + HOG + SVM (PLAN dòng 32, 59) | LBP (uniform, 4x4 lưới, 944-d) + KNN; baseline gray hist 32-bin (`notebooks/01_tv1_lbp_knn.ipynb` cell 2–3) | LỆCH (có chủ đích; cùng hướng với CLAUDE.md của user: LBP+KNN) | Không có HOG nên mất phần "LBP bắt texture vs HOG bắt cạnh" mà PLAN dùng làm Ablation 1. Không còn SVM nên prob = tỉ lệ phiếu (thuận tiện, xem mục 3.4) |
| 2 | TV2: ResNet-18 transfer (2A) hoặc Custom CNN 4 tầng vs VGG16 (2C) | Custom 4-Block CNN from scratch, 360.678 params (tính lại tay khớp: 160+32+4640+64+18496+128+73856+256+262272+774) | LỆCH nhẹ (là 2C nhưng KHÔNG có VGG16 đối sánh) | PLAN 2C nói "rồi so với mạng pretrained": phần pretrained nằm ở TV3 nên tạm chấp nhận được. Chưa chạy nên chưa có số |
| 3 | TV3: ResNet-18 + CBAM (3A, "khuyên dùng") hoặc ViT-Tiny | ResNet-18 pretrained + Grad-CAM, không có attention | LỆCH LỚN | PLAN lập luận "3 bước tiến hóa: thủ công -> CNN -> Attention". Thực tế thành "thủ công -> CNN từ đầu -> CNN pretrained". Bước Attention biến mất, mất điểm "làm nổi bật khác biệt" (PLAN dòng 10–13). Quan trọng hơn: so PP2 (scratch, 200x200, Adam) với PP3 (pretrained, 224x224, AdamW, flip luôn bật) trộn lẫn 4 yếu tố (kiến trúc, pretrain, độ phân giải, optimizer/aug) nên không quy được chênh lệch cho yếu tố nào. Đây là hệ quả cho so sánh công bằng |
| 4 | Split stratified 70/15/15, seed 42, `splits.csv` (PLAN 3.1) | Đúng: train 1260, val 270, test 270; mỗi lớp 210/45/45 (đếm từ `kaggle_dataset/splits.csv`). Cột thêm `train_50`, `train_25`, `is_exact_dup` | ĐỦ | Tự cài bằng `train_test_split` từng lớp (`scripts/make_splits.py` dòng 71–86), không dùng `stratify=` toàn cục; kết quả đúng phân bố nên không vấn đề |
| 5 | Metrics: Acc, macro P/R/F1, per-class recall, CM 6x6 (PLAN 3.2) | `compute_metrics` trong `shared_protocol_utils.py` tính đủ (acc, macro P/R/F1, per-class, CM). Nhưng slide/summary chỉ xuất acc, macro-F1, macro-prec, CM. Không có per-class recall trong file nào | MỘT PHẦN | Per-class bị tính rồi bỏ đi. Nhận xét "bỏ sót crazing nguy hiểm hơn" (PLAN dòng 78) không được kiểm bằng recall từng lớp |
| 6 | Latency ms/ảnh, params, MB (PLAN 3.2.3) | `scripts/benchmark_latency.py` có đủ 3 nhánh, chỉ PP1 chạy: 15.207 ms, 1.329 MB (`results/latency_summary.csv`). Params không xuất ra file nào; slide gõ tay 360.678 và 11.2M | MỘT PHẦN | PP2/PP3 không có số đo. "MB" của PP1 là dung lượng `npz` nén của ma trận train (1.393.172 byte), không phải params. Đo trên một ảnh duy nhất (`iloc[0]` của test) |
| 7 | Ablation 1 (TV1): LBP vs HOG vs LBP+HOG vs CLAHE | Thay bằng 4 bậc: gray hist / global LBP / spatial LBP L2 / spatial LBP tuned chi2 (`results/pp1_lbp_knn/ablation_val.csv`) | LỆCH (khác nội dung) | Hợp với phạm vi LBP+KNN. Xem mục 3.3: kết quả ablation không ủng hộ "spatial" là tốt nhất |
| 8 | Ablation 2 (TV2/TV3): scratch vs freeze vs fine-tune | PP3 notebook cell 3 có 3 mode `scratch/linear/finetune`; PP2 có 4 bậc plain/BN/dropout/aug. Chưa chạy, không có `ablation_val.csv` cho PP2/PP3 | THIẾU (có code, không có kết quả) | |
| 9 | Ablation 3 low-data 10/25/50/100% (PLAN 105–107, "rất khuyến khích") | Chỉ 25/50/100% (bỏ 10%); chỉ PP1 có số (`results/pp1_lbp_knn/low_data.csv`); biểu đồ chỉ có 1 đường | MỘT PHẦN | Mốc 10% (21 ảnh/lớp, mốc tương phản nhất) bị bỏ. Một lần rút mẫu duy nhất, không lặp. Slide 13 mô tả "so sánh 3 phương pháp" nhưng chỉ có 1 đường LBP+KNN |
| 10 | Ablation 4 robustness (độ sáng, nhiễu, blur) | Không có script, không có kết quả, slide 15 chỉ nêu như hướng phát triển | THIẾU | Mất đúng phần PLAN gọi là "không cần train lại" nên rẻ nhất. LBP bất biến sáng đơn điệu là điểm lý thuyết mạnh của PP1 nhưng không được kiểm |
| 11 | Ablation 5: Grad-CAM + in toàn bộ ảnh sai (PLAN 116–117) | Grad-CAM: có code trong notebook 03 cell 4 và demo, chưa chạy (không có `tv3_gradcam.png` trong `results/figures/`). Error analysis: không có file nào liệt kê ảnh sai | THIẾU (Grad-CAM: có code chưa chạy; error analysis: không có) | PP1 sai 28 ảnh trên test (270-242) mà không ảnh nào được xem lại |
| 12 | Demo Streamlit/Gradio hiện xác suất 3 mô hình + HOG/Grad-CAM (PLAN 128) | `demo/app_demo.py`: `http.server` thuần, hiện 3 mô hình nếu file trọng số tồn tại | MỘT PHẦN | Hiện chỉ PP1 chạy được vì không có `.pth` (xem mục 4) |
| 13 | Slide đánh số trang (PLAN dòng 19) | Có: footer "Trang n / 17" (`main.tex` dòng 57) | ĐỦ | Nhưng có lỗi layout, xem mục 3.5 |
| 14 | Môi trường: Kaggle T4, notebook fork (PLAN 3.3) | Notebook có nhánh `IS_KAGGLE`; nhánh local hard-code `C:\CS231\...`. Không có output Kaggle nào; README ghi PP1 "chạy kiểm chứng trên Local" | MỘT PHẦN | Chưa chứng minh chạy được trên Kaggle. Xem rủi ro `candidates[0]` ở mục 4 |
| 15 | Timeline 4 tuần (PLAN mục 5) | Không có log tiến độ; mtime toàn bộ file trong 6 phút | KHÔNG KIỂM ĐƯỢC | Tuần 2 (baseline 3 phương pháp) chưa hoàn thành: 2/3 baseline chưa có kết quả |
| 16 | Mục 2.2/Mục 1 (bối cảnh, 3 thách thức) | Slide 1.1, 1.2 có; hình `eda_challenges.png` | ĐỦ về hình thức, nhưng một khẳng định lệch dữ liệu (mục 3.2 #C) | |

## 2. PROTOCOL.md của họ vs `shared_protocol.md` (SP)

`H/PROTOCOL.md` chỉ 2.112 byte, 3 mục. SP có 14 mục. Đối chiếu từng đề xuất của SP:

| Đề xuất SP | Áp dụng? | Bằng chứng |
|---|---|---|
| §1 một bản dataset + `manifest.csv` (path, sha256, mode, size) | MỘT PHẦN | `manifest.csv` có 1800 dòng, sha256, nhưng thiếu `mode`, `size`; không nêu bản Kaggle/nguồn nào (README chỉ ghi `c:\CS231\NEU-CLS`) |
| §1 trích dẫn đầy đủ Song & Yan 2013 | MỘT PHẦN | Chỉ slide 5 ghi "Song & Yan, 2013", không có tên bài/tạp chí; `dataset-metadata.json` và README không trích dẫn |
| §2 #1 `classes.json` thứ tự cố định | ĐỦ | `classes.json` Cr=0..Sc=5 |
| §2 #3 split 70/15/15 seed 42 | ĐỦ | đếm lại |
| §2 #4 test khóa + log lần chạm | MỘT PHẦN | Notebook chấm test một lần ở cell 4, nhưng không có log; cell 4 PP1 còn chấm test cho low-data trong cùng cell |
| §2 #5 chỉ fit trên train | ĐỦ (PP1, PP2 mean/std từ train) | `compute_train_mean_std` lọc `split=="train"` |
| §2 #6 loader PIL `.convert("L")` + assert | ĐỦ | `shared_protocol_utils.load_gray_uint8` |
| §2 #7 preds: `path,y_true,...` | ĐỦ (đổi tên cột thành `filename`) | `preds_test.csv` header; 270 dòng, y_true khớp splits |
| §2 #8 MỘT `evaluate.py`, y_true lấy từ splits, assert 270 | MỘT PHẦN | Thay bằng `compute_metrics` + `aggregate_results.py` (dòng 55–59 assert 270 + khớp tập tên; y_true lấy từ splits). Nhưng không có CI/McNemar |
| §3 kiểm trùng + gần trùng (hash + NN + pHash) | MỘT PHẦN | Chỉ SHA-256 (tìm thấy `Pa_101`/`Pa_105`). Không NN/pHash, không báo ngưỡng. Xem mục 5 |
| §4 ghi số cấu hình thử trên val; tiêu chí val loss | MỘT PHẦN | Số cấu hình thấy được trong code (PP1: 3 baseline + 15 tổ hợp metric x k; PP2: 4; PP3: 3), không báo cáo như một ràng buộc chung. Họ chọn theo Val Macro-F1 (hòa -> val loss), khác SP (val loss). Với test cân bằng, macro-F1 ~ acc nên chọn theo val 270 ảnh cũng rất rời rạc |
| §5 seed, version, `use_deterministic_algorithms` | MỘT PHẦN | `set_seed(42)` + `cudnn.deterministic=True`; không `use_deterministic_algorithms`; không log torchvision/skimage; 1 seed duy nhất |
| §5 offline weights, thử tắt internet | MỘT PHẦN | Có hook `OFFLINE_WEIGHTS_PATH` (nb 03 cell 1); chưa thử, mặc định `None` |
| §6 CI Wilson/bootstrap, McNemar+Holm, 3 seed, std | **BỊ BỎ** | Không có dòng nào tính CI/McNemar; DL chỉ 1 seed (`seed=42`), nên không có std. Đây là lỗ hổng lớn nhất so với CLAUDE.md của user (bootstrap CI + McNemar + 3 seed) |
| §6.3 acc = macro-recall khi test cân bằng | ĐỦ | Slide 11 nói rõ (dòng `main.tex` 4.1) |
| §7 prob/calibration | MỘT PHẦN | `y_pred = argmax(prob)` ĐỦ (`save_predictions`). Nhưng cấu hình chọn là k=1 nên `prob_*` toàn one-hot: `Counter(max prob)` = `{1.0: 270}` trên cả val và test. Prob vô dụng cho NLL/ECE |
| §8 robustness chung `corrupt()` | **BỊ BỎ** | Không có |
| §9 low-data nested, floor(p*210), lặp >=3 lần rút | MỘT PHẦN | Nested có assert; số ảnh 52/105 đúng floor. Không lặp rút mẫu; thiếu 10% |
| §10 timing CPU batch1, 1 thread, warm-up 10, avg 100, end-to-end | ĐỦ về thiết kế (`benchmark_latency.py` dòng 1–6, 31–36) | Chỉ chạy PP1; một ảnh duy nhất; không ghi CPU/OS (cell không in). PP2/PP3 chưa đo |
| §11 `docs/hypotheses.md` ghi dự đoán trước | **BỊ BỎ** | Không có file |
| §11 error analysis: in ảnh sai + 3 láng giềng | **BỊ BỎ** | Không có |

Nhận xét công bằng (SP không phải chân lý):
- Việc "ép cặp trùng chính xác vào train" (`make_splits.py` dòng 66–69, assert dòng 111) đơn giản và đủ cho một cặp; hợp lý hơn đề xuất `StratifiedGroupKFold` của SP vì chỉ có 1 nhóm. Nhược: chỉ giải quyết trùng chính xác, nên vẫn chưa loại trừ gần-trùng (mục 5). [verified: mã; hypothesis: về gần-trùng]
- Chọn theo Val Macro-F1 thay vì val loss: không sai (và với test cân bằng, tương đương). Điểm yếu nằm ở chỗ không áp quy tắc nhất quán (mục 3.3).
- Họ gói protocol ngắn gọn, tốt cho đọc; nhưng PROTOCOL.md KHÔNG ghi những gì code thực sự làm (nested low-data, quy tắc timing, bảng aug khác nhau giữa TV2/TV3) nên người chấm không kiểm tra được từ PROTOCOL.md.

Chênh lệch fairness giữa ba nhánh (theo code, chưa chạy): ngân sách tune không đối xứng (PP1 15 tổ hợp, PP3 3 mode x 25 epoch); aug khác nhau (PP1 không aug; PP2 aug chỉ ở cấu hình 4 và chỉ nếu thắng val; PP3 flip H/V luôn bật kể cả mode scratch/linear: `03_tv3_resnet18.ipynb` cell 2 `augment=True` ở `train_resnet`); optimizer khác (Adam vs AdamW). Không có nhánh nào chạy >1 seed.

## 3. Slide / generated_metrics / figure vs CSV

### 3.1 Số liệu khớp [verified]
- Acc 89.63%, 242/270, F1 89.36%, val F1 90.60%: khớp `results/summary_table.csv` dòng 2, `generated_metrics.tex` dòng 2–5, và tôi đếm lại từ `preds_test.csv` (242/270) và `preds_val.csv` (245/270 = 90.74%).
- 15.21 ms, 1.33 MB khớp `latency_summary.csv`.
- Phụ lục B1 (slide 16): 78.15/77.35; 91.11/91.04; 83.70/83.06; 90.74/90.60 khớp `ablation_val.csv`.
- Ma trận nhầm lẫn slide 17 khớp crosstab tôi tính: Pa->Cr 9, Sc->In 14, In->Pa 1, In->Sc 1, PS->Pa 1, Sc->Cr 1, Sc->RS 1.
- Low-data: 84.81/88.15/89.63 (acc) khớp `low_data.csv`.
- 944 = 16 x 59; 360.678 params tính tay khớp; Block output 12x12 đúng (25 -> 12).

### 3.2 Khẳng định cần sửa hoặc bị phản chứng bởi chính dữ liệu của họ
- **A. Slide 15 (5.1) "đảm bảo công bằng cho 3 phương pháp".** Overclaim: 2/3 phương pháp chưa chạy; ngân sách tune, aug, optimizer khác nhau (mục 2); không có CI/McNemar/seed. Nên đổi thành "đảm bảo cùng split và cùng định dạng preds".
- **B. Slide 12 ghi chú "Toàn bộ bảng và biểu đồ được sinh tự động từ `aggregate_results.py` dựa trên `preds_test.csv`".** Sai một phần: cột CPU/Size đến từ `latency_summary.csv` (`aggregate_results.py` dòng 36–42), không từ preds.
- **C. Slide 4 (1.2) "Tương đồng kết cấu liên lớp (Cr vs RS)".** Không có bằng chứng trong dữ liệu của họ, thậm chí ngược: trên test, Cr->RS = 0 và RS->Cr = 0 (hàng Cr: 45,0,0,0,0,0; hàng RS: 0,0,0,0,45,0). Cặp nhầm thật của PP1 là **Sc->In (14/45 = 31%)** và **Pa->Cr (9/45 = 20%)**. Trên val cũng thế (Pa->Cr 13, Sc->In 10). Hình `eda_challenges.png` dùng chính Cr_274 vs RS_274 để minh họa, hai ảnh trông khác nhau rõ (đã xem). Khẳng định "Cr vs RS" là thách thức chung của dataset (từ plan/nguồn ngoài) nhưng không được dữ liệu của họ ủng hộ; phải ghi là giả thuyết hoặc thay bằng cặp quan sát được. Lưu ý: kết luận này chỉ cho PP1 (LBP); CNN có thể nhầm cặp khác. [verified cho PP1]
- **D. Slide 16 (B1) nhận xét "suy giảm do nhiễu số chiều cao ... phục hồi rõ rệt nhờ Chi-Square chuyên cho histogram".** (i) Nguyên nhân chưa kiểm: dòng 3->4 đổi ĐỒNG THỜI cả metric (L2->chi2) lẫn k (5->1) lẫn việc thêm bước tune, nên không tách được tác nhân. (ii) Dòng 2 (59 chiều, Euclid, k=5) đạt 91.04% > dòng 4 (90.60%): bản đơn giản hơn, nhỏ hơn 16 lần, KHÔNG thua bản "spatial tuned" trên val. Chênh 1 ảnh (245 vs 246 đúng/270; 0.37%) nên là hòa. Câu chuyện đúng là "lưới không mang lại lợi ích có thể đo được trên val", không phải "spatial phục hồi". (iii) "Chuyên cho histogram" là lý thuyết chấp nhận được, nhưng ở đây chỉ là hypothesis.
- **E. Chọn mô hình không áp quy tắc đã tuyên bố.** Slide 11: "Macro-F1 là tiêu chí chọn mô hình trên Val". Nhưng cấu hình cuối (spatial chi2 k=1, val F1 90.60) không phải cấu hình val-F1 cao nhất trong ablation (global LBP, 91.04). Bước tune chỉ xét trong nhánh spatial (`01_tv1_lbp_knn.ipynb` cell 3). Không rò rỉ test, nhưng là quyết định thiết kế không giải thích, và là điểm thầy có thể hỏi. Slide 3.2 cũng không nói global LBP thắng val. Cũng chưa thử chi2 trên global LBP nên không loại trừ được rằng chi2 là nguyên nhân chính.
- **F. Slide 14 (4.4) "Trả về xác suất 6 lớp" cho cả 3 mô hình.** Với PP1 (k=1) xác suất luôn one-hot (100%/0) nên bar chart là giả tạo thông tin; nên ghi rõ "tỉ lệ phiếu, k=1 -> one-hot". Ngoài ra demo hiện chỉ PP1 (mục 4).
- **G. Slide 10 (3.4) "Tận dụng bộ lọc ImageNet -> rất lợi thế khi dữ liệu ít".** Dự đoán, không có kết quả (PP3 chưa chạy, biểu đồ low-data không có đường ResNet). Phải ghi là giả thuyết cần kiểm. Tương tự slide 9 "học đặc trưng trực tiếp trên ảnh thép" và slide 10 "Grad-CAM để kiểm chứng mô hình nhìn đúng vào vết lỗi": Grad-CAM chưa chạy; và Grad-CAM cho thấy vùng nhạy của lớp, không "chứng minh" mô hình đúng.
- **H. Slide 13 mô tả "so sánh 3 phương pháp ở low-data" nhưng biểu đồ chỉ có 1 đường.** Phải bỏ tiêu đề so sánh hoặc chạy PP2/PP3. Về nội dung PP1: 25%->50%->100% = 229 -> 238 -> 242 ảnh đúng/270. 50% vs 100% chỉ chênh 4 ảnh (1.5%) nên không nên nói "tăng đều"; 25% vs 100% chênh 13 ảnh (4.8%) có thể thật nhưng cần CI. Một lần rút mẫu (`rng` seed 42), k=1 chi2 chọn ở 100% rồi áp nguyên cho 25/50 (không tune lại). **Đánh dấu cho agent thống kê.**
- **I. Slide 15 (5.1) "độ lệch nhỏ giữa các mô hình gần 99%".** Không mô hình nào ở ~99%; PP1 = 89.6%. Câu này là chép từ SP/PLAN, không tương thích với số liệu hiện có. Còn nên thêm: CI 95% của 242/270 xấp xỉ +-3.6% (Wald, tính nhanh: 1.96*sqrt(.896*.104/270)=3.6%), tôi không tính CI chính thức, giao agent thống kê.
- **J. Không có chỗ nào trong slide viết "tốt nhất"/"vượt trội"** cho phương pháp cụ thể (tôi đọc toàn bộ `main.tex`, không grep; chỉ thấy "cân bằng tốt nhất" nằm trong câu hỏi nghiên cứu, chưa phải kết luận). Slide 15 kết luận PP1 "đạt 89.63% chỉ trên CPU mà không cần huấn luyện trọng số": đúng nghĩa đen (KNN lazy), không overclaim.
- **K. Trích dẫn:** chỉ "Song & Yan, 2013" ở slide 5; không có tài liệu tham khảo, không có LBP gốc (Ojala et al.), He et al. cho ResNet, Selvaraju cho Grad-CAM. Slide dùng các kỹ thuật này mà không trích nguồn. Thiếu slide tham khảo.
- **L. Thuật ngữ gần-đúng:** slide 8 "bất biến trước thay đổi độ sáng đơn điệu" đúng với biến đổi đơn điệu tăng GLOBAL của mức xám (so sánh `>=` giữ nguyên) nhưng không bất biến với thay đổi độ sáng cục bộ không đồng đều hoặc nhiễu. Nên nói rõ giới hạn. Cũng không có kiểm tra tương đương với `skimage.feature.local_binary_pattern` trong repo (CLAUDE.md của user yêu cầu đối chiếu) [verified: không thấy test nào; chưa kiểm tương đương số].

### 3.3 Lỗi hiển thị slide (đã xem `main.pdf`, 17 trang)
- Trang 4 (1.2): cột trái tràn khỏi khung, "3 Thách thức Thị giác" bị cắt, bullet thứ 2 trở đi mất.
- Trang 7 (3.1): bảng tràn phải, cột "Điểm khác biệt cốt lõi" bị cắt mất nội dung.
- Trang 6 (2.2): bảng tràn phải ("Mean/Std Train + Flip" sát mép).
- Backtick Markdown rò vào LaTeX: render thành dấu nháy lạ (‘splits.csv‘, ‘1.800‘, ‘lr=1e-3‘...) ở nhiều nhất ở trang 8–10, 14–15. `main.tex` dùng `` `...` `` trong text thường.
- PDF được build 00:54:54, sau `main.tex` 00:54:26 nên PDF khớp tex. [verified]

## 4. README và demo

README (`H/README.md`):
- **Không tái lập được nguyên trạng trên máy khác** [verified]: mọi đường dẫn hard-code Windows `C:\CS231\NEU_CLS_Project` và `C:\CS231\NEU-CLS` trong `scripts/*.py`, `demo/app_demo.py`, và nhánh local của cả 3 notebook; lệnh dùng PowerShell. Không có `requirements.txt`, không ghi version Python/torch/sklearn. Ảnh NEU-CLS không nằm trong thư mục (không `.bmp` nào), README không nói tải từ đâu; chỉ `manifest.csv` sha256 để kiểm. Tôi không thể chạy lại pipeline.
- **Rủi ro Kaggle:** notebook lấy `DATA_ROOT = candidates[0]` = thư mục đầu tiên trong `/kaggle/input` (cell 1 của cả 3 notebook). README bảo "gắn thêm weights ResNet-18" khi offline: lúc đó có >=2 thư mục và `candidates[0]` có thể là dataset sai. [verified: mã; hypothesis: thứ tự liệt kê]
- README claim "`aggregate_results.py` tự động kiểm đủ 270 dòng": đúng (dòng 55–56 assert).
- Slide 14 nói demo "chạy bằng thư viện chuẩn, không cần cài thêm": sai một phần; `app_demo.py` import `torch`, `torchvision`, `matplotlib`, `numpy`, `pandas`, `PIL` (dòng 7–19). Chỉ khỏi cài Streamlit/Gradio.
- README bước 3 chạy `benchmark_latency.py` phải import `torch` ngay cả khi chỉ có PP1.

Demo (`H/demo/app_demo.py`):
- Model: tải theo file tồn tại: `lbp_knn_model.npz` (CÓ), `custom_cnn_best.pth` (KHÔNG có), `resnet18_best.pth` (KHÔNG có). Vậy demo hiện chỉ hiển thị PP1; slide 14 mô tả cả 3. [verified]
- Preprocess khớp train? PP1: `extract_spatial_lbp(arr)` cùng hàm với training, `metric`/`k` đọc từ npz (k=1, chi2). Khớp. PP2: `ToTensor+Normalize(mean,std)` với mean/std lưu trong ckpt: khớp. PP3: `Resize(224, bilinear) -> Grayscale(3) -> ToTensor -> Normalize(ImageNet)`: khớp `NEUResNetDataset`. Khác nhỏ: demo luôn `Image.convert("L").resize((200,200), BILINEAR)` trước (no-op với ảnh 200x200 nhưng ảnh upload lớn sẽ bị nội suy khác distribution train). [verified bằng đọc mã; PP2/PP3 chưa chạy được nên chưa kiểm số]
- Số gõ tay trong demo: không có số liệu kết quả; chỉ độ trễ đo lúc chạy (`ms` đo trong request, một lần, không warm-up, bao gồm vẽ Grad-CAM với PP3), nên KHÔNG so được với bảng latency (CPU batch1 1-thread) trong slide. Cần ghi rõ khi trình bày.
- Ảnh mẫu demo: ảnh test đầu tiên của mỗi lớp (`iloc[0]`). Dùng ảnh test để demo là chấp nhận được (không tune), nhưng 1 ảnh/lớp không đại diện; PP1 sai ~10% nên có thể gặp ngay ca sai.
- Trước khi trình bày: PP1 trả `prob` one-hot (mục 3.2 F).
- Grad-CAM trong demo dùng `register_full_backward_hook` trên `layer4`: tôi không chạy được, không biết có lỗi inplace-ReLU hay không. [hypothesis: chưa kiểm]

## 5. Toàn vẹn dataset

- `kaggle_dataset/dataset-metadata.json`: `title` có; `id` còn placeholder `"your-kaggle-username/neu-cls-cs231-protocol"` (chưa publish được); `licenses: other`; `isPrivate: true`. Thiếu `subtitle`/`description`, KHÔNG ghi nguồn và trích dẫn Song & Yan 2013; không ghi bản gốc lấy từ đâu. SP §1 gợi ý private vì quyền phân phối lại chưa rõ: họ đã làm đúng điều đó. Nên bổ sung nguồn + trích dẫn + lưu ý license không rõ. [verified]
- `manifest.csv`: 1800 dòng dữ liệu (1801 gồm header), 1799 sha256 duy nhất, 1 nhóm trùng `dup_1` = {`Pa_101.bmp`, `Pa_105.bmp`}. [verified bằng đếm]
- `splits.csv`: cả hai ảnh trùng đều `split=train`, `train_25=False`, `train_50=False` (không dùng trong low-data nhỏ). Lớp Pa: train 210, val 45, test 45 (vẫn đủ 210 do ép 2 ảnh trùng vào 210 slot train). [verified]
- Ý nghĩa của hình `eda_duplicate_pair.png` (đã xem): hai ảnh giống nhau từng pixel; tiêu đề hình "Exact SHA-256 Duplicate". Điều này cho biết dataset có ít nhất 1 trường hợp một ảnh bị lưu hai lần, nên trình tự gán nhãn/đóng gói không hoàn hảo. Điều nó KHÔNG cho biết: có hay không bản gần trùng (cắt lệch vài pixel, nén lại, ảnh liên tiếp trên cùng cuộn thép). Họ chưa chạy NN/pHash. [hypothesis: tồn tại gần-trùng; chưa kiểm]
- Xử lý: ép vào train là cách đúng để tránh leak giữa tập. Hệ quả nhỏ: một mẫu được đếm 2 lần trong train (KNN k=1: không ảnh hưởng nhãn, chỉ vote kép nếu k>1), không ảnh hưởng val/test. Slide nói "Phát hiện Rò rỉ Dữ liệu" (tiêu đề slide 5) hơi quá: chưa có rò rỉ nào xảy ra vì họ phát hiện trước khi chia; tiêu đề nên là "Phát hiện ảnh trùng".
- Tôi không có ảnh trong repo nên không tự kiểm lại sha256 hay chạy near-dup được.

## 6. Việc cần làm tiếp (ưu tiên)

P0 (không có thì không có đồ án):
1. Chạy PP2 và PP3 thật trên Kaggle, đưa `preds_{val,test}.csv`, `ablation_val.csv`, `low_data.csv`, `*.pth` vào `H/results/`; lưu output notebook (hiện rỗng). Chạy lại `benchmark_latency.py` (+ in CPU model, đo trên nhiều ảnh, không phải 1 ảnh).
2. Chạy DL >=3 seed; báo mean +- std. Bổ sung Wilson/bootstrap CI cho mọi mô hình và McNemar exact (có Holm) cho từng cặp; không viết "tốt nhất" nếu p>0.05.
3. Error analysis bằng ảnh: in 28 ảnh PP1 sai (Sc->In 14, Pa->Cr 9...), xem bằng mắt, kèm láng giềng gần nhất của KNN; xem ảnh nào cả 3 phương pháp đều sai, ảnh nào chỉ một phương pháp sai.
4. Sửa các claim ở mục 3.2 A, C, D, E, G, H, I trước khi nộp slide.

P1:
5. Robustness chung (độ sáng/gamma, Gaussian noise, blur) cho cả 3 phương pháp; tham số cố định trước khi chạy. Đây là chỗ LBP có lý thuyết mạnh nhất; kiểm cả khi nó thua.
6. Low-data: thêm mốc 10%, lặp >=3 lần rút mẫu, có đường cho cả 3 phương pháp, nói rõ có/không tune lại ở từng mốc.
7. Near-duplicate check thật (pHash + NN trên feature, ngưỡng đặt trước, xem top-20 cặp). Báo cáo acc có/không các ảnh test gần-trùng nếu có.
8. Ablation PP1 tách yếu tố: chi2 vs L2 tại cùng k; global vs spatial tại cùng metric (đặc biệt global + chi2); cùng k. Hiện chưa trả lời được "lưới có ích không".
9. Làm rõ giả thuyết ghi trước (file `hypotheses.md`): ghi lại kỳ vọng từng phương pháp rồi đối chiếu kết quả, đặc biệt các dự đoán sai.
10. Chốt mức công bằng: cùng chọn theo val cho cả 3 nhánh; ghi bảng aug/optimizer/độ phân giải; nếu giữ ResNet-18 không CBAM thì thêm ablation scratch-ResNet-18 vs custom CNN để tách "pretrain" khỏi "kiến trúc".

P2:
11. Sửa layout slide 4, 6, 7; bỏ backtick trong `.tex`; thêm slide tài liệu tham khảo; đặt tiêu đề slide 5 lại.
12. `requirements.txt`, bỏ đường dẫn tuyệt đối, sửa `candidates[0]` (chọn thư mục chứa `splits.csv`); điền `dataset-metadata.json` (nguồn, trích dẫn); cập nhật README.
13. Cập nhật demo để ẩn bar prob khi one-hot; hiển thị rõ model nào đang tải; nhắc latency demo khác latency bảng.
14. Kiểm tương đương LBP tự cài với `skimage.feature.local_binary_pattern` (method="nri_uniform" và cách xử lý biên/ordering bit), viết test nhỏ.

## 7. 10 câu hỏi vấn đáp mà bài này chưa trả lời được

1. "Phương pháp nào tốt nhất trên NEU-CLS và chênh lệch có ý nghĩa thống kê không?" (Chưa có PP2/PP3; chưa có CI/McNemar.)
2. "Tại sao LBP+KNN nhầm Scratches thành Inclusion tới 14/45 ảnh và Patches thành Crazing 9/45? Cho xem ảnh." (Không có error analysis; slide lại nêu cặp Cr vs RS mà dữ liệu bác bỏ.)
3. "Bảng ablation cho thấy Global LBP (59-d) đạt val 91.04% > Spatial tuned 90.60%. Vậy thêm lưới 4x4 có ích gì? Sao chọn bản spatial?" (Mục 3.2 D, E.)
4. "Bạn bảo 'Chi-Square chuyên cho histogram' nên tốt hơn. Dòng đó đổi cả k và metric; bạn tách ảnh hưởng thế nào?" (Chưa tách.)
5. "k=1 có nghĩa là xác suất demo luôn 100%; calibration/độ tin cậy ở đâu?" (Prob one-hot.)
6. "Mô hình pretrained có thật sự tốt hơn khi dữ liệu ít không? Mốc 10% đâu?" (Chưa chạy; thiếu 10%; 1 lần rút mẫu.)
7. "Custom CNN hơn/thua ResNet-18 là do pretrain, do kiến trúc, hay do độ phân giải/optimizer/augmentation khác nhau?" (Confound, mục 1 hàng 3, mục 2.)
8. "Mô hình có bền với thay đổi độ sáng/nhiễu/mờ không? LBP bất biến sáng đơn điệu thì thực nghiệm có chứng minh không?" (Không có robustness.)
9. "Tập 270 ảnh: khoảng tin cậy của 89.6% là bao nhiêu? DL chạy mấy seed? Có ảnh gần trùng giữa train và test không?" (Không CI, 1 seed, không near-dup.)
10. "Tự cài LBP của bạn có đúng không so với thư viện? Border/padding xử lý ra sao, tại sao 59 bin, tại sao uniform bất biến xoay không?" (Không có đối chiếu skimage; slide chỉ nêu 59 bin và "bất biến sáng đơn điệu".) Thêm nhóm: "Demo chạy mô hình nào? Latency demo khác bảng latency vì sao?"

## 8. Claim yếu nhất của chính tôi

- Yếu nhất: mục 5, "gần-trùng có thể tồn tại" và mục 3.2 C, "Cr vs RS bị dữ liệu bác bỏ". Claim C chỉ dựa vào PP1 (một phương pháp, một split, 28 lỗi); không loại trừ rằng Cr/RS là cặp khó với CNN. Claim gần-trùng là hypothesis, tôi không có ảnh để chạy.
- Thứ hai: kết luận "chọn không theo quy tắc val-F1" (mục 3.2 E) dựa trên việc tôi đọc code tune nằm trong nhánh spatial; tôi không chạy lại. Tôi cho rằng đúng vì `ablation_val.csv` dòng 2 > dòng 4, nhưng chưa biết ý định tác giả.
- Thứ ba: các nhận xét về độ tái lập (Kaggle `candidates[0]`, Grad-CAM hook) là suy luận từ mã, không chạy.
- Tôi không kiểm tính đúng của chính LBP, KNN, `compute_metrics`; ngoài phạm vi (agent khác).
