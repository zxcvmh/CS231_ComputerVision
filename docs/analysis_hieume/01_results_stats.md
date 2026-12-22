# Phân tích kết quả & thống kê – neucls_hieume (chỉ có PP1: Spatial LBP + KNN)

Phạm vi: chỉ đọc `results/`, `kaggle_dataset/splits.csv`, `slides/generated_metrics.tex`, notebook/script (để biết quy trình chọn cấu hình). Không retrain, không sửa thư mục gốc. Script tính lại: `/tmp/claude-1000/s/915278989468/scratchpad/a.py` (chạy bằng venv CS221 vì `python3 -I` hệ thống không có pandas).
Nhãn độ tin cậy: **[tính lại]** = tự chạy lại từ preds; **[giả thuyết]** = chưa kiểm chứng.

## 0. Điều kiện tiên quyết: chỉ có MỘT method

- `summary_table.csv`: PP2, PP3 = "Pending Kaggle", ô số trống. `results/` chỉ có thư mục `pp1_lbp_knn/`. -> **Không có preds của PP2/PP3, nên KHÔNG thể làm McNemar, không thể nói method nào hơn method nào.** Mọi so sánh giữa 3 method trong slide/figure hiện là khoảng trống (`confusion_matrices_3methods.png`, `comparison_macro_f1.png` có 2/3 panel rỗng). Bất kỳ số PP2/PP3 nào xuất hiện sau này mà không kèm preds_test.csv chỉ là "lời khai", không kiểm chứng được. [tính lại: đã liệt kê file]
- Không có `docs/hypotheses.md` và `docs/theory/` trong `/home/zxcvmh/Projects/CS231/docs/` (chỉ có `shared_protocol.md`, `slides/`). Nên chưa thể "đóng vòng" dự đoán; mục 7 ghi các dự đoán ngầm của plan và kết quả.
- Không có ảnh gốc `.bmp` trên máy này (`find / -name Sc_53.bmp` rỗng) nên **không xem được ảnh lỗi**; mục lý thuyết lỗi là giả thuyết.

## 1. Tính lại số chính

| Claim | Bằng chứng | Độ tin cậy |
|---|---|---|
| Test acc = 242/270 = 89.63% khớp `summary_table.csv`, slide `\ppOneAcc`, figure | tự tính từ `preds_test.csv`: 242/270 | tính lại |
| Macro-F1 test 0.8936, macro-P 0.9108, macro-R 0.8963 khớp bảng | tính lại bằng sklearn | tính lại |
| Val macro-F1 0.9060, val acc 245/270 = 90.74% khớp | tính lại | tính lại |
| Test = 270 dòng, 45/lớp, tập filename khớp 100% `splits.csv` (không thiếu, không thừa, không trùng), `y_true` khớp `label` trong splits | merge outer: 270 both, 0 lệch | tính lại |
| `is_exact_dup`: chỉ cặp `Pa_101/Pa_105` (sha256 trùng), cả hai nằm trong train; manifest không có nhóm trùng nào khác | `manifest.csv` groupby sha256 | tính lại (chỉ trùng EXACT; near-duplicate/NN-feature chưa kiểm, CLAUDE.md yêu cầu cả hai) |
| Slide ghi macro-F1 89.36%; figure `comparison_macro_f1.png` gắn nhãn "89.36% (242/270)" | 89.36 là macro-F1, 242/270 là số ảnh đúng (accuracy). Nhãn trộn hai độ đo (lỗi trình bày nhỏ, số đều đúng) | tính lại |

Per-class test (P / R / F1) [tính lại]:

| Lớp | P | R | F1 |
|---|---|---|---|
| Cr | 0.818 | 1.000 | 0.900 |
| In | 0.754 | 0.956 | 0.843 |
| Pa | 0.947 | 0.800 | 0.867 |
| PS | 1.000 | 0.978 | 0.989 |
| RS | 0.978 | 1.000 | 0.989 |
| Sc | 0.967 | 0.644 | 0.773 |

## 2. Khoảng tin cậy (n = 270)

- Accuracy test 242/270: Wilson 95% = [85.4%, 92.7%]; Clopper-Pearson = [85.4%, 93.0%]; bootstrap percentile = [85.9%, 93.0%]. Rộng ±3.7pp. [tính lại]
- Bootstrap trên n = 270 cho kết quả gần CP ở đây (acc ~90% không sát 100%), nhưng với PP3 nếu đạt ~99% thì bootstrap sẽ suy biến (có thể ra [100%,100%] khi 0 lỗi); phải dùng Wilson/CP. Khuyến nghị: báo Wilson/CP làm chính.
- Val 245/270: Wilson [86.7%, 93.6%]. Val vs test chênh 1.1pp (3 ảnh) -> không phân biệt được; không thấy dấu hiệu overfit chọn cấu hình ở mức phát hiện được.
- Hệ quả: so với "khoảng tham khảo LBP+KNN ≈ 88–95%" (CLAUDE.md) kết quả nằm trong khoảng, nhưng khoảng đó chưa kiểm chứng và khác protocol, nên không dùng để nói "tốt/xấu".

## 3. Ablation (`ablation_val.csv`) – chọn trên val hay test?

Quy trình (đọc notebook cell 3-4): ablation và tuning (3 metric × 5 k = 15 config) đều tính trên **val**, chọn max val macro-F1, rồi chấm test đúng một lần (cell 4). Không thấy test bị dùng để chọn. **Chọn trên val: đúng.** [tính lại + đọc code; không xác minh được log "chạm test một lần" vì không có log]

Val accuracy (đếm ảnh, Wilson 95%, n=270):

| Config | Val acc | #đúng | Wilson 95% |
|---|---|---|---|
| 1 gray hist 32 bin, k5, L2 | 78.1% | 211 | [72.8, 82.7] |
| 2 global LBP 59 chiều, k5, L2 | 91.1% | 246 | [87.1, 94.0] |
| 3 spatial 4x4 (944 chiều), k5, L2 | 83.7% | 226 | [78.8, 87.6] |
| 4 spatial 4x4 tuned (k1, chi2) | 90.7% | 245 | [86.7, 93.6] |

Kết luận từng bước (so sánh unpaired Fisher exact vì không có preds val của config 1-3 để làm McNemar; Fisher bảo thủ hơn McNemar nên p thật có thể nhỏ hơn):

1. **Gray hist -> global LBP: +13.0pp, Fisher p = 4e-5. Hiệu ứng thật.** LBP vượt histogram xám rõ rệt. [tính lại]
2. **Global LBP -> spatial 4x4 (cùng k5, L2): -7.4pp (246 -> 226), p = 0.013. Spatial TỆ HƠN global dưới L2.** Đây là kết quả âm, và slide/narrative "Spatial LBP" làm tên method nhưng ablation của chính họ không ủng hộ lưới 4x4 giúp ích. [tính lại]
3. Spatial tuned (chi2, k1) vs global L2: 245 vs 246, p = 1.0 -> **không phân biệt được**. Vậy toàn bộ phần "nhảy" từ 83.7 lên 90.7 của bậc 4 đến từ đổi metric/k, không phải từ lưới; và nó chỉ bằng global-LBP chưa tune.
4. **Ablation bị confound:** global LBP chỉ chạy một config (k5, L2), chưa thử chi2/k1/k khác; spatial được tune 15 config. So sánh "global vs spatial" vì thế không công bằng; khả năng global + chi2 còn cao hơn là không loại trừ được. Không thể kết luận "spatial LBP là đóng góp chính". Chưa có ablation P/R, uniform vs non-uniform, kích thước lưới (chỉ 4x4) như CLAUDE.md đề xuất.
5. Tuning 15 config trên val 270 ảnh với 1 seed: chọn k=1 có thể chỉ là nhiễu (val acc cho các config top thường chênh vài ảnh; không có bảng 15 config được lưu, chỉ lưu config thắng -> không đánh giá được mức chênh với runner-up). k=1 làm `prob_*` chỉ 0/1 (kiểm tra: giá trị prob duy nhất = {0,1}) nên không thể tính ROC/calibration/top-k, và tie-breaking không tồn tại. [tính lại]
- Giả thuyết giải thích (2): dưới L2, histogram 944 chiều bị chi phối bởi các bin lớn (pattern 'phẳng', uniform 0/8 bit), lưới làm tăng nhiễu thống kê vì mỗi ô chỉ 50x50 = 2500 pixel chia 59 bin; chi2 chuẩn hoá theo (x+y) nên bù. [giả thuyết, chưa kiểm]
- Giả thuyết giải thích (1): histogram xám bỏ mọi thông tin không gian/hình dạng và chịu độ sáng; LBP bất biến thay đổi độ sáng đơn điệu và mã hoá micro-texture. [giả thuyết nhất quán với lý thuyết, nhưng không có thí nghiệm riêng tách độ sáng]

## 4. Low-data (`low_data.csv`)

| Train | n | Test acc | #đúng | Wilson 95% |
|---|---|---|---|---|
| 25% | 312 | 84.8% | 229 | [80.0, 88.6] |
| 50% | 630 | 88.1% | 238 | [83.7, 91.5] |
| 100% | 1260 | 89.6% | 242 | [85.4, 92.7] |

- Xu hướng đơn điệu nhưng **không có ý nghĩa thống kê**: 25% vs 100%: +4.8pp, Fisher p = 0.12; 25% vs 50%: p = 0.31; 50% vs 100%: +1.5pp, p = 0.68. CI chồng lên nhau mạnh. [tính lại]
- Chỉ 1 realization của tập con (nested, `train_25` ⊂ `train_50`, 52/105 ảnh mỗi lớp, cân bằng - đã kiểm), 1 seed, không std. Không kết luận được "LBP+KNN nhạy/không nhạy với dữ liệu ít" vì không có đối chứng PP2/PP3 (figure `low_data_comparison.png` tên "Comparison" nhưng chỉ có 1 đường; trục y 50-100 làm đường trông phẳng). Với KNN ít ảnh không "huấn luyện" nên trực giác "KNN tốt khi ít dữ liệu" chỉ là giả thuyết.
- Cấu hình (k=1, chi2) được chọn trên train full rồi dùng nguyên cho 25/50%; test chỉ được báo cáo chứ không dùng chọn -> không leakage, nhưng k tối ưu có thể khác với ít dữ liệu hơn (chưa tune lại).
- Số low-data dựa trên test (không phải val). Chấp nhận được vì chỉ báo cáo, nhưng nghĩa là test đã được chấm 3 lần (không phải "một lần") - lệch với giao thức "chạm test đúng một lần". Ba lần đều dùng cùng config nên không gây overfit lựa chọn, chỉ là vi phạm câu chữ. [tính lại từ notebook cell 4]

## 5. Phân tích lỗi (chỉ từ preds, không xem được ảnh)

Test: 28 lỗi. Cặp nhầm (true -> pred) [tính lại]:

| Cặp | Test | Val |
|---|---|---|
| Sc -> In | 14 | 10 |
| Pa -> Cr | 9 | 13 |
| còn lại (In->Pa, In->Sc, PS->Pa, Sc->Cr, Sc->RS) | 1 mỗi cặp | In->Sc: 2 |

- **Hai cặp chiếm 23/28 lỗi test (82%) và 23/25 lỗi val (92%).** Cùng cặp ở val và test -> lỗi mang tính hệ thống (cấu trúc lớp), không ngẫu nhiên. (Lưu ý val/test không độc lập về chọn config, nhưng cặp lỗi không bị chọn.)
- Cr, RS: recall 100% val và test, PS ≈ 100% -> lớp có texture đặc trưng lặp (Cr crazing = mạng nứt, RS rolled-in scale, PS pitted surface = vô số hố nhỏ) được LBP bắt tốt. Giả thuyết nhất quán với "LBP là bộ mô tả micro-texture".
- **Sc (scratches) recall 64.4% (29/45) là yếu nhất.** 14/16 lỗi Sc đi vào In (inclusion). Hypothesis (chưa kiểm chứng): vết xước là cấu trúc mảnh, dài, định hướng; LBP 3x3 bán kính 1 chỉ thấy cạnh cục bộ và histogram trong ô 50x50 làm mất thông tin hình học toàn cục (độ dài/hướng), còn In cũng là vệt tối kéo dài với cạnh tương tự -> hai lớp có histogram local-pattern gần nhau. Kiểm chứng đề xuất: xem ảnh các file lỗi (Sc_183, Sc_53, Sc_8, Sc_197, Sc_169, Sc_206, Sc_232, Sc_37, Sc_150, Sc_6, Sc_15, Sc_32, Sc_9, Sc_167) và thử thêm đặc trưng định hướng (HOG/Gabor) hoặc LBP R lớn.
- **Pa -> Cr (9/45; val 13/45):** hypothesis: Patches là vùng đổi texture thô, tương phản thấp; trong ô nhỏ trông giống nền texture mịn của Crazing, mất ranh giới vùng. Chưa kiểm chứng. Lưu ý precision Cr thấp 0.818 và precision In 0.754 phản ánh "bể chứa" của các nhầm lẫn này: Cr và In nhận lỗi từ lớp khác.
- Tính bất đối xứng: Pa->Cr = 9 nhưng Cr->Pa = 0; Sc->In 14 nhưng In->Sc 1. Gợi ý lớp Cr, In là "hút" (vùng quyết định rộng); với k=1 nghĩa là các mẫu train Cr/In nằm dày quanh vùng Pa/Sc. [giả thuyết]
- Không tính được "ảnh tất cả method đều sai" vì chỉ có 1 method.
- Chú ý: do có Pa_101/Pa_105 trùng exact trong train, ảnh near-duplicate giữa train và test chưa được kiểm; k=1 rất nhạy với near-duplicate nên điểm 89.6% có thể bị tăng nhẹ nếu có; ngược lại lỗi tập trung ở 2 cặp khó nên không giống rò rỉ. [giả thuyết]

## 6. Latency (`latency_summary.csv`: 15.207 ms/ảnh, 1.329 MB)

Giao thức (`scripts/benchmark_latency.py`): batch 1, 1 thread (OMP/MKL/OPENBLAS=1, `torch.set_num_threads(1)`), warm-up 10, trung bình 100 lần, `perf_counter`, đo end-to-end gồm đọc ảnh + tiền xử lý + suy luận. Phù hợp với CLAUDE.md ở các điểm chính. Hạn chế:
- Chỉ 1 ảnh mẫu (test ảnh đầu tiên), lặp 100 lần -> ảnh được cache OS, không có std/phân vị; chỉ 1 số, không có độ lệch -> không nói được khác biệt nhỏ.
- Phần KNN chi2 tính trong numpy trên 1260×944 (4.5 MB) với 1 thread; dùng `argpartition` thay vì pipeline tối ưu; còn LBP viết bằng numpy. Con số phụ thuộc cách cài đặt (có thể giảm hàng chục lần nếu vector hoá/C), nên "15 ms" không nói gì về chi phí nội tại của LBP+KNN.
- **Kích thước 1.329 MB là file `.npz` nén**; thực tế `X_train` float32 = 4.54 MB trong RAM (đo từ file), và KNN cần giữ toàn bộ train set (tăng theo n). So với `.pth` CNN không nén, đại lượng "MB" không cùng nghĩa -> không so sánh công bằng. Slide cũng không có params (KNN không có params học, nên ghi "n/a" thay vì bỏ).
- Chạy trên máy nào (Windows, đường dẫn `C:\CS231`), CPU nào: không ghi trong file kết quả. Latency PP2/PP3 chưa có nên chưa có so sánh nào; khi có, mọi so sánh phải cùng máy, cùng phiên chạy. Độ tin cậy: bằng chứng chỉ từ đọc code, không chạy lại.

## 7. Đối chiếu với con số phỏng đoán trong plan

| Dự đoán (plan) | Thực tế | Kết luận |
|---|---|---|
| `Ke_hoach...md`: LBP+HOG+SVM ~90–94%; `neu_cls_project_plan.md`: LBP+GLCM+SVM ~90–95% | LBP+KNN 89.6% [85.4, 92.7] | Không bác bỏ được: nằm sát đáy khoảng, CI chứa 90–92.7. Nhưng plan là cho SVM + HOG/GLCM (khác method). Không dùng để so. |
| ResNet-18 98–99%+ ; MobileNetV2 ~98–99% | chưa có số | inconclusive (chưa chạy) |
| "Trên ảnh sạch cả 3 đều cao 93–99%" | PP1 89.6% < 93% (CI trên 92.7%) | Phần PP1 của dự đoán bị bác bỏ: CI trên 92.7% < 93%. [tính lại] |
| "LBP/HOG tụt nhanh hơn CNN khi mờ/nhiễu" (robustness) | Không có thí nghiệm robustness trong results/ | chưa kiểm |

## 8. Phát hiện & hạn chế nghiêm trọng nhất

1. **Chỉ có 1/3 method; không thể McNemar, không thể xếp hạng.** Mọi bảng/figure/slide so sánh "3 methods" là trống; mọi kết luận so sánh là chưa có. Preds của PP2/PP3 phải nộp để kiểm.
2. **Ablation tự mâu thuẫn tên method:** spatial 4x4 + L2 kém hơn global LBP 7.4pp (226 vs 246, p=0.013) và spatial tuned chỉ bằng global chưa tune (245 vs 246, p=1.0); global không được tune nên ablation confound. Slide gọi method là "Spatial LBP" nhưng dữ liệu không chứng minh lưới có lợi. (Cần kiểm tra slide có khẳng định đó; tôi không đánh giá slide.)
3. **Sc recall 64.4% (14/45 -> In) và Pa->Cr 9/45 chiếm 82% lỗi;** một kết quả 89.6% trung bình che dấu hai lớp yếu. Cộng k=1 (prob chỉ 0/1), low-data không có ý nghĩa thống kê (p=0.12), 1 seed, test được chấm nhiều lần cho low-data.

## 9. Claim yếu nhất của chính tôi

Giải thích lỗi (Sc->In do LBP 3x3 thiếu hình học toàn cục; Pa->Cr do texture) là **giả thuyết thuần lý thuyết**: không xem được ảnh (không có .bmp), không chạy thí nghiệm kiểm tra. Ngoài ra, kết luận "spatial kém global" dựa trên Fisher unpaired từ con số tổng trong `ablation_val.csv` (không có preds val của config 1-3), một giá trị p = 0.013 không hiệu chỉnh cho nhiều so sánh và một val set 270 ảnh; nên xem là dấu hiệu, không phải bằng chứng chắc.
