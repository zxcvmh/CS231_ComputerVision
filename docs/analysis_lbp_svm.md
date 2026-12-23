# Phân tích kết quả LBP + SVM (protocol A, seed 42) — 2026-12-23

Nguồn: `/home/zxcvmh/Projects/CS231/results_lbp_svm/results/pp5_lbp_svm/*.csv|json` + `results/figures/*.png`. Baseline: `CS231_ComputerVision/neucls/results/pp1_lbp_knn/preds_*.csv`. Số tính lại bằng pandas/scipy từ file preds (script scratch, không sửa file nào). Trạng thái: CHƯA qua auditor.

## Kết luận trước
1. LBP+SVM đạt 258/270 = 95.56% test (Wilson 92.39–97.44%), hơn LBP+KNN (242/270 = 89.63%) 5.9 điểm; McNemar chính xác p = 0.0037 (22 ảnh chỉ SVM đúng, 6 ảnh chỉ KNN đúng). Khác biệt này là thật ở mức protocol này, nhưng nó gộp nhiều thay đổi (classifier, kernel, lưới 2x2, sqrt) nên KHÔNG quy được cho riêng "SVM".
2. Val 98.15% vs test 95.56% (chênh 2.6 điểm = 7 ảnh). Các CI chồng nhau (val 95.7–99.2); phù hợp với optimism do chọn trong 87 cấu hình + nhiễu mẫu; chưa thấy dấu hiệu leak (chưa kiểm code ngoài những cell đã đọc).
3. Cấu hình chọn là rbf trên sqrt-histogram (Hellinger), KHÔNG phải chi2: g=2 (236 chiều), C=10, c=1. Toàn bộ 11 cấu hình trong 1 SE đều là 2x2, kernel chi2 hoặc rbf_sqrt, chênh nhau 0-1 ảnh val => chi2 vs rbf_sqrt không phân biệt được.
4. Lỗi tập trung ở cặp Inclusion <-> Scratches (7/12 lỗi). Robustness rất kém với blur (16.67% = đúng 1/6) và nhiễu (58.1% ở sigma 5; 16.67% ở sigma 20); đổi sáng/tương phản nhẹ ổn.
5. E4 bị bác về hướng (nhóm "họ hàng" thấp hơn 3.9 điểm), nhưng phép đo dHash vô hiệu về mặt hình ảnh (xem mục 6): không dùng để kết luận gì về near-duplicate.

## (1) Headline test (`test_summary.csv`)
| Metric | Giá trị |
|---|---|
| Accuracy | 258/270 = 95.56%, Wilson 95% [92.39, 97.44] |
| Macro-F1 / precision / recall | 95.54 / 95.57 / 95.56 |
| ROC-AUC OvR macro | 0.9979 (min theo lớp: In 0.9933) |
| Log-loss | 0.1223 (Platt, chỉ từ prob_*) |
| Recall | Cr 100, RS 100, Pa 97.8, PS 95.6, Sc 93.3, In 86.7 |
Latency batch1 1.61 ms (CPU, 1 thread, đặt trong cell 0; chưa kiểm cách đo gồm hay không gồm bước LBP+Gram - `latency_size.csv` chỉ ghi 1.61 ms), 459 SV, 110,634 params, 0.45 MB (float32 chỉ SV).
Ghi chú: ROC-AUC rất cao (0.998) trong khi accuracy 95.6% là bình thường vì AUC đo xếp hạng; 12 lỗi vẫn có prob đúng-lớp xếp trên các lớp khác ở nhiều ảnh. Log-loss 0.12 có Platt nội bộ 5-fold trên train.

## (2) Chọn cấu hình, 1-SE (`grid_val.csv`, `config.json`)
- Best val = 98.52% (chi2 g=2 C>=100 c=2); SE = 0.735 điểm (dùng p=best, n=270; thấp hơn "~1.8" trong ghi chú ghi trước, vì p gần 1). Ngưỡng = 97.78%.
- 11/87 cấu hình đạt ngưỡng (tất cả g=2, 236 chiều). Chọn rbf_sqrt C=10 c=1 (val 98.15%, 459 SV) vì kernel rbf_sqrt đứng trước chi2 trong thứ tự "đơn giản". chi2 C=10 c=1 cũng 98.15%.
- Ngưỡng dao động mỏng: rbf (không sqrt) đạt 97.78% (= 0.977778), thua ngưỡng 0.977833 chỉ 5e-5 (do SE tính theo best). Nếu SE chỉ lớn hơn chút, rbf và nhiều chi2 c=0.5 sẽ lọt vào và rbf thường sẽ được chọn. Quy tắc 1-SE cho kết quả hợp lý nhưng không ổn định ở mép; toàn bộ plateau 97.4–98.5% chỉ cách nhau 1–3 ảnh val.
- Độ phân tán lưới: stage 3 trung vị 95.6%, nhưng chủ yếu do C nhỏ (C=0.1: 65–87%); với C>=10 và c>=0.5 mọi giá trị nằm 95.9–98.5% (khoảng 7 ảnh). Nghĩa là SVM nhạy với C (C<=1 rõ ràng tệ), nhưng trong vùng C>=10 chênh là nhiễu.
- Hạn chế thiết kế (nêu trong notebook): g và sqrt chọn bằng chi2 ở C=10 c=1 trước khi thử rbf; không có g=3 trong lưới (g thử: 1,2,4,5).

## (3) Đối chiếu dự đoán `docs/hypotheses.md`
| Mã | Dự đoán | Kết quả | Phán quyết |
|---|---|---|---|
| E1 | chi2 >= rbf_sqrt > rbf > linear, chi2 hơn Euclid 1–4 điểm | g=2, best val: chi2 98.52, rbf_sqrt 98.15, rbf 97.78, chi2_sqrt 97.78, linear 91.48 | Thứ tự đúng nhưng chỉ linear thấp hơn thật (6.3–7 điểm, ~17–19 ảnh). chi2 vs rbf = 0.74 điểm (2 ảnh), dưới 1 SE: không kết luận được; phần "chi2 hơn Euclid 1–4 điểm" KHÔNG đạt. Phán quyết: INCONCLUSIVE cho chi2 vs rbf; linear thua: CONFIRMED |
| E2 | tăng đến 4x4 rồi bão hòa/giảm ở 5x5 | chi2 C=10 c=1: 1x1 96.67, 2x2 98.15, 4x4 96.30, 5x5 96.30 | SAI về hướng: đỉnh ở 2x2, 4x4 thấp hơn 1.85 điểm (5 ảnh, ~2.5 lần SE 0.74 điểm, nhưng chỉ một cặp C,c); 5x5 = 4x4. Không có g=3. REFUTED (độ lớn nhỏ, 1 cấu hình C,c) |
| E4 | nhóm có họ hàng cao hơn >= 3 điểm | họ hàng 63/68 = 92.65% vs không 195/202 = 96.53% (ngược dấu, -3.9); Fisher p = 0.18 | REFUTED về hướng nhưng không đáng tin vì đo sai (mục 6); INCONCLUSIVE về bản chất |
| vs KNN | +2–5 điểm, McNemar có thể không đạt p<0.05 | +5.93 điểm, p = 0.0037 | Hướng đúng; độ lớn vượt cận trên; ý "chưa chắc có ý nghĩa" SAI (có ý nghĩa) |
| E6 | chưa làm | - | Không đánh giá |

## (4) Phân tích lỗi (12 lỗi, `errors_test.csv`, `figures/error_gallery.png`, `confusion_lbp_svm.png`)
Ma trận nhầm (hàng=thật): In: 39 đúng, ->Pa 2, ->Sc 4; Sc: 42 đúng, ->In 3; Pa->Cr 1; PS->Pa 1, ->In 1.
- In<->Sc: 7/12 lỗi. In_8, In_6, In_9 là chuỗi vệt tối nằm ngang, mảnh, kéo dài (giống vết xước ở mức pixel lân cận); Sc_232/Sc_32/Sc_95 là vệt sáng/tối thẳng đứng hẹp trên nền tối. Giả thuyết (chưa kiểm): LBP R=1 chỉ mã hóa cạnh/vệt cục bộ 3x3, lưới 2x2 pooling thô nên mất hình dạng toàn cục (độ dài, số lượng, kích thước vệt); hai lớp này có histogram cạnh cục bộ tương tự. Lưu ý: lỗi In->Sc có prob_5 0.65–0.83 (tự tin).
- In->Pa (In_240, In_137): nền ồn/hạt, vệt nhỏ dọc; giả thuyết: texture nền chi phối histogram. Pa_85 -> Cr: ảnh nhiễu hạt mịn nên hợp với Crazing (giả thuyết).
- Nhãn có thể nhập nhằng (chưa kiểm): In_137, Sc_232 trông mơ hồ bằng mắt. Chưa có xác nhận người gán nhãn.
- Ảnh cả SVM và KNN đều sai: 6 (mới chỉ có 2 method; chưa có CNN/modern để xác định "ảnh khó với mọi method"). SVM sai mà KNN đúng: 6; KNN sai mà SVM đúng: 22 (mục 8).
- KNN sai lớn ở Sc->In 14 và Pa->Cr 9, SVM sửa gần hết; nhưng SVM tệ hơn KNN ở In (39/45 vs 43/45): lưu ý cuộc "thắng" không đồng đều giữa các lớp.

## (5) Robustness (`robustness.csv`; `eval_utils.corrupt`: float -> clip -> round -> uint8)
| Biến đổi | Acc | CI |
|---|---|---|
| clean | 95.56 | 92.4–97.4 |
| brightness -20 / +20 | 95.56 / 94.81 | |
| brightness -40 / +40 | 89.63 / 90.37 | 85.4–92.7 / 86.3–93.3 |
| contrast 0.75 / 0.5 | 94.44 / 75.93 | 91.0–96.6 / 70.5–80.6 |
| noise sigma 5/10/20 | 58.1 / 36.7 / 16.7 | |
| blur sigma 1/2/3 | 16.67 (đều) | 12.7–21.6 |
- Clean trong robustness = 258/270 = preds_test (khớp).
- Claim "bất biến đơn điệu": đúng một phần. Cộng/nhân dương là biến đổi tăng chặt, nhưng uint8 làm tròn/clip tạo hòa; LBP dùng `>=` nên bit đổi. Tôi đo trên 270 ảnh test: cộng +-40 clip 3.7–9.8% pixel (38–62% ảnh có ít nhất 1 pixel bị clip); contrast 0.5 làm số mức xám khác nhau mỗi ảnh giảm 155 -> 79 và tỷ lệ cặp ngang bằng nhau tăng 10.6% -> 21.8%. Ca +-20 gần như không đổi (clip 0.5% ở -20), ca +-40 và contrast 0.5 giảm - nhất quán với cơ chế "hòa/clip" (giả thuyết tương quan, không có thí nghiệm kiểm soát; chưa tách riêng clip vs rounding).
  Không thể chạy McNemar cho robustness vì không có preds từng ảnh dưới corruption; sụt 5.9 điểm ở +-40 có CI chồng clean nên chỉ là xu hướng (chưa kiểm), contrast 0.5 (-19.6) và noise/blur là thật.
- Blur và noise không phải biến đổi đơn điệu; chúng phá cấu trúc cục bộ. Blur cho đúng 45/270 = 1/6 ở mọi sigma, nhất quán với việc mô hình dự đoán một lớp duy nhất (giả thuyết, chưa kiểm vì không có preds). Giải thích khả dĩ: làm mờ => hàng xóm gần như bằng tâm/đơn điệu, phân bố mã uniform dồn vào vài bin, rất khác train (chưa kiểm). Noise làm các pixel lân cận mọi hướng ngẫu nhiên => mã non-uniform + histogram phẳng. Mô hình train sạch, không augmentation, nên không đáng ngạc nhiên; nhưng blur sigma=1 đã về chance là nghiêm trọng - cần so với KNN/CNN trước khi nhận định "LBP yếu".

## (6) Near-duplicate E4 (`near_dup_flags.csv`, `e4_relatives_vs_not.csv`, `near_dup_pairs.png`)
- dHash 8x9 (64 bit), ngưỡng Hamming <= 6. 517/1800 ảnh bị gắn near_dup (480 có relative_in_train). Cột cross_class (hàng xóm gần nhất bất kỳ khác lớp) = 1133/1800 nên bản thân nó không đo "trùng"; chưa thống kê cross_class riêng cho các cặp ham<=6 (chưa kiểm).
- Xem `near_dup_pairs.png`: 8 cặp "ham 0" gần nhất, chỉ 1 cặp (cột 3) thực sự giống hệt; các cặp còn lại là ảnh khác nhau về hình dạng/nội dung. dHash trên ảnh 200x200 nền mịn tối thấp độ phân biệt, nên "họ hàng" trong 480 ảnh chủ yếu là sai.
- Kết quả: có họ hàng 63/68 (92.65%, Wilson 83.9–96.8), không có 195/202 (96.53%, 93.0–98.3); chênh -3.9; Fisher p = 0.18. 12 lỗi: 5 ở nhóm "họ hàng", 7 ở nhóm còn lại. Công suất rất thấp (5 và 7 lỗi); không thể bác hay xác nhận claim hsuhas154. Kết luận: KHÔNG dùng E4 làm bằng chứng trong báo cáo, trừ như ví dụ "dHash toàn ảnh không đủ". Kiểm near-dup thực sự cần phương pháp khác (chưa làm).

## (7) Learning curve (`low_data.csv`, val; cấu hình cố định từ full train)
| train | val acc | CI |
|---|---|---|
| 25% (312) | 92.59 | 88.8–95.2 (CI của ước lượng, theo notebook) |
| 50% (630) | 95.56 | 92.4–97.4 |
| 100% (1260) | 98.15 | 95.7–99.2 |
Tăng đơn điệu, chưa bão hòa; chênh 25% vs 100% (5.6 điểm) rõ, các bước liền kề chồng CI. Hạn chế: đo trên val (đã dùng để chọn cấu hình, lạc quan), một lần lấy mẫu con, siêu tham số không tune lại cho tập nhỏ. Dùng để nói "thêm dữ liệu có thể giúp", chưa kiểm cách lấy mẫu con có stratified không.

## (8) So với LBP+KNN (preds_test.csv cả hai, thứ tự filename khớp)
| | SVM đúng | SVM sai |
|---|---|---|
| KNN đúng | 236 | 6 |
| KNN sai | 22 | 6 |
McNemar chính xác hai phía: n=28 cặp bất đồng, p = 0.0037 (một cặp so sánh, không cần Holm). Val: KNN 90.74% vs SVM 98.15%. Giới hạn: so cấu hình khác nhau toàn bộ (đặc trưng KNN cũ chưa kiểm lưới/chuẩn hóa nào), nên đây là so "pipeline", không phải so "SVM vs KNN". Bootstrap CI của hiệu: chưa tính.

## (9) Cờ cảnh báo / việc auditor cần kiểm
- predict vs argmax(prob) khác nhau: val 1, test 4. Nếu dùng argmax, test = 256/270 (94.81%) thay vì 258 (chênh 2 ảnh, không đáng kể); quy tắc `predict` đã khóa trước khi chạy => hợp lệ, nhưng nên nêu trong báo cáo. Sc_232 đúng với argmax nhưng sai với predict.
- Test chỉ chạm một lần: notebook có `assert not preds_test.csv.exists()`, nhưng robustness/near-dup/latency là báo cáo; cần xác nhận cell 4 chạy trước mọi cell đụng test và config không đọc test. Chưa kiểm bản chạy Kaggle thực tế, chỉ đọc code.
- Selection optimism (val 98.15 vs test 95.56): bình thường, nhưng báo cáo nên đưa test làm số chính.
- Ghi chú trước chạy nói 1 SE ~1.8 điểm; thực tế dùng 0.74 điểm (p-dependent) => ngưỡng chặt hơn dự kiến (nên ghi chú, vì không đổi kết quả chọn: 11 cấu hình vẫn cùng nhóm).
- Kernel chọn khác tên "chi2" trong tiêu đề giả thuyết: báo cáo phải gọi đúng "RBF trên sqrt-histogram (Hellinger)".
- Cần auditor tái tính: McNemar, Wilson, F1, AUC, log-loss từ preds; so sánh cài đặt LBP với `skimage` (đã có trong config, chưa thấy đối chiếu số); xác nhận ảnh trùng sha256 Pa_101/Pa_105 không ở test; xác nhận KNN dùng chung splits.csv và cùng 270 filename (đã khớp thứ tự).
- Claim yếu nhất của tôi: giải thích cơ chế (LBP cục bộ -> nhầm In/Sc; blur sụp về 1 lớp; clip/ties gây sụt ±40). Đều là giả thuyết, chưa có thí nghiệm kiểm soát. Thứ hai: kết luận E2 "REFUTED" dựa trên 1 cặp (C=10,c=1) và chênh 5 ảnh val.
