# Nghiên cứu LBP + SVM trên NEU-CLS

Nhãn: **[Đã kiểm]** = tôi đã mở nguồn/ chạy lệnh nhẹ và thấy đúng; **[Chưa kiểm]** = nghe từ snippet/ kiến thức chung/ nguồn thứ cấp, hoặc suy luận của tôi.
Không có số nào dưới đây là kết quả chạy của dự án; mọi "dự đoán" là giả thuyết cần kiểm.

## 0. Tóm tắt các điều chỉnh quan trọng

1. **Luo et al. IEEE Access 2019 (SDLBP) KHÔNG dùng NEU-CLS.** Bài đó dùng Outex và Dragon (18 lớp), bộ phân loại là NNC (không phải SVM), 0 lần nhắc "NEU" trong PDF. [Đã kiểm: pdftotext bản UHRA, grep "NEU" = 0]. Bài của Luo dùng NEU với chia 50/50 là **GCLBP, IEEE Trans. Instrum. Meas. 68(3):667-679, 2019** (DOI 10.1109/TIM.2018.2852918). Nên trích đúng bài.
2. **Số "LBP ~95-99%" trong văn liệu dùng chia ngẫu nhiên 50/50 + LBP đa tỉ lệ + NNC chi-square**, không phải LBP đơn tỉ lệ (8,1). Chênh với 89.63% (LBP+KNN của bạn) có thể do: đa tỉ lệ, protocol, và (nếu repo bên dưới đúng) rò rỉ gần trùng. Không so trực tiếp được.
3. **Gần trùng**: repo hsuhas154 báo 248 *nhóm* (không phải 248 ảnh/cặp) chứa 1583/1800 ảnh của **NEU-CLS**. Là repo cá nhân, không bình duyệt, không nêu ngưỡng. Xem mục 5; nếu đúng thì `splits.csv` ngẫu nhiên của ta cũng rò rỉ.
4. Val 270 ảnh: SE của accuracy tại 90% = sqrt(0.9*0.1/270) = 1.8%. Chênh < ~2-3% giữa các cấu hình là nhiễu. [Đã kiểm: tính toán.]

## 1. Các bài chia 50/50 (và 80/20) thật sự làm gì

| Bài | URL | Chia | Val? | Lặp | Độ đo / số | Tham số LBP/SVM |
|---|---|---|---|---|---|---|
| Huang et al. 2020, *A Compact CNN for Surface Defect Inspection*, Sensors 20(7):1974 | https://pmc.ncbi.nlm.nih.gov/articles/PMC7180441 | Ngẫu nhiên 150 train / 150 test mỗi lớp (50/50) | Không (NEU) | Không thấy báo lặp/ phương sai: 1 lần chia | Accuracy; model của họ 100% (tăng cường mỗi lớp lên 9000 ảnh); bảng so sánh gồm SCN+SVM 98.60, Decaf+MLR 99.27, WRN 99.89 | **Không có LBP** trong so sánh NEU. Không liên quan trực tiếp LBP+SVM. [Đã kiểm] |
| Luo et al. 2019, *GCLBP for Time-Efficient Steel Surface Defect Classification*, IEEE TIM 68(3) | trang: https://uhra.herts.ac.uk/id/eprint/7330/ ; PDF: https://uhra.herts.ac.uk/id/eprint/7330/1/sun_aam.pdf | **Ngẫu nhiên 150/lớp để train, phần còn lại test** (50/50) | Không nêu | **Không thấy nêu số lần lặp ở phần NEU** [Chưa kiểm hoàn toàn] | TPR (%) = accuracy cân bằng lớp: ICLBP_S/C 97.09; ICLBP_S/M/C 98.81; ICNLP_S/M/C 99.11; baseline CLBP_S/M/C 97.21, LBP/VAR 95.21, DLBP 94.32, LTP 95.89, CNLP 98.33, AECLBP 98.11 (bản cài lại của họ) | **NNC chi-square** (không SVM). Baseline dùng riu2 đa tỉ lệ (8,1)+(16,2)+(24,3), chiều đặc trưng 864 (LBP/VAR) đến 5832 (CLBP); ICLBP dùng (8,1)+(8,3)+(16,4), 702-1800 chiều. Thời gian phân loại 17-525 ms/ảnh (ở máy của họ). [Đã kiểm: Table VIII] |
| Luo et al. 2019, SDLBP, IEEE Access 7:23488 | https://uhra.herts.ac.uk/id/eprint/7697/ | Outex TC10/TC12, Dragon_Valin_TS01 (60/240 mỗi lớp) | - | - | 94.68% / 97.62% trên Dragon | **Không phải NEU.** NNC; bài nói rõ đã thay SVM cũ bằng NNC để so sánh công bằng. [Đã kiểm] |
| "Gyimah 2021" = Gyimah et al., *RCLBP for Surface Defect Detection*, arXiv 2112.04021 | https://arxiv.org/abs/2112.04021 | **80/20** | Không có val riêng; **10-fold CV grid search trên 80% train** để chọn siêu tham số | Không báo lặp | **Weighted-F1 (không phải accuracy)**: LBP+SVM 0.87, CLBP+SVM 0.94, RCLBP+SVM 0.98 (noise-free). KNN: 0.88/0.94/0.98 | SVM: **kernel linear, C=0.1, gamma=1** (gamma vô nghĩa với linear). Tham số (P,R) và lưới LBP **không tìm thấy** trong phần tôi đọc [Chưa kiểm]. RCLBP = NL-means + wavelet thresholding khử nhiễu rồi CLBP; so sánh LBP vs RCLBP bị **gộp 2 yếu tố** (khử nhiễu và CLBP). Bảng ghi "NEU-DET" nhưng nội dung nói 1800 ảnh, 300/lớp (tức NEU-CLS): nhãn không nhất quán. [Đã kiểm] |
| Belila et al. 2024, *Wavelet Texture Descriptor for Steel Surface Defect Classification* | https://pmc.ncbi.nlm.nih.gov/articles/PMC11642679/ | **10-fold CV** (không chia cố định) | Grid search C∈{0.1,1,10,100}, γ∈{0.001,0.01,0.1,scale} cho SVM RBF | Chạy theo CV | 99.67% (không phải LBP). Bảng trích dẫn: AECLBP 98.93, GCLBP 99.11 | Nghi vấn: RFE có nằm trong fold hay không (bài không nói) -> có thể lạc quan. [Đã kiểm] |

Ghi chú: Song & Yan 2013 (Applied Surface Science 285:858, nguồn gốc NEU + CLBP) tôi **chưa mở được** nên chưa biết protocol của họ [Chưa kiểm].
Kết luận cho protocol B (50/50): mốc đáng so sánh là GCLBP (Luo 2019, 150/150 ngẫu nhiên), nhưng họ dùng NNC + đa tỉ lệ + TPR; không có bài nào ở trên cho LBP+SVM đơn tỉ lệ (8,1) với số liệu NEU-CLS 50/50. [Đã kiểm: không tìm thấy.]

## 2. Các đòn bẩy và bằng chứng

| Đòn bẩy | Bằng chứng trong NEU-CLS / thép | Mức cải thiện báo cáo | Hợp với người học? |
|---|---|---|---|
| **Đa tỉ lệ (P,R)** | Luo 2019 TIM: "multiresolution scheme involving bigger P and R could obtain higher classification scores, but triggers more computational expense" (Sec. VI-B) | Không có ablation đơn tỉ lệ vs đa tỉ lệ trên NEU trong bản tôi đọc; chỉ có hỗn hợp với CLBP/M/C. Cải thiện cụ thể: [Chưa kiểm] | Có. Dễ giải thích: bán kính lớn thấy cấu trúc lớn hơn. Chi phí: ghép histogram (8,1)+(16,2). |
| **Lưới vùng (grid)** | Không tìm được ablation grid trên NEU. Luo SDLBP dùng ARW (trọng số vùng thích nghi) và báo ~1% tăng so với NNC thường trên Outex [Đã kiểm, Access PDF] | Không có số NEU | Có (lưới 1x1->4x4 là ablation tự làm). |
| **Chuẩn hóa histogram L1/sqrt** | Hellinger/sqrt: kiến thức chung (khoảng cách chi2 và RBF-trên-sqrt gần nhau). Không có nguồn NEU | [Chưa kiểm] | Có, rẻ. |
| **Kernel chi2** | Zhang et al. IJCV 2007 (https://doi.org/10.1007/s11263-006-9794-4): SVM với kernel Gaussian mở rộng K = exp(-D/A), D = chi2; **A = trung bình D giữa mọi cặp train** cho kết quả tương đương CV A và rẻ hơn. Họ dùng chi2 cho texture/ object. [Đã kiểm trên PDF] | Trên NEU: không có số | Có, nên là kernel chính. sklearn `chi2_kernel`: exp(-gamma * sum((x-y)^2/(x+y))), **không có hệ số 0.5** và X,Y phải >= 0 [Đã kiểm: docs sklearn] |
| **Histogram intersection / additive kernel map** (Maji; Vedaldi & Zisserman PAMI 2012, DOI 10.1109/TPAMI.2011.153) | Có thể xấp xỉ bằng `sklearn.kernel_approximation.AdditiveChi2Sampler` + LinearSVC (tên lớp có trong docs sklearn nhắc ở trang chi2_kernel) | Tăng tốc chủ yếu | Tùy chọn. Với 1260 mẫu không cần, kernel chính xác tính được ngay. |
| **Tune C, gamma log-scale** | Belila: C∈{0.1,1,10,100}, γ∈{1e-3,1e-2,1e-1,scale}; Gyimah: grid + 10-fold, ra C=0.1 linear | Không có số riêng cho tune | Có. |
| **PCA / chọn đặc trưng** | Belila dùng RFE (trên đặc trưng wavelet, không phải LBP); nghi rò rỉ nếu RFE ngoài fold | Không có số cho LBP | Tùy chọn; PCA trước chi2 kernel không hợp (chi2 cần không âm). |
| **Kết hợp LBP + đặc trưng khác (CLBP S/M/C, VAR, GLCM, HOG)** | Luo 2019: CLBP_S/M/C 97.21 vs ICLBP_S/C 97.09 vs LBP/VAR 95.21 (đều NNC). Gyimah: CLBP > LBP (0.94 vs 0.87 weighted-F1) | +1 đến +7 điểm (tùy cặp, khác protocol) | CLBP (thêm M = độ lớn chênh, C = mức xám tâm) giải thích được: LBP chỉ giữ dấu, mất độ lớn. Là mở rộng tự nhiên. |
| **Khử nhiễu (NL-means)** | Gyimah: RCLBP 0.98 vs CLBP 0.94 (SVM) nhưng đồng thời đổi cả cách trích đặc trưng; không có ablation tách riêng | Không tách được | Không khuyến nghị: lệch trọng tâm, phức tạp. |
| **Augmentation (lật/xoay) ** | Huang 2020: tăng lên 9000 ảnh/lớp cho CNN. Cho LBP+SVM: không có bằng chứng. LBP không rotation-invariant theo mặc định (uniform 59-bin thì không; riu2 thì có). | [Chưa kiểm] | Với SVM, có thể thêm lật làm dữ liệu train; nhưng cẩn trọng gần trùng. Tùy chọn thấp. |
| **Resize** | Tất cả bài LBP trên NEU dùng 200x200 nguyên bản (Luo: "resolution 200x200"). Không thấy bài nào resize. | - | Giữ nguyên. |

Kiến thức nền cần nhớ (chuẩn, không mở lại bản gốc nên [Chưa kiểm] tại chỗ): uniform pattern = tối đa 2 lần chuyển 0/1 vòng tròn; P=8 cho 58 mã uniform + 1 bin "khác" = 59; riu2 cho P+2 = 10 bin (Ojala, Pietikäinen, Mäenpää, PAMI 24:971, 2002). Uniform chiếm khoảng 90% mẫu ở (8,1), khoảng 70% ở (16,2) theo một nguồn thứ cấp (patent), còn nguồn khác nói 80-90% [Chưa kiểm]. Số chiều: 59 x 16 vùng = 944; nhiều tỉ lệ cộng tuyến tính (hoặc 243 bin uniform cho P=16 là 16*15+3 = 243, [Chưa kiểm]).

## 3. Tiền xử lý: NEU-CLS có cần không?

- **Bằng chứng trực tiếp: không có.** Tôi không tìm được bài nào so LBP trên NEU-CLS có/không CLAHE hay equalization. Tìm kiếm chung cho kết quả kiểu "CLAHE được dùng trước LBP" nhưng không có đối chứng không-CLAHE. [Đã kiểm: không thấy]. Belila 2024 không tiền xử lý riêng cho NEU-CLS; Luo 2019 dùng ảnh thô 200x200.
- Về lý thuyết (suy luận, [Chưa kiểm bằng thực nghiệm]):
  1. LBP bất biến với **biến đổi đơn điệu tăng toàn cục** của mức xám (vì chỉ so lớn/nhỏ giữa tâm và láng giềng). Equalization toàn cục là ánh xạ không giảm trên ảnh 8-bit, nên mã LBP gần như không đổi trừ chỗ các mức xám bị gộp (hòa -> s(x>=0)=1 đổi mã). Vậy equalization toàn cục **kỳ vọng ≈ không tác dụng**.
  2. **CLAHE** là thích nghi theo ô, nên không phải biến đổi đơn điệu toàn cục: nó thay đổi so sánh cục bộ, khuếch đại nhiễu ở vùng phẳng (nền thép). Khuếch đại nhiễu làm mã LBP ở nền thêm ngẫu nhiên -> histogram nền nhiễu hơn. Nguy cơ có thật vì LBP rất nhạy với nhiễu nhỏ khi tâm ≈ láng giềng.
  3. LBP **không** bất biến độ tương phản (bỏ độ lớn chênh). Đây là chỗ CLBP_M hoặc VAR giúp. Nguồn thứ cấp: Tan & Triggs nói LBP giảm gần theo hàm mũ dưới chiếu sáng cực đoan [Chưa kiểm, snippet thứ cấp].
  4. Nhiễu trong NEU: Gyimah báo LBP giảm rất mạnh khi thêm nhiễu Gauss (SVM weighted-F1 0.87 -> 0.45 ở SNR=50 dB, 0.40 ở 40 dB, 0.26 ở 30 dB) [Đã kiểm: Table III]. Dù họ ghi "NEU-DET" trong bảng, điều này khớp với hypothesis robust của ta: LBP raw rất nhạy nhiễu.
- Khuyến nghị: **mặc định không tiền xử lý** (đúng với văn liệu và giữ giải thích đơn giản). Nếu làm, chỉ 1 thí nghiệm: {không, equalization toàn cục, CLAHE(clip 2, 8x8)} và báo thêm kiểm tra robustness (noise). Làm trên val, không trên test.

## 4. Tối ưu tham số và không rò rỉ

Không gian tìm kiếm hợp lý (nhỏ, log-scale, không quá nhiều cấu hình):

| Tham số | Giá trị |
|---|---|
| (P,R) | (8,1); (8,1)+(16,2); (8,1)+(8,2)+(8,3) (3 lựa chọn) |
| Mapping | uniform (59), riu2 (10) |
| Grid | 1x1, 2x2, 3x3, 4x4, 5x5 (chú ý 200 chia 5 = 40 OK; 3x3 chia lẻ -> cần cắt đều) |
| Chuẩn hóa | L1; L1 rồi sqrt |
| Kernel | chi2 (exp), RBF trên sqrt-hist, linear |
| C | {0.1, 1, 10, 100, 1000} |
| gamma (RBF) | {2^-3 ... 2^3} x 1/(số chiều * var) hoặc "scale"; với chi2 dùng gamma = 1/A, A = trung bình chi2 trên train (Zhang), rồi nhân {0.25,0.5,1,2,4} |
| class_weight | **Bỏ**: train cân bằng (210/lớp, 150/lớp ở B) nên không có tác dụng. [Đã kiểm: PROTOCOL.md] |
| Đa lớp | SVC mặc định OvO. Zhang: OvO và OvR cho kết quả gần như nhau. |

Quy trình:
- **Protocol A**: fit trên train (1260), chọn trên val 270. Fit scaler/ A của kernel **chỉ trên train**. Test 1 lần cuối. Vì val nhỏ (SE 1.8%), (i) giới hạn số cấu hình (< ~50), (ii) chọn cấu hình **đơn giản nhất nằm trong 1 SE** của cấu hình tốt nhất, (iii) xem thêm 5-fold CV trên train để kiểm tra thứ hạng có ổn định không. Khi cấu hình chọn trên val, val accuracy là lạc quan -> báo test, không báo val.
- **Protocol B**: 900/900; tune bằng 5-fold stratified CV **trong 900 train**. Mọi tính toán A (chi2), chuẩn hóa nằm trong fold. Test 900 chấm một lần.
- Nếu có nhóm gần trùng (mục 5), dùng GroupKFold để CV không bị tăng ảo; còn không, CV trong train vẫn rò rỉ giữa fold (các ảnh gần trùng ở cả train-fold và val-fold) khiến chọn C lớn/ gamma lớn (xu hướng thuộc lòng) -> overfit.
- Ghi chú xác suất: `SVC(probability=True)` dùng Platt scaling với CV nội bộ 5-fold nên chậm và `predict_proba` có thể không khớp `predict` ở vài mẫu [Chưa kiểm docs trong phiên này]. Dự án cần cột prob_*; kiểm khi code.
- Tính chất kernel: chi2 là Mercer (Zhang et al. trích Fowlkes 2004, [Đã kiểm trên PDF]). Nếu dùng `kernel='precomputed'`, cần tính Gram train x train và query x train; nhớ là bản tự cài khoảng cách 0.5*sum trong notebook KNN ≠ sklearn (không có 0.5): gamma sẽ lệch hệ số 2.

## 5. Ảnh trùng / gần trùng

**Repo https://github.com/hsuhas154/industrial-defect-analysis** (README + docs/dataset_notes.md, đọc qua WebFetch) [Đã kiểm nội dung trang, **chưa** kiểm lại tính đúng bằng chạy mã]:
- Dataset: **NEU-CLS** (1800 ảnh), không phải NEU-DET.
- "1,583 of the 1,800 images fall into **248 near-duplicate groups**": 248 là số **nhóm**; 1583 ảnh nằm trong nhóm; 217 ảnh không thuộc nhóm nào. Nhóm lớn nhất 105 ảnh. Không phải 248 ảnh, cũng không phải 248 cặp.
- Các loại cặp (dataset_notes): 3,238 cặp "100 percent pixel agreement over the overlap" (thường sau lật/ xoay 90 độ, tức là cắt từ cùng một cuộn thép), 245 cặp "same texture, different brightness/contrast" (re-processed), và 1 cặp trùng byte đúng: **Pa_101/Pa_105** (khớp manifest của ta).
- Phương pháp: so khớp pixel của vùng chồng + phát hiện bản xử lý lại; ca ranh giới duyệt tay (`configs/duplicate_review.yaml`). **Ngưỡng số: không nêu.** Có cặp khác lớp (In_272 / Sc_69 chia sẻ vùng nền, vùng lỗi nằm ngoài vùng chung). Không đo tỉ lệ âm tính giả cho NEU. Mã: `src/idefect/data/duplicates.py` (tôi chưa đọc).
- Tác động theo repo: với chia ngẫu nhiên, **85.6% ảnh test có "họ hàng" trong train**; HOG+SVM tăng 0.058 macro-F1 so với chia theo nhóm, CNN đạt 1.000 ở 2 trong 3 seed; histogram texture ít bị ảnh hưởng. [Đã kiểm: trích trang; số đến từ repo cá nhân, không bình duyệt.]
- Độ tin cậy: **trung bình-thấp** (một nguồn, không ngưỡng, không đối chứng độc lập). Nhưng giả thuyết hợp lý về mặt vật lý (ảnh 200x200 cắt từ dải thép dài). Tìm bằng web không thấy bài báo nào khác nêu trùng/ gần trùng riêng cho NEU-CLS hay NEU-DET [Đã kiểm: một lượt tìm kiếm, chỉ trả về bài chung về leakage; có thể sót].
- Đối chiếu repo ta: `manifest.csv` có 1800 dòng, **đúng 1 sha256 lặp** (Pa_101.bmp, Pa_105.bmp). [Đã kiểm: chạy đếm]. Vậy ta khớp phần "byte-identical" của repo, nhưng sha256 không bắt được lật/ xoay/ dịch/ đổi sáng.
- Hệ quả: `splits.csv` (ngẫu nhiên phân tầng, không theo nhóm) và protocol 50/50 trong văn liệu đều **có thể rò rỉ**; điều này (nếu đúng) làm các số 97-99% văn liệu lạc quan và làm LBP+SVM của ta cũng lạc quan. KHÔNG nên đổi `splits.csv` (đã đóng băng); thay vào đó báo thêm "kết quả trên tập con test không có họ hàng trong train" nếu đo được.

**Cách kiểm nhẹ (chỉ mô tả, chưa chạy)**:
1. Cấp 1 (vài giây): sha256 đã có.
2. Cấp 2 (giây-phút): dHash/pHash 8x8 hoặc 16x16 cho 1800 ảnh, canonicalize bằng min qua 8 phép lật/xoay (nhóm D4), so khoảng cách Hamming (ví dụ <= 6/64). Bắt được bản lật/xoay/đổi sáng, nhưng **không** bắt crop chồng lấn lệch vài chục pixel.
3. Cấp 3 (bắt crop chồng lấn): lấy các patch 32x32 có phương sai cao (bỏ vùng nền phẳng, vì nền phẳng khớp nhau vô nghĩa, đúng như repo ghi nhận ở cặp In_272/Sc_69), lập từ điển băm bytes patch (canonical hóa D4) trên lưới stride 8; hai ảnh có >= vài patch khớp chính xác thì liên kết; union-find ra nhóm. Chi phí ~1800 x ~400 patch x 8 phép biến đổi, chạy numpy vài phút.
4. Báo: số nhóm, số ảnh trong nhóm, tỉ lệ ảnh test/val có họ hàng trong train theo `splits.csv`. Chỉ dùng kết quả đó như chẩn đoán, không đổi split.

## 6. Thiết kế đề xuất: 6 thí nghiệm, ưu tiên và dự đoán (viết TRƯỚC khi chạy)

Cố định: ảnh gốc 200x200, LBP uniform (8,1) 59-bin tự cài (đối chiếu skimage), L1 mỗi vùng, ghép vùng, SVC OvO. Mọi dự đoán dưới đây là giả thuyết, chưa phải kết quả.

| # | Mức | Thí nghiệm | Dự đoán (trên val protocol A) và lý do |
|---|---|---|---|
| E1 | **Cốt lõi** | Kernel: linear vs RBF(Euclid) vs RBF trên sqrt-hist vs **chi2** (gamma=1/A, tune C) trên LBP 4x4 | chi2 >= RBF-sqrt > RBF-Euclid > linear, chênh chi2 so Euclid khoảng 1-4 điểm (có thể < 1 SE, không kết luận được nếu < 2 điểm). Lý do: histogram là phân phối, chi2 trọng số hóa theo bin ít xuất hiện; Zhang 2007 thấy chi2 mạnh trên texture. Nếu chi2 không hơn >2 điểm, giả thuyết bị bác trên NEU. |
| E2 | **Cốt lõi** | Lưới vùng 1x1,2x2,3x3,4x4,5x5 (cùng kernel tốt nhất ở E1) | Tăng đến 3x3-4x4 rồi bão hòa/ giảm nhẹ ở 5x5 (25x59=1475 chiều > 1260 mẫu train). Lý do: không gian cho phản ánh vị trí (vết nứt/ vảy) nhưng chiều tăng làm quá khớp. Đánh dấu: kỳ vọng định hướng, độ lớn không dự đoán. |
| E3 | **Cốt lõi** | So SVM-chi2 với KNN-chi2 (k=1,3,5) trên cùng đặc trưng; cùng test McNemar | SVM >= KNN khoảng 2-5 điểm. Lý do: SVM tối ưu biên và dùng toàn bộ dữ liệu, KNN k nhỏ nhạy gần trùng/ nhiễu. Nếu KNN k=1 ngang SVM thì đáng ngờ rò rỉ gần trùng (k=1 hưởng lợi nhất từ ảnh gần trùng). |
| E4 | **Cốt lõi (rẻ)** | Chẩn đoán rò rỉ: trên val/test, tách ảnh có "họ hàng" trong train (dHash/patch, mục 5) và so accuracy hai nhóm | Accuracy trên nhóm có họ hàng cao hơn nhóm không họ hàng; chênh >= 3 điểm nếu repo đúng. Nếu chênh ≈ 0 thì bác (một phần) tuyên bố của repo cho NEU-CLS. |
| E5 | Tùy chọn | Đa tỉ lệ: (8,1) vs (8,1)+(16,2) vs (8,1)+(8,3)+(16,4), riu2 vs uniform | Đa tỉ lệ tăng 1-5 điểm; riu2 (10 bin) thấp hơn uniform 59 bin vì mất thông tin hướng. Bằng chứng định tính: Luo 2019. Rủi ro: chiều tăng gấp 2-3 lần. |
| E6 | Tùy chọn | Tiền xử lý: không vs equalization toàn cục vs CLAHE; đánh giá thêm khi blur/ noise | Global equalization ≈ không đổi (|Δ| < 1 điểm; lý luận đơn điệu). CLAHE không giúp hoặc hại 1-3 điểm clean, và hại rõ hơn dưới nhiễu (khuếch đại nhiễu nền). Không có bằng chứng thực nghiệm trong văn liệu, nên đây là dự đoán thuần lý thuyết. |
| (E7) | Rất tùy chọn | CLBP (thêm M, C) hoặc ghép LBP+HOG | Ghép LBP+HOG hoặc CLBP-M thêm 1-3 điểm; chỉ làm nếu còn thời gian, vì HOG thuộc phạm vi thành viên/ phương án khác. |

Với protocol B (50/50): lặp lại E1-E3 bằng 5-fold CV trong 900 train. Dự đoán: test B <= test A trong sai số vì B có ít train hơn (900 < 1260); nếu B cao hơn thì nghi rò rỉ gần trùng. Không so trực tiếp hai protocol.

Hypotheses để đưa vào `docs/hypotheses.md` (append-only): E1, E2, E3, E4, E6 ở trên. Tôi chưa ghi vào hypotheses.md vì nhiệm vụ yêu cầu chỉ tạo file này; user/ agent chính quyết định.

## 7. Câu hỏi vấn đáp (8 câu)

1. **Tại sao LBP bất biến với thay đổi độ sáng đơn điệu mà không bất biến độ tương phản?** Mã LBP chỉ dùng dấu s(g_p - g_c) >= 0. Ánh xạ g -> f(g) tăng nghiêm ngặt giữ nguyên mọi dấu nên giữ nguyên mã. Độ lớn chênh bị bỏ, nên hai vùng cùng hình dạng nhưng biên độ khác nhau có mã giống nhau (mất thông tin), và nhiễu nhỏ ở vùng phẳng vẫn lật dấu (nên nhạy nhiễu).
2. **Uniform pattern là gì, vì sao 59 bin?** Mã vòng 8 bit có tối đa 2 lần chuyển 0↔1: 58 mã (gồm 2 mã toàn 0/ toàn 1 và các mã có 1 đoạn liên tục 1) + 1 bin gom mọi mã khác = 59. Đa số mẫu thật là uniform (khoảng 90% ở (8,1)), nên giảm từ 256 xuống 59 ít mất thông tin và bớt thưa.
3. **Vì sao dùng chi2 chứ không Euclid cho histogram?** Chi2 chuẩn hóa chênh lệch theo tổng (x-y)^2/(x+y): bin lớn dao động tự nhiên nhiều hơn nên chênh lệch ở bin lớn được giảm trọng số, bin nhỏ nhạy hơn. Hợp với dữ liệu đếm/ phân phối. Euclid để bin lớn thống trị.
4. **Kernel chi2 có hợp lệ (PSD) không? gamma chọn thế nào?** Có (kernel exp(-γ·chi2) là Mercer, Fowlkes 2004 theo Zhang 2007). Mặc định sklearn: exp(-γ Σ (x-y)²/(x+y)), γ=1; Zhang đề nghị A = mean(chi2 trên mọi cặp train), γ = 1/A. Chú ý định nghĩa có 0.5 hay không làm gamma lệch ×2.
5. **SVM đa lớp 6 lớp: OvO hay OvR? Bao nhiêu bộ phân loại?** `SVC` dùng OvO: C(6,2)=15 bộ nhị phân, bỏ phiếu. OvR dùng 6 bộ. Zhang et al. thấy hai cách gần như tương đương. Prob từ Platt scaling [Chưa kiểm chi tiết].
6. **C làm gì? C lớn thì sao?** C cân bằng biên rộng và lỗi huấn luyện: C lớn phạt mạnh vi phạm -> biên hẹp, nguy cơ quá khớp (đặc biệt khi có ảnh gần trùng, SVM "thuộc lòng" chúng). Tune log-scale bằng val/CV, ưu tiên cấu hình đơn giản nhất nằm trong 1 SE.
7. **Giữa val 270 ảnh mà chọn cấu hình: có tin được không?** SE ≈ 1.8% ở 90%, nên chênh < 2-3 điểm là nhiễu; chọn trên val là lạc quan (selection bias) nên số báo cáo phải là test chấm một lần. Giới hạn số cấu hình, dùng McNemar/ CI Wilson, và xem thêm CV trong train.
8. **Số liệu văn liệu (97-99%) so với 89.6% của em: vì sao khác, có nghĩa là em tệ hơn?** Không so trực tiếp được: Luo 2019 dùng chia ngẫu nhiên 150/150, NNC, LBP/CLBP đa tỉ lệ (8,1)+(16,2)+(24,3) (hoặc (8,1)+(8,3)+(16,4)) với TPR; ta dùng (8,1) đơn tỉ lệ, split khác. Thêm nữa, NEU-CLS có thể có nhiều ảnh gần trùng (repo hsuhas báo 248 nhóm, chưa kiểm độc lập), làm số văn liệu lạc quan. Nên báo rõ khác biệt protocol và thử đa tỉ lệ (E5) để nói chênh bao nhiêu là do tỉ lệ.

## 8. Where a strict examiner would poke

- "Tại sao 4x4 mà không phải 5x5?" -> phải có ablation E2, không thể nói "vì notebook cũ dùng 4x4".
- "Rò rỉ gần trùng": ta chỉ kiểm sha256; lật/ xoay/ chồng lấn chưa kiểm. Phải thừa nhận.
- "Tune trên val rồi báo val": cấm; báo test duy nhất 1 lần.
- "Tại sao không dùng riu2/ đa tỉ lệ như bài Luo?" -> E5 hoặc nêu rõ lý do đơn giản hóa.
- "Gamma của chi2 trong code của em là 1/A hay 1/mean chi2 có 0.5?" -> phải nắm công thức sklearn vs notebook.
- Khẳng định nguồn: Huang 2020 không có LBP; Luo 2019 Access không có NEU; "Gyimah 2021" đo weighted-F1 không phải accuracy và bảng ghi nhầm NEU-DET.

## Nguồn

- Huang et al. 2020: https://pmc.ncbi.nlm.nih.gov/articles/PMC7180441 (DOI 10.3390/s20071974)
- Luo et al. GCLBP, IEEE TIM 2019: https://uhra.herts.ac.uk/id/eprint/7330/ (PDF .../7330/1/sun_aam.pdf)
- Luo et al. SDLBP, IEEE Access 2019: https://uhra.herts.ac.uk/id/eprint/7697/ (DOI 10.1109/ACCESS.2019.2898215)
- Gyimah et al. RCLBP: https://arxiv.org/abs/2112.04021
- Belila et al. 2024 WTD: https://pmc.ncbi.nlm.nih.gov/articles/PMC11642679/
- Zhang, Marszalek, Lazebnik, Schmid, IJCV 2007: https://doi.org/10.1007/s11263-006-9794-4
- Vedaldi & Zisserman PAMI 2012: DOI 10.1109/TPAMI.2011.153 (chưa mở bản đầy đủ)
- sklearn chi2_kernel: https://scikit-learn.org/stable/modules/generated/sklearn.metrics.pairwise.chi2_kernel.html
- Ojala et al. PAMI 2002 (chưa mở bản gốc): IEEE Xplore 1017623
- hsuhas154: https://github.com/hsuhas154/industrial-defect-analysis
- Song & Yan 2013, Applied Surface Science 285:858-864 (chưa mở được)
