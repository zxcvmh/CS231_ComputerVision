# HOG vs LBP (uniform) trên NEU-CLS: bằng chứng và lập luận

Nhãn: **[mở]** = đã mở full text/trang và đọc số; **[snippet]** = chỉ thấy tóm tắt tìm kiếm, chưa kiểm; **[suy luận]** = hypothesis của researcher, không có nguồn trực tiếp.
Neo slide: `docs/slides/T7.Dac trung Canh - HOG.pdf` (p14 unsigned 0-180, p16 9 bin, p20-21 nội suy bin, p25-29 block + L2 norm vs độ sáng, p33 độ dài vector 7x15x36=3780). LBP không có trong slide.

## 0. Kết luận ngắn

1. **Không có bài nào so HOG vs LBP với cùng classifier, cùng split trên NEU-CLS** (tôi không tìm được). Mọi so sánh dưới đây là gián tiếp, khác protocol -> không đủ để kết luận "cái nào tốt hơn".
2. Bằng chứng gián tiếp nghiêng về **họ LBP >= HOG** cho phân loại NEU-CLS, nhưng yếu: số LBP tốt đến từ biến thể phức tạp (đa tỉ lệ, CLBP/AECLBP), số HOG tệ đến từ bài không nêu tham số HOG và còn ép PCA 60 chiều.
3. Trên NEU-DET (bài toán khác), HOG+SVM nhỉnh hơn LBP+SVM 0.463 vs 0.432 mAP, một bài duy nhất, per-class lẫn lộn. Đây là phản chứng, không bỏ qua được.
4. Đề xuất: giữ LBP+KNN làm chính, **thêm HOG+KNN làm nhánh so sánh** (HOG có trong slide, thầy chắc chắn hỏi; LBP phải tự bảo vệ). Quyết định bằng thí nghiệm nhỏ ở mục 5, không bằng bài báo.

## 1. Bằng chứng từ bài báo (protocol ghi kèm)

Dataset (cả hai bài mở): 6 lớp x 300 ảnh 200x200 xám; "gray-scale frequently varies due to illumination" ([MDPI Appl. Sci. 9(24):5449](https://www.mdpi.com/2076-3417/9/24/5449) [mở]); "unstable illuminations and material changes" ([Luo et al., GCLBP, IEEE TIM](https://uhra.herts.ac.uk/id/eprint/7330/1/sun_aam.pdf) [mở]).

| Nguồn | Đặc trưng + classifier | Protocol | Số | Mức tin |
|---|---|---|---|---|
| [Appl. Sci. 9(24):5449](https://www.mdpi.com/2076-3417/9/24/5449) [mở] | HOG+SVM; HOG+LogReg; GLCM+SVM; GLCM+HOG+SVM | random 70/20/10, test 360 ảnh, 5-fold CV, HOG 9 bin 0-180 nhưng **không nêu cell/block**, PCA xuống 60 chiều | HOG+SVM **78.61%**, HOG+LR 80.28%; GLCM+SVM 88.06%; GLCM+HOG 92.22% | peer-reviewed, nhưng HOG bị cấu hình mờ + PCA 60 -> số HOG có thể là cận dưới |
| [arXiv 1909.03258](https://arxiv.org/pdf/1909.03258) Table 2 [mở] (ghi "part of data comes from [Song&Yan 2013]") | LBP+NNC / LBP+SVM; AECLBP+NNC / +SVM | 150/150 mỗi lớp, ngẫu nhiên, lặp (mean±std) | LBP+NNC **95.07±0.71**, LBP+SVM 97.93±0.66; CLBP+NNC 96.91, AECLBP+NNC 97.93, AECLBP+SVM 98.93 | preprint; số LBP lấy lại từ bài khác, chi tiết LBP (P,R, riu2?) không nêu trong bảng |
| [Luo et al., GCLBP (IEEE TIM)](https://uhra.herts.ac.uk/id/eprint/7330/1/sun_aam.pdf) Table VIII [mở] | các mô tả LBP + NNC (chi-square), cùng encoding | 150/lớp train, phần còn lại test, ngẫu nhiên | LBP_riu2/VAR đa tỉ lệ (8,1)+(16,2)+(24,3) **95.21%**; DLBP 94.32; LTP 95.89; CLBP 97.21; AECLBP 98.11; GCLBP 98.8-99.1. Tác giả tự cài lại các đối thủ | peer-reviewed; đối thủ do tác giả tự cài; **đa tỉ lệ, rotation-invariant** |
| [Gyimah et al., RCLBP arXiv 2112.04021](https://arxiv.org/pdf/2112.04021) Table II-III [mở] | LBP/CLBP/RCLBP + KNN(k=9, distance-weighted)/SVM/RF... | 80/20; huấn luyện sạch, test thêm Gaussian noise | LBP+KNN weighted F1 **0.88** (SVM 0.87) trên dữ liệu sạch; CLBP 0.94; khi test nhiễu SNR=50 dB, LBP+KNN F1 **0.48**, SNR=30 dB 0.28 | caption ghi "NEU-DET", không rõ có phải 1800 ảnh phân loại: **unverified**. Điểm đáng giá: LBP thuần rất nhạy nhiễu |
| [Lv et al. 2020, Sensors 20(6):1562](https://www.mdpi.com/1424-8220/20/6/1562) Table 6 [mở] | LBP+SVM vs HOG+SVM, **NEU-DET** (bài toán detection) | không rõ cách trích đặc trưng; tác giả gọi AP/precision lẫn lộn | mAP LBP 0.432 vs HOG 0.463. Per-class AP (LBP/HOG): Cr .335/.412, In .378/.580, Pa .601/.630, Ps .515/.328, Rs .330/.330, Sc .432/.500 | peer-reviewed nhưng khác task; chỉ 1 bài |
| [ishalaan/industrial-defect-intelligence](https://github.com/ishalaan/industrial-defect-intelligence) [mở trang README] | HOG+SVM RBF C=10 | NEU-CLS, dev 1439 + test 360 ảnh, 5-fold; **loại 1 ảnh trùng** (patches_101 = patches_105) | test acc **90.28%**, dev 88.88±1.21; stress: blur F1 0.766, noise F1 0.564. Tham số HOG không nêu | GitHub cá nhân, không bình duyệt |
| [swatiaggrawal/Metal-Defect-Detection](https://github.com/swatiaggrawal/Metal-Defect-Detection) [mở] | HOG (skimage mặc định) + SVM RBF / RF | bản Kaggle, test chỉ 72 ảnh | SVM 86.11%, RF 62.50%; lỗi dồn ở Pitted (6/12) và Scratches (8/12) | GitHub; test 72 ảnh -> CI rộng ±8% |
| Hai repo GitHub khác (BenBotsch, just1n9877): HOG+linear SVM 61-64% | | | | [snippet], chưa mở, không dùng làm bằng chứng |

Nhận xét:
- Số HOG trên NEU-CLS trải 61-90% tuỳ tham số/classifier; nghĩa là **HOG rất nhạy cấu hình** (cell, block, PCA, kernel) và các bài trên thường không tune/nêu. Số LBP trải 88-99% tuỳ biến thể.
- Số LBP trong văn liệu (95% NNC) cao hơn 89.63% của nhóm dù nhóm train 70% còn họ train 50%. Nguyên nhân khả dĩ **[suy luận]**: họ dùng đa tỉ lệ (P,R)=(8,1)+(16,2)+(24,3) và/hoặc histogram toàn ảnh; nhóm dùng 1 tỉ lệ (8,1) + lưới 4x4 (mỗi vùng 50x50 px, histogram 59 bin thưa hơn). Cũng có thể số văn liệu lạc quan (split ngẫu nhiên, không kiểm trùng; Kaggle có ít nhất 1 cặp trùng theo repo trên, [mở] nhưng GitHub cá nhân). Cần thí nghiệm, không nên đoán.
- Không cặp số nào so được trực tiếp với 89.63% [85.4, 92.7]: khác split (50/50 hay 70/20/10 hay 80/20), khác biến thể, khác classifier.

## 2. Lập luận lý thuyết (mọi thứ trong mục này là [suy luận] trừ khi có nguồn)

### 2.1 Cái mỗi đặc trưng đo
- **LBP riêng lẻ**: với mỗi pixel, so P=8 láng giềng bán kính 1 với tâm, sinh mã 8 bit s(g_p - g_c). Histogram 59 bin (uniform) = thống kê **micro-pattern** (cạnh, góc, đốm, vùng phẳng) ở tỉ lệ 1 px, **không dùng độ lớn** chênh lệch. Bất biến với mọi biến đổi tăng ngặt g -> f(g) (tăng sáng, đổi gain, gamma) vì dấu g_p - g_c giữ nguyên. Không bất biến với nhiễu: ở vùng phẳng, dấu do nhiễu quyết định -> mã ngẫu nhiên (khớp với bảng RCLBP: F1 sụp khi thêm nhiễu).
- **HOG**: gradient (độ lớn + hướng, slide T7 p7), histogram 9 bin unsigned theo cell 8x8 (p14-p22), chuẩn hoá L2 theo block chồng lấn (p25-p31). Đo **phân bố hướng cạnh có trọng số độ lớn ở tỉ lệ cell**. Phép trừ trong gradient triệt offset sáng; chuẩn hoá block triệt gain cục bộ (slide p29: nhân sáng, vector đơn vị không đổi). Không bất biến với biến đổi phi tuyến mạnh; độ lớn gradient khuếch đại nhiễu tần số cao, và L2 norm trong block phẳng **phóng đại** nhiễu (chia cho norm nhỏ).

### 2.2 Khớp với 6 lớp
Mô tả hình thái dưới đây là kiến thức chung về NEU, **chưa có nguồn mở trong phiên này (unverified)**; cần đối chiếu ảnh thật trước khi đưa vào báo cáo.
- Crazing (mạng vết nứt mảnh), Pitted surface (rỗ phân tán), Rolled-in scale (vảy, đốm dày): tính chất **kết cấu dày đặc, thống kê** -> nghiêng LBP (đếm micro-pattern) và HOG cell nhỏ đều mô tả được; LBP không cần chọn hướng.
- Scratches (đường dài, 1 hướng trội), Inclusion (vệt/mảng dài, hướng hỗn hợp): tính chất **cấu trúc/hướng** -> HOG hưởng lợi: hướng trội + độ dài vượt quá bán kính 1 của LBP. Lv et al. cho HOG hơn LBP ở In (.580 vs .378) và Sc (.500 vs .432), LBP hơn ở Ps (.515 vs .328): **khớp với giả thuyết này nhưng chỉ 1 bài, khác task** -> mức bằng chứng thấp.
- Lỗi của nhóm: Sc->In khớp với giả thuyết "LBP 1 tỉ lệ không thấy đường dài" **[hypothesis]**; Pa->Cr: patch có vùng xám lớn + kết cấu mịn nền giống crazing; LBP trong ô 50x50 có thể nhìn thấy chỉ kết cấu nền; HOG cũng có thể khó -> **không có cơ sở dự đoán HOG sửa lỗi này**.

### 2.3 Điều kiện ảnh NEU
- Độ sáng thay đổi trong lớp (nguồn mở ở trên) -> lợi thế lý thuyết cho LBP (đơn điệu) và cho HOG (block norm). Khác biệt: LBP tuyệt đối với đơn điệu, HOG chỉ gần đúng. **Nhưng** nếu độ sáng/tương phản thay đổi là *dấu hiệu lớp* (vd Patches thường có mức xám nền khác), bất biến sáng làm **mất thông tin**: histogram xám (baseline T3) lại có thể giúp. [suy luận]
- Nhiễu có sẵn trong NEU (RCLBP: bước denoise "removes the natural noise already within NEU", [mở]): bất lợi cho cả hai; nghiêng bất lợi LBP 1 pixel nhiều hơn vì sign-flip là rời rạc. HOG với cell lớn trung bình hoá nhiễu tốt hơn. [suy luận; ishalaan: HOG-SVM noise F1 0.56 cho thấy HOG cũng yếu]
- 200x200, texture mảnh: HOG mặc định trên slide (cell 8x8, block 16x16, stride 8) cho 24x24 block x 36 = **20736 chiều** (tính từ p33: 7x15x36 = 3780 cho 64x128). LBP lưới 4x4 x 59 = **944 chiều**. KNN ở 20k chiều bị distance concentration; HOG nên giảm chiều (cell 16x16 -> 11x11x36 = 4356) hoặc dùng SVM. [suy luận + số học]

## 3. Nên chọn gì cho đề tài

- Cùng KNN, cùng split, cùng val-selection: so cả hai là **công bằng và có giá trị khoa học hơn** so với chỉ LBP, và đúng ý đề tài "dùng slide + 1 phương pháp mở rộng". Chỉ đưa HOG vào làm baseline cỡ nhỏ, đừng biến thành đề tài thứ hai.
- Vấn đáp: HOG dễ bảo vệ vì slide đã dạy (thầy hỏi p14 unsigned, p20 nội suy bin, p25-29 vì sao chuẩn hoá block). LBP khó hơn vì phải tự giải thích từ đầu: mã 8 bit, vì sao bất biến đơn điệu, uniform là gì (<=2 chuyển 0/1 trong vòng tròn, 58 + 1 bin), vì sao chi-square. Nếu chỉ chọn một vì khả năng giải thích: HOG an toàn hơn; vì lý do dữ liệu (kết cấu, độ sáng đổi): LBP có cơ sở. Người dùng đã chốt LBP và đã có kết quả; ưu tiên tiếp tục và thêm HOG.
- Cẩn thận khi diễn đạt: không viết "LBP tốt hơn HOG trên NEU" nếu thí nghiệm không hỗ trợ; viết theo CI/McNemar.

## 4. Where a strict examiner would poke

1. "Số 89.63% so với 95-99% trong văn liệu?" -> khác split, khác biến thể (đa tỉ lệ/CLBP), không so trực tiếp; nhưng nhóm phải nêu hướng cải thiện (P/R, lưới) và nói rõ chưa làm.
2. "Tại sao uniform 59 bin? riu2 là gì?" -> u2 giữ hướng; riu2 (rotation-invariant) gộp xuống P+2=10 bin: mất thông tin hướng, mà scratches phân biệt bằng hướng.
3. "HOG của em dùng tham số gì và vì sao?" -> không được để mặc định không giải thích; ghi ra cell/block/bins/norm và chọn bằng val.
4. "Bất biến đơn điệu của LBP đúng chỉ khi nào?" -> g -> f(g) tăng ngặt, không clipping/bão hoà (pixel bão hoà tạo bằng nhau, phá dấu), không nhiễu.
5. "Tại sao chi-square cho histogram, L2 cho HOG?" -> chi-square dùng cho histogram không âm, trọng số theo bin nhỏ; HOG sau L2-norm có thể dùng L2 hoặc căn bậc hai (Hellinger) [chưa có trong slide].
6. "Split của bạn có leak không?" -> có ít nhất 1 cặp trùng chính xác trong bản Kaggle theo 1 repo GitHub ([mở trang](https://github.com/ishalaan/industrial-defect-intelligence), chưa kiểm chứng độc lập: **unverified**); phải kiểm trong notebook.

## 5. Thí nghiệm nhỏ nhất để quyết định bằng dữ liệu

Chỉ chạy trên train+val (không đụng test); 5-fold stratified CV repeated 3 lần trên train+val (n=1260+270; SE ~0.8% so với ~1.8% nếu chỉ dùng val 270 ảnh). Cùng folds cho mọi cấu hình, kiểm trùng trước.
- A: LBP u2, (8,1), lưới 4x4, chi-square, k chọn trong CV (đã có).
- B: HOG slide-default (9 bin, cell 8x8, block 2x2, L2-Hys/L2, stride 1 cell) + KNN (L2), k chọn bằng CV.
- C: HOG cell 16x16 (4356 chiều) + KNN (đối chứng chiều cao).
- D (tuỳ chọn, rẻ): LBP đa tỉ lệ (8,1)+(16,2) concat; hoặc A+B nối (có chuẩn hoá từng khối).
- So A vs B/C bằng McNemar trên dự đoán out-of-fold, và bảng per-class (xem Sc, In, Pa, Cr, Ps). Nếu |chênh| < ~2% và CI chồng nhau -> kết luận "không phân biệt được", và nói thật như vậy.
- Khi chốt cấu hình mới chạy test 1 lần cho mỗi nhánh.

## 6. Dự đoán có thể bác bỏ (cũng ghi vào docs/hypotheses.md)

- H1: LBP u2+grid 4x4+KNN >= HOG(8x8)+KNN trong CV tổng thể, chênh <5 điểm. Lý do: 20k chiều làm KNN kém, HOG cần tune. Bác bỏ nếu HOG hơn >=2 điểm với CI không chồng.
- H2: HOG tốt hơn LBP ở **Sc và In** (per-class recall), LBP tốt hơn HOG ở **Ps**. Bác bỏ nếu hướng ngược hoặc chênh <1 lớp-ảnh trung bình. (Dựa Lv et al. + hình thái, yếu.)
- H3: Dưới blur nhẹ, HOG giảm ít hơn LBP (cell lớn trung bình hoá); dưới Gaussian noise cả hai giảm mạnh, LBP giảm nhiều hơn (sign flips). Bác bỏ nếu thứ tự đảo.
- H4: Dưới thay đổi độ sáng đơn điệu (gain/gamma, không clipping), LBP gần như không đổi (<1 điểm), HOG đổi nhiều hơn. Dự đoán chắc nhất về lý thuyết; nếu sai, kiểm tra clipping/uint8 làm tròn.
- H5: LBP đa tỉ lệ (8,1)+(16,2) tăng >=2 điểm so với 1 tỉ lệ; giải thích phần lớn khoảng cách với văn liệu.

## Claim yếu nhất của báo cáo này
Mục 2.2 (khớp hình thái-lớp với đặc trưng): dựa trên mô tả hình thái chưa mở nguồn và một bảng per-class của bài detection khác task. Tiếp theo là kết luận "LBP >= HOG": bằng chứng HOG kém (78%) đến từ bài không nêu tham số.
