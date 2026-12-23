# Bước tiếp theo cho LBP + SVM: làm giàu đặc trưng thế nào? (2026-12-23)

Mở rộng và phản biện `docs/theory/glcm_and_texture_options.md` (gọi tắt "ghi chú GLCM"). Nhãn: **[V]** đã đọc nguồn trong phiên này; **[N]** lấy từ ghi chú cũ/kết quả search, chưa mở lại; **[Chưa kiểm]**; **[Suy luận]** lập luận của researcher. Số của các bài khác protocol (50/50, 150/150, 80/20, CV) **không so trực tiếp** với 258/270 của ta.

## 0. Kết luận trước

1. **Chính: LBP đa tỉ lệ "lai"** = LBP(8,1) `nri_uniform` 59 bin (giữ nguyên cái đã chạy) + LBP(16,2) và LBP(24,3) dạng `uniform` của skimage (= riu2, 18 và 26 bin), lưới 2x2, mỗi khối L1 -> sqrt -> nối -> RBF. 103 bin/ô, **412 chiều** (hiện 236). Lý do xếp hạng: tham số (P,R) có công thức chuẩn của Ojala (không phải tự chế), cùng một khái niệm LBP, rẻ (skimage gọi 2 lần). **Bằng chứng NEU còn yếu**: không tìm thấy bài nào tách "một tỉ lệ vs nhiều tỉ lệ" trên NEU; mọi baseline LBP trên NEU trong văn liệu đều đa tỉ lệ (mục 1).
2. **Dự phòng: thêm CLBP_M (độ lớn |g_p − g_c|)** vào LBP(8,1), ghép nối histogram. Đây là mục có **bằng chứng trực tiếp nhất trên NEU** cho câu "thêm gì vào LBP thì tốt hơn": họ CLBP/completed hơn LBP/LTP 1.3-2 điểm (Luo 2018) và 0.08 precision (Gyimah, SVM) [V], tự cài được bằng numpy ~10 dòng, giải thích bằng một câu ("LBP chỉ giữ dấu, ta thêm độ lớn"). Không có hàm skimage để đối chiếu, nên cần kiểm thử tính chất (mục 3.5).
3. **GLCM hạ xuống hạng 3** (so với ghi chú GLCM) vì: (a) nhiều tham số nhất, mỗi cái phải bảo vệ; (b) không bài nào tách đóng góp trên NEU; (c) tôi tìm ra **hai lỗi/rủi ro trong thiết kế 60-d của ghi chú GLCM** (mục 4): `graycomatrix` làm tròn offset nên `d=1` và `d=2` ở góc chéo trùng hệt nhau (đã chạy kiểm), và ghép bằng **tích kernel/nối vector sẽ làm khối LBP kéo sập cả mô hình dưới nhiễu**, tức dự đoán G3 cũ (GLCM cứu nhiễu σ=5) khó đúng với cách ghép đó. Nếu vẫn muốn học GLCM, xem mục 4.
4. **Không cái nào trong A-E sửa được blur**. Blur σ=1 đã về 16.67% vì phân phối mã LBP(8,1) dịch hẳn; chỉ có (i) làm mượt cố định trước LBP (Gaussian/median) hoặc (ii) bỏ hẳn tỉ lệ nhỏ mới tác động trực tiếp. Văn liệu: bỏ phần lớn cái sập nhờ khử nhiễu trước (Gyimah: CLBP 0.90 -> RCLBP 0.98 ở SNR 50 dB chỉ nhờ thêm NL-means+wavelet [V]). Đề xuất kiểm một thí nghiệm nhỏ "baseline + Gaussian σ_s=1" như chẩn đoán (mục 5).
5. **Trần của phép đo**: val baseline 98.15% = 5 lỗi/270, SE = 0.74 điểm (~2 ảnh); test 12 lỗi, 7 là In<->Sc. Bất kỳ cấu hình nào cũng chỉ cải thiện được tối đa 5 ảnh val. Quy tắc 1-SE sẽ gần như chắc chọn lại cấu hình đơn giản nhất (baseline hoặc C1). Phải nói thật trong báo cáo: thí nghiệm này phát hiện được *hại* chứ khó phát hiện được *lợi*.
6. **Đính chính thuật ngữ của user** ("uniform chứ không riu2"): trong skimage `method='uniform'` **chính là riu2** (rotation-invariant uniform, P+2 bin); loại **không** bất biến xoay là `nri_uniform` (P(P-1)+3 bin). Code hiện tại (59 bin) là `nri_uniform`. [V: docstring + mã nguồn, mục 3.1]

## 1. Bằng chứng văn liệu (câu hỏi cụ thể: "thêm X vào LBP có giúp không", trên NEU)

| # | Nguồn | Protocol | Con số liên quan | Trả lời được gì | Nhãn |
|---|---|---|---|---|---|
| 1 | Luo et al., IEEE TIM 2018 (GCLBP), [PDF](https://uhra.herts.ac.uk/id/eprint/7330/1/sun_aam.pdf), Table VIII | NEU, 150 train/150 test mỗi lớp, ngẫu nhiên, NNC (1-NN), triển khai riêng của tác giả | LBP riu2 (8,1)+(16,2)+(24,3)/VAR: **95.21** (864-d); DLBP 94.32; **LTP đa tỉ lệ 95.89** (108-d); **CLBP_S/M/C 97.21** (5832-d); CNLP 98.33; AECLBP 98.11; ICLBP_S/C 97.09 (702-d); ICNLP 99.11 (1800-d) | CLBP hơn LBP/VAR +2.0, hơn LTP +1.3; LTP hơn LBP chỉ +0.7 (nhiễu). **Mọi hàng đều đa tỉ lệ; không có hàng đơn tỉ lệ** nên không tách được tác dụng của đa tỉ lệ | [V] |
| 2 | cùng bài, Table VI (Outex, không phải NEU) | Outex TC10/TC12, NNC | ICLBP_S/C TC12 mean: (8,1) **95.96** -> (8,1)+(8,3)+(16,2)+(16,4) **99.54**; CLBP_S/C 93.06 -> 95.32; CLBP_S 75.84 -> 90.43. Đơn tỉ lệ tốt nhất là (8,3): 98.42 | Có ablation đa tỉ lệ nhưng trên **ảnh vật liệu Outex 128x128**, không phải NEU, và đặc trưng là ICLBP/CLBP chứ không phải nri-uniform LBP. Chiều xu hướng "bán kính lớn hơn giúp" khá nhất quán | [V] |
| 3 | cùng bài, văn bản mục V-B2 | NEU | "multiresolution scheme involving bigger P and R could obtain higher classification scores, but triggers more computational expense" | Tác giả nói đa tỉ lệ tốt hơn trên NEU nhưng **không đưa bảng đơn tỉ lệ cho NEU** | [V] |
| 4 | Luo Table IX | NEU, ICNLP (8,3) | Confusion 6x6 trên 900 ảnh test: In 148/150 (1->RS, 1->PS), Sc 149/150 (1->In). In<->Sc cộng lại **1/900** | Trên một descriptor họ CLBP-với-độ-lớn đạt 99.11% thì In<->Sc **không** là lỗi chính (khác ta: 7/12). Gợi ý (không chứng minh) rằng thông tin độ lớn/đa tỉ lệ có thể sửa cặp này; bị lẫn vì descriptor khác hẳn, 5832 hay 1800 chiều | [V] |
| 5 | Gyimah et al. 2021 (RCLBP), [arXiv 2112.04021](https://arxiv.org/abs/2112.04021), Tables II-III | "NEU-DET" (6 lớp x 300, tức NEU-CLS), 80/20, train sạch / test nhiễu Gauss, SVM **tuyến tính C=0.1 cố định** | Sạch, SVM weighted precision: **LBP 0.87, CLBP 0.95, RCLBP 0.98**. SNR 50 dB: LBP **0.55**, CLBP 0.91, RCLBP 0.98. SNR 40: 0.37/0.88/0.98. SNR 30: 0.39/0.50/0.78. SNR 20: 0.03/0.03/0.40 | (a) +độ lớn (CLBP) hơn LBP +0.08 sạch trên NEU. (b) LBP sập ngay ở 50 dB (nhiễu rất nhẹ): cùng hiện tượng với ta. (c) RCLBP = CLBP + khử nhiễu: chênh CLBP->RCLBP ở 40 dB (0.88->0.98) là **tác dụng thuần của khử nhiễu**. Tham số (P,R) của "LBP" trong bài không nêu | [V] |
| 6 | Fu et al., Front. Neurorobot. 2023, [PMC9971584](https://pmc.ncbi.nlm.nih.gov/articles/PMC9971584/) | "NEU", 80/20, nhiễu SNR 20 dB | GLCM+SVM 88.1 -> 67.8; AECLBP+SVM 98.9 -> 39.9 | GLCM đơn riêng tụt ít hơn LBP-họ-hàng dưới nhiễu. Không có LBP+GLCM | [N] |
| 7 | `hsuhas154/industrial-defect-analysis` (repo cá nhân) | 70/15/15 seed 42, tách nhóm near-dup | LBP riu2 (8,1),(16,2),(24,3) **toàn ảnh** + GLCM = 102-d: SVM 98.51, LR 98.88; thêm HOG 1866-d **không** tốt hơn | Không tách LBP/GLCM, chưa ai tái lập. Chỉ cho biết LBP đa tỉ lệ riu2 toàn ảnh 54-d + GLCM đủ cho ~98.5% ở split gần giống ta | [N] |
| 8 | Gyimah/Luo/Fu: "ELBP" | | MRELBP (Liu 2016, TIP 25(3):1368-1381) chỉ có số Outex (99.7 mean), median filter + đa tỉ lệ, chịu nhiễu Gauss/blur ([PubMed](https://www.pubmed.gov/26829791/)). Không tìm thấy số ELBP/MRELBP trên NEU | ELBP/MRELBP: chỉ cho **ý tưởng lọc median trước LBP**, không có bằng chứng NEU | [V abstract] |
| 9 | Song & Yan 2013 (AECLBP gốc), Huang 2020 | | Không tìm thấy full text; AECLBP chỉ qua Luo (98.11) và Fu | | [Chưa kiểm] |
| 10 | Tan & Triggs, TIP 19(6):1635-1650, 2010 (LTP) | khuôn mặt, không phải thép | Giới thiệu LTP "ít nhạy nhiễu ở vùng phẳng hơn LBP" ([HAL](https://hal.archives-ouvertes.fr/hal-00565029)); chi tiết ngưỡng ± t và tiền xử lý Gauss/DoG chưa mở lại | | [V abstract], chi tiết [N] |
| 11 | Về In vs Sc | | Tìm không thấy bài LBP/NEU nào bàn riêng cặp In-Sc (chỉ Luo Table IX ở dòng 4). Một bài deep-learning (MobileNetV3, NEU-DET, [arXiv 2608.08589](https://arxiv.org/pdf/2608.08589)) có 2 lỗi/270: 1 Sc->In, 1 In->PS, giải thích "nét mảnh tuyến tính giống nhau" | Gợi ý cặp này khó cả với CNN, qua snippet search | [N] |

Kết luận: (i) **không có ablation đa tỉ lệ vs đơn tỉ lệ trên NEU** [V qua tìm kiếm; không phải bằng chứng là chưa ai làm]; (ii) bằng chứng thực nghiệm mạnh nhất cho "thêm gì thì tốt hơn LBP" là **thêm độ lớn (CLBP)**, +2 điểm Luo, +0.08 precision Gyimah, và **khử nhiễu** cho độ bền nhiễu; (iii) hsuhas154 là bằng chứng gián tiếp cho LBP đa tỉ lệ + GLCM, chưa kiểm độc lập.

## 2. Hai điểm yếu: cơ chế giả thuyết và cách kiểm rẻ chỉ trên val

Giả thuyết đều **[Suy luận]** trừ khi có nhãn khác. Chiều lỗi In<->Sc trên val chỉ vài ảnh, nên mọi so sánh đếm lỗi cần dùng thêm **out-of-fold (OOF) 5-fold stratified trên train gộp val (1530 ảnh)** làm *chẩn đoán* (không thay quy tắc chọn 1-SE; không dùng test). Cảnh báo: CV ngẫu nhiên có thể lạc quan nếu có near-duplicate.

| Ứng viên | In<->Sc | Nhiễu/blur | Cách kiểm rẻ (val/OOF, không test) | Chiều ứng viên |
|---|---|---|---|---|
| **A đa tỉ lệ** (16,2),(24,3) | Vệt dài mảnh (Sc) và vệt đứt đoạn (In) khác nhau về bề rộng/độ liên tục 2-3 px: (8,1) thấy cạnh 3x3, (16,2)/(24,3) thấy chuỗi dài hơn. Có thể giảm lỗi | Nội suy song tuyến ở R>1 hơi làm mượt (trung bình 4 điểm) nên nhiễu nhỏ có thể ít hơn; **nhưng khối (8,1) vẫn nằm trong vector và vẫn sập khi blur** nên toàn mô hình sập (nối vector = tích kernel RBF, một khối OOD kéo kernel về 0). Dự đoán: blur không cứu | Đếm lỗi In<->Sc OOF baseline vs C1/C2; `corrupt` val blur σ=1 và noise σ=5 rồi in phân phối nhãn dự đoán | Dễ |
| **B +GLCM** | contrast/dissimilarity theo góc 0 vs π/2 phân biệt vệt ngang vs dọc (giả thuyết). d<=4 vẫn ngắn | GLCM sau lượng tử 16 mức hấp thụ nhiễu nhỏ (Fu [N]); nhưng **với nối/tích kernel khối LBP chi phối** (mục 4) | Xem mục 4 | Trung bình |
| **C LBP + HOG thô** (cell 100x100, 9 bin, 2x2 block: ~36-144 chiều) | Hướng gradient toàn cục: vệt In trong lỗi quan sát nằm ngang, Sc đứng (quan sát từ ảnh lỗi trong `analysis_lbp_svm.md` mục 4, chưa kiểm trên cả tập). Chẩn đoán trước: histogram hướng gradient trung bình theo lớp trên train; nếu In và Sc chồng nhau thì HOG vô ích | Gradient nhạy nhiễu (slide T6 tr. 35, T7 tr. 25); chuẩn hóa block giảm ảnh hưởng độ sáng/tương phản và "nhiễu nhỏ" (T7 tr. 28) | Vẽ hướng trung bình In vs Sc (train, 20 dòng); nếu khác rõ mới ghép | Dễ giải thích (trong slide); hsuhas154 báo HOG thêm vào làm tệ [N] |
| **D thống kê cường độ** (mean, std, skew; slide T3 tr. 22-27 color moments) | Mức xám nền/vệt có thể khác In vs Sc; chưa có bằng chứng | **Phá bất biến độ sáng** của LBP: có thể làm tụt ±40 (hiện 89.6-90.4%) | In bảng mean/std theo lớp trên train: nếu In và Sc chồng nhau, loại | Rất rẻ nhưng rủi ro |
| **E1 CLBP_M** | Thêm độ lớn: vệt sâu (tương phản mạnh) vs mờ; bằng chứng gián tiếp dòng 1, 4, 5 | Không cứu nhiễu (Gyimah: CLBP 0.90 -> 0.50 từ 50 dB -> 30 dB) | OOF In<->Sc; corrupt val | Trung bình |
| **E2 làm mượt trước** Gaussian σ_s=1 (hoặc median 3x3) | Có thể hại (mất chi tiết 1 px của vệt mảnh) | **Nhắm thẳng điểm yếu 2**: Gaussian σ=1 hạ std nhiễu trắng còn ~0.28x ($\sqrt{1/(4\pi\sigma^2)}$, suy từ công thức); train cũng làm mượt nên blur σ=1 ở test thành tổng σ_eff≈1.41 vs 1, lệch ít hơn. Bằng chứng NEU: Gyimah dòng 5 | `corrupt` val trước/sau; sạch val không được tụt quá 1 SE | Dễ; **ngoài slide** (T6 chỉ nêu Sobel nhạy nhiễu) |
| **E3 LTP** (dấu ± với vùng chết ±t) | Không rõ | Vùng chết lọc chênh nhỏ do nhiễu; t cần > ~σ_nhiễu·√2; đồng thời mất chi tiết thật. Blur: chênh co về 0 < t nên **không** cứu blur | Luo: LTP chỉ +0.7 trên LBP [V] | Trung bình, thêm tham số t |
| **E4 Gabor/wavelet** | Bộ lọc có hướng hợp với vệt | Khó đoán | Không có số NEU tin cậy; không đề xuất | Khó |

## 3. Sự thật cài đặt quyết định tính khả thi

### 3.1 `skimage.feature.local_binary_pattern` (đã đọc docstring, chạy thử số bin, đọc mã nguồn `_texture.pyx` v0.25.0; môi trường local skimage 0.26.0) [V]

| `method` | Ý nghĩa (docstring) | Số bin (P,R)=(8,1) | (16,2) | (24,3) |
|---|---|---|---|---|
| `uniform` | uniform **+ bất biến xoay** (riu2): mã = số bit 1 nếu số lần đổi bit ≤ 2, ngược lại P+1 | **10** | **18** | **26** |
| `nri_uniform` | uniform, **không** bất biến xoay | **59** | **243** | **555** |
| `default` | LBP gốc 2^P | 256 | 65 536 | 16 777 216 |

Công thức: `uniform` -> P+2; `nri_uniform` -> P(P-1)+3 (2 hằng + P(P-1) uniform + 1 non-uniform). Đã xác nhận bằng chạy `max()+1` trên ảnh ngẫu nhiên 200x200 (10/18/26 và 59/243/555). Bản thân số bin lý thuyết cần dùng khi `np.bincount(minlength=...)`: ảnh ngẫu nhiên có thể không dùng hết bin (239/296 bin xuất hiện ở 243/555).

Chiều theo ô (g=2, 4 ô):

| Cấu hình | bin/ô | Tổng g=2 | Ghi chú |
|---|---|---|---|
| hiện tại (8,1) nri | 59 | 236 | |
| C1: (8,1) nri + (16,2) riu2 | 59+18=77 | 308 | |
| C2: + (24,3) riu2 | 59+18+26=103 | **412** | chính |
| C3: cả ba riu2 | 10+18+26=54 | 216 | đúng công thức Ojala 2002 |
| cả ba nri | 59+243+555=857 | 3428 (g=1: 857) | **loại**: 3428 chiều > 1260 mẫu, 10 000 pixel/ô rải trên 857 bin |

Cùng một cấu hình hình học: khoảng cách giữa hai điểm lấy mẫu liền kề trên vòng tròn là 2πR/P = π/4 ≈ 0.785 px cho cả ba cặp (8,1),(16,2),(24,3) (số học). Đó là lý do chúng đi chung một bộ.

Ngữ nghĩa lấy mẫu (từ `_local_binary_pattern`, v0.25.0) [V]:
- Toạ độ điểm p: `rr = -R·sin(2πp/P)`, `cc = R·cos(2πp/P)`, làm tròn 5 chữ số. p=0 là phía **đông**; tăng p đi **ngược chiều kim đồng hồ** (hàng giảm trước).
- Giá trị tại (r+rr, c+cc) dùng `bilinear_interpolation(..., mode='C', cval=0)`: **nội suy song tuyến từ 4 pixel kề** (trọng số theo phần lẻ), và **ngoài ảnh = 0**.
- So sánh: `texture[i] − image[r,c] >= 0` (cùng dấu `>=` với code ta).
- `uniform`: đếm số lần đổi bit **tuyến tính** từ i=0..P-2 (không vòng). Với chuỗi bit, "≤2 lần đổi tuyến tính" tương đương "≤2 lần đổi vòng", nên khớp định nghĩa Ojala (suy từ lập luận chẵn lẻ, không phải thí nghiệm).
- Ảnh phải là số nguyên (float cho cảnh báo); skimage ép về float64 bên trong.

Khác với LBP numpy hiện tại (P=8,R=1) của ta: ta lấy **8 pixel nguyên của lưới 3x3** (bốn góc cách √2 chứ không phải 1), skimage **nội suy** bốn góc ở (±0.7071, ±0.7071); biên: ta pad `edge`, skimage coi ngoài ảnh = 0. Hệ quả: mã pixel-by-pixel không trùng (đúng như comment trong notebook); nghĩa là **LBP(8,1) của ta và (8,1) của skimage là hai toán tử gần nhau, không phải cùng một**. Đa tỉ lệ nên dùng skimage cho (16,2),(24,3) và giữ numpy cho (8,1) (đã có số baseline), hoặc đổi cả ba sang skimage (sạch hơn, nhưng phải chạy lại baseline).

**Biên**: skimage để ngoài ảnh=0 làm hỏng viền R px: tỉ lệ pixel trong viền = 1 − ((200−2R)/200)² = 1.99% (R=1), 3.96% (R=2), 5.91% (R=3). Cách sửa 2 dòng: `np.pad(img, R_max+1, mode='edge')` rồi cắt lại sau LBP, đúng cách ta đang pad (nhất quán, và giữ cùng 200x200 cho lưới chia đều).

Mã cần có (chỉ nêu dạng, engineer viết):

```python
im = np.pad(img, 4, mode="edge")                       # >= R_max+1
code = local_binary_pattern(im, P, R, method)[4:-4, 4:-4]
nb = P+2 if method == "uniform" else P*(P-1)+3         # bin count
# per cell: np.bincount(code_cell.astype(int).ravel(), minlength=nb) / n_pixels
```

### 3.2 Ghép đặc trưng với SVM (đa tỉ lệ)
- Mỗi (tỉ lệ, ô) là một histogram L1=1; lấy sqrt (Hellinger) thì ‖√h‖₂=1 cho **mỗi khối dù 59 hay 18 bin**: các khối tự cân bằng, không cần chuẩn hóa thêm (khác GLCM, mục 4). Tổng ‖x‖² = #khối (4·S). Khi thêm khối, γ hiệu dụng của RBF đổi: cần chọn lại (C,γ) trong lưới nhỏ; nếu dùng quy tắc `gamma='scale'` (=1/(n_features·var)) thì tự co. Cấu hình hiện tại (C=10, c=1) đã được chọn cho baseline, nên so sánh C1/C2 với **cùng (C,c)** thiên về baseline; ghi chú trong báo cáo.
- Nối vector + RBF ≡ tích các RBF theo từng khối, cùng γ. Tích kernel PSD (Schur), tổng kernel PSD (cả hai thuộc kiến thức chuẩn, không trích nguồn).

### 3.3 Kernel dựng sẵn với SVC
- `SVC(kernel='precomputed')`: fit nhận Gram `(n_train, n_train)`, predict nhận `(n_test, n_train)` [V: [sklearn docs](https://scikit-learn.org/stable/modules/svm.html)]. Đã chạy thử trong venv local (sklearn 1.10.0): `probability=True` + `precomputed` chạy được, trả `predict_proba` đúng shape; `support_vectors_` rỗng (chỉ có `support_` chỉ số), nên **đếm tham số/MB cho báo cáo phải đọc `support_`**, không đọc `support_vectors_`.
- **Cảnh báo phiên bản**: sklearn 1.10 phát cảnh báo `probability` bị deprecate ở 1.9, sẽ gỡ ở 1.11 (`CalibratedClassifierCV(SVC(), ensemble=False)` thay thế). Kaggle phải ghi version (cell 0 đã log).
- Không cần precomputed cho cấu hình chính (nối vector + RBF là đủ); chỉ cần khi **tổng/trọng số kernel** (mục 4).

### 3.4 `graycomatrix` / `graycoprops` (đọc docstring + mã nguồn skimage 0.26.0 local) [V]
- `graycomatrix(image, distances, angles, levels=None, symmetric=False, normed=False)` -> `(levels, levels, n_d, n_θ)`; uint8 mặc định; kiểu khác phải đặt `levels`; `max(image) >= levels` -> ValueError. `symmetric=True` cộng `P + Pᵀ`; `normed=True` chia tổng (tổng 0 thì chia 1).
- `graycoprops(P, prop)`: `contrast`, `dissimilarity`, `homogeneity`, `energy` (=√ASM), `ASM`, `correlation`; bản 0.26.0 có thêm `entropy`, `variance`, `mean`, `std` (có thể không có ở bản Kaggle: [Chưa kiểm]).
- **Sửa ghi chú GLCM**: `correlation` khi σ_i hoặc σ_j < 1e-15 trả **1** (`results[mask_0] = 1` trong 0.26.0), không phải NaN. Phiên bản cũ có thể khác [Chưa kiểm].
- **Phát hiện mới, đã chạy kiểm**: offset được tính `row = round(sin(θ)·d)`, `col = round(cos(θ)·d)` (`_texture.pyx` dòng 56-57). Ở θ=π/4 và 3π/4: d=1 -> (±1,1); **d=2 -> round(1.414)=1 -> cùng (±1,1)**; d=4 -> round(2.83)=3 -> (3,3). Chạy thật với `distances=[1,2,4]`, 4 góc: `P[:,:,d=1,π/4] == P[:,:,d=2,π/4]` là **True**, tương tự 3π/4. Hệ quả: thiết kế 60-d trong ghi chú GLCM chứa **10 chiều trùng lặp** (2 góc chéo × 5 thuộc tính), và d=4 chéo thực ra là bước (3,3) (độ dài 4.24).

### 3.5 CLBP_M (dự phòng): định nghĩa và kiểm thử
Với P=8, R=1 trên lưới 3x3 nguyên: d_p = g_p − g_c; **S** = [d_p ≥ 0] (đúng LBP hiện tại); **M** = [|d_p| ≥ c], với c = trung bình |d_p| trên toàn ảnh (Guo, Zhang, Zhang, TIP 19(6):1657-1663, 2010 [N, chưa mở lại: cần xác nhận c là trung bình toàn ảnh hay toàn tập train]). Mã M 8 bit -> bảng tra 59 bin như S; histogram M mỗi ô nối sau histogram S: 118 bin/ô, **472 chiều**. Dùng nối (concatenate, CLBP_S_M của Guo) chứ không dùng histogram chung 2D S×M (59×59=3481 bin/ô: quá thưa). Bỏ thành phần "C" (center ≥ mean toàn ảnh): phụ thuộc độ sáng tuyệt đối, phá bất biến sáng.
Kiểm thử tính chất vì skimage không có CLBP: (i) chạy vòng lặp Python thuần so với bản vectorized trên 3 ảnh; (ii) nhân ảnh float với 2 -> mã S và M **không đổi**; cộng hằng -> không đổi (nếu trước khi ép uint8); (iii) tổng mỗi histogram = 1.

## 4. GLCM (hạng 3): cái cần sửa trong ghi chú GLCM nếu vẫn làm

1. **Offset trùng**: chọn `distances=[1,3]` (diagonal: (1,1) và round(2.12)=2 -> (2,2), khác nhau) thay vì [1,2,4]; hoặc chỉ dùng góc 0 và π/2 cho d lớn. Với 2 d × 4 góc × 5 thuộc tính (contrast, dissimilarity, homogeneity, energy, correlation) = 40 chiều (cùng cỡ Alamsyah 40-d [N]).
2. **Cách ghép: nối/tích kernel làm khối LBP kéo sập mô hình dưới nhiễu.** Nối vector rồi RBF = `K = K_lbp · K_glcm`. Khi nhiễu làm khối LBP lạc xa mọi điểm train, `K_lbp → 0` nên `K → 0` bất kể GLCM, mô hình rơi về hằng số bias (cùng hiện tượng "một lớp" như blur). **Tổng kernel** `K = (K_lbp + K_glcm)/2` giữ lại tín hiệu GLCM khi LBP lạc (ví dụ). Cần `precomputed` (mục 3.3). Đánh đổi: tổng kernel kém sắc hơn tích khi cả hai đều tin cậy (sạch). Dự đoán G3 cũ ("cao hơn >=10 điểm ở σ=5") **chỉ hợp lý với tổng kernel**; với nối/tích tôi dự đoán chênh nhỏ (xem `hypotheses.md` entry hôm nay).
3. **Chuẩn hóa khối**: `StandardScaler` fit train rồi chia √d; nếu dùng tổng kernel thì γ_glcm = 1/d_glcm (quy tắc scale), không quét.
4. **Tham số vẫn là điểm yếu viva**: `levels` (16), `d`, `angles`, bộ thuộc tính: không có quy tắc chung (Haralick 1973 [N] không đưa mức lượng tử "đúng"). Nói thẳng: chọn mặc định, không tối ưu.
5. Tự cài đối chiếu: đếm cặp `(i,j)` bằng `np.bincount(a*L+b, minlength=L*L)` rồi so với `graycomatrix` trên 3 ảnh (giống đối chiếu LBP).

## 5. Khuyến nghị và kế hoạch thí nghiệm

### 5.1 Xếp hạng (điểm 1-5, [Suy luận] của researcher)

| Phương án | Giải thích viva | Bằng chứng NEU | Chi phí/rủi ro | Tích |
|---|---|---|---|---|
| **A đa tỉ lệ (lai)** | 4: cùng LBP, thêm nội suy song tuyến | 3: gián tiếp (Luo) | 4: skimage, 412-d | **48** |
| **E1 CLBP_M** (dự phòng) | 4 | 4: trực tiếp CLBP>LBP trên NEU | 3: tự cài, không đối chiếu skimage | **48** (hòa, thua A vì phải tự cài + kiểm thử) |
| E2 làm mượt trước | 5 | 3 (Gyimah) nhưng chỉ cho nhiễu | 5 | 75 nhưng **chỉ chữa điểm yếu 2**, có thể hại sạch; dùng như *chẩn đoán/tiền xử lý*, không phải "đặc trưng giàu hơn" |
| B GLCM | 3 | 2 | 2 | 12 |
| C HOG thô | 5 | 2 (mâu thuẫn) | 3 | 30 |
| D thống kê | 5 | 1 | 4, rủi ro sáng | 20 |
| E3 LTP | 3 | 2 | 3 | 18 |

Tại sao A thắng/hòa CLBP_M về "chính": user yêu cầu "slightly richer but simple to defend" và A chỉ thêm *một tham số khái niệm* (bán kính). E1 mạnh hơn về bằng chứng, nên đặt dự phòng, không phải vì yếu. **Tôi không có bằng chứng nào cho thấy A sẽ tốt hơn E1**; thứ tự này là phán đoán về chi phí bảo vệ.

### 5.2 Điều user phải nói thật về chọn tham số
- (8,1),(16,2),(24,3) là bộ chuẩn của Ojala 2002 (giữ khoảng cách điểm ≈0.785 px), **không tối ưu cho NEU**. Phần lai (59 nri ở (8,1), riu2 ở các tỉ lệ sau) là **lựa chọn của mình, không có trong văn liệu**; lý do: nri ở P=16/24 cho 243/555 bin, quá thưa; riu2 ở (8,1) có thể bỏ hướng nét xước. C3 (cả ba riu2) tồn tại để kiểm chính giả thuyết đó.
- 2×2 và (C,c) kế thừa từ baseline; lưới nhỏ chỉ để bảo đảm công bằng, không hứa tối ưu.
- Val chỉ phân biệt được ~2 ảnh; cấu hình thắng trong 1 SE nghĩa là hòa, chọn đơn giản nhất. Đừng báo cáo "đa tỉ lệ tốt hơn" nếu chênh <1 SE hoặc McNemar không đạt.

### 5.3 Kế hoạch tối thiểu (3-4 cấu hình + 1 chẩn đoán, chọn bằng quy tắc 1-SE trên val, test chạm một lần)
| Cấu hình | Nội dung | Chiều (g=2) |
|---|---|---|
| C1 | (8,1) nri + (16,2) riu2 | 308 |
| C2 | C1 + (24,3) riu2 | 412 |
| C3 | cả ba riu2 (kiểm vai trò hướng) | 216 |
| C4 (dự phòng; chạy luôn hay chỉ khi C1-C3 không hơn baseline: do user quyết) | baseline + CLBP_M(8,1) | 472 |
| Chẩn đoán | baseline có Gaussian σ_s=1 trước LBP (không phải cấu hình ứng viên; chỉ báo clean/blur/noise val) | 236 |

Thứ tự "đơn giản" cho 1-SE: baseline < C3 < C1 < C2 < C4 (theo số chiều, rồi số khối; C3 ít chiều nhất). Đo thêm trên val: OOF 1530 đếm lỗi In<->Sc; corrupt val (blur σ=1, noise σ=5) kèm phân phối nhãn dự đoán. Đây là chẩn đoán, **không dùng để chọn cấu hình** (nếu không thì chọn theo corruption, và bất công với method khác trong nhóm).

### 5.4 Tám câu viva khó nhất

**Chính (đa tỉ lệ lai):**
1. *Nội suy song tuyến là gì, tại sao cần?* Điểm lấy mẫu (r+rr, c+cc) không nguyên; giá trị = trung bình có trọng số 4 pixel kề theo phần lẻ. Cần vì điểm trên đường tròn bán kính R≠1 không rơi vào pixel; nó cũng làm mượt nhẹ.
2. *LBP(8,1) của bạn khác `skimage` thế nào?* Ta dùng 8 pixel nguyên của 3x3 (góc cách √2); skimage nội suy bốn góc về khoảng cách 1; biên khác (edge vs 0). Hai toán tử gần nhau, mã pixel không trùng; chỉ so được số bin/share uniform.
3. *Tại sao trộn nri (8,1) với riu2 các tỉ lệ sau?* Giữ cái đã chạy, tránh 243/555 bin thưa; riu2 chỉ bỏ hướng ở tỉ lệ thô. Thừa nhận: không có trong văn liệu; C3 kiểm giả thuyết hướng.
4. *Uniform và riu2 là gì?* Uniform: ≤2 lần đổi bit vòng; riu2: mã = số bit 1 (0..P) cho uniform, P+1 cho non-uniform, nên P+2 bin và không đổi khi xoay.
5. *Tại sao 412 chiều với 1260 mẫu không overfit?* SVM RBF điều chỉnh bằng C; dùng val; learning curve chưa bão hòa. Không chứng minh được không overfit; val và test sẽ cho biết.
6. *Chọn (P,R) dựa vào gì?* Bộ Ojala 2002 với khoảng cách điểm π/4≈0.785 px; không tối ưu NEU.
7. *Tại sao đa tỉ lệ không cứu blur?* Khối (8,1) vẫn nằm trong vector; nối = tích kernel nên một khối lạc là kéo cả K về 0. Chỉ đo, không cam kết.
8. *Cải thiện 1-2 ảnh có ý nghĩa không?* Không: SE val 0.74 điểm ≈ 2 ảnh; McNemar chính xác; báo cáo là hòa.

**Dự phòng (CLBP_M):**
1. *LBP bỏ gì?* Chỉ giữ dấu của d_p = g_p − g_c; M giữ |d_p| nhị phân hóa theo ngưỡng c.
2. *c là gì, tại sao trung bình?* Trung bình |d_p| (toàn ảnh theo Guo [N]); chuẩn hóa tỉ lệ tương phản (nhân ảnh k>0 thì d_p và c cùng nhân k).
3. *Tại sao nối S và M thay vì 2D?* 59×59 bin/ô quá thưa với 1260 mẫu.
4. *Bất biến độ sáng/tương phản?* Cộng hằng: d_p không đổi; nhân: S và M không đổi (ngoại trừ làm tròn/clip uint8 và `>=`, đã đo ở `analysis_lbp_svm.md` mục 5).
5. *Vì sao M giúp In vs Sc?* Giả thuyết: biên độ chênh khác nhau; chứng cứ gián tiếp (Luo 99%, Gyimah +0.08), chưa chứng minh trên ảnh của ta.
6. *Có chống nhiễu không?* Không: Gyimah CLBP 0.90->0.50 từ 50 dB -> 30 dB.
7. *Kiểm tra cài đặt đúng thế nào khi skimage không có?* Vòng lặp tham chiếu + tính chất bất biến + tổng histogram=1.
8. *Tại sao bỏ thành phần C?* Phụ thuộc độ sáng tuyệt đối; phá tính bất biến, và nhiều bin hơn.

### 5.5 Đọc gì trước (nhanh)
**GLCM** (nếu vẫn học):
1. [skimage GLCM example](https://scikit-image.org/docs/stable/auto_examples/features_detection/plot_glcm.html) (URL tồn tại, 200; nội dung [Chưa kiểm]): chạy ví dụ, vẽ GLCM ảnh In và Sc.
2. Docstring `graycomatrix`/`graycoprops` (đã trích mục 3.4), và tự cài đếm cặp bằng `bincount`.
3. Haralick, Shanmugam, Dinstein, IEEE SMC 3(6):610-621, 1973 (đọc phần định nghĩa ma trận, 14 đặc trưng; [N]).
4. Slide T3 tr. 5 chỉ nêu tên "Color Correlogram" (gần GLCM nhất trong slide), chưa giải thích; GLCM **ngoài slide**.

**LBP đa tỉ lệ:**
1. Ojala, Pietikäinen, Mäenpää, TPAMI 24(7):971-987, 2002 ([IEEE](https://ieeexplore.ieee.org/document/1017623), bản hội nghị [Springer](https://link.springer.com/content/pdf/10.1007/3-540-45054-8_27.pdf)): mục về uniform/riu2 và multiresolution (nội dung cụ thể [N]).
2. [skimage LBP example](https://scikit-image.org/docs/stable/auto_examples/features_detection/plot_local_binary_pattern.html) (URL 200; nội dung chưa kiểm) + `_texture.pyx` dòng 117-150, 176-225 (đã đọc).
3. Luo 2018 Table VI, VIII, IX (đã đọc) để thấy NEU với đa tỉ lệ.
4. Gyimah 2021 Table III: để thấy LBP sập ngay ở 50 dB.

## 6. Chỗ người chấm khó tính sẽ vặn
- "Bạn nói multi-scale giúp; bằng chứng NEU?" -> Không có ablation tách; chỉ ghi các bài NEU đều dùng đa tỉ lệ, và ablation Outex (Luo Table VI). Kết luận phải đến từ số của ta.
- "Val 98.15% là 5 lỗi; bạn chọn bằng gì?" -> 1-SE 0.74 điểm; hầu như mọi thứ hòa; nói thẳng.
- "skimage `uniform` có phải uniform bạn dùng không?" -> Không, nó là riu2; code ta dùng `nri_uniform`.
- "Blur σ=1 đã về 1/6: bạn có sửa không?" -> Không bằng đặc trưng; chỉ chẩn đoán làm mượt; trung thực: không có tiền xử lý nào được tune trên test.
- "GLCM sao dùng d=1,3?" -> chỉ để tránh offset trùng do làm tròn của skimage; vẫn là chọn mặc định.
- "Near-duplicate NEU làm số cao?" -> chưa kiểm hợp lệ (dHash cho false positive nhiều); số 95.56% có thể lạc quan.

## 7. Chưa kiểm / hạn chế của ghi chú này
- Không chạy bất kỳ thí nghiệm trên dữ liệu NEU; mọi dự đoán về hiệu quả là [Suy luận]. Chỉ chạy kiểm số bin skimage, offset GLCM, `SVC(precomputed, probability=True)` trên dữ liệu giả.
- Chưa mở: Guo 2010 (CLBP), Tan & Triggs (chi tiết LTP/tiền xử lý), Song & Yan 2013, Huang 2020, Haralick 1973, Ojala 2002 toàn văn.
- Gyimah gọi dữ liệu là "NEU-DET" nhưng mô tả 6 lớp × 300 ảnh 200x200 (là NEU-CLS); SNR định nghĩa theo bài, không đổi trực tiếp sang σ của `corrupt`.
- Luo Table VIII là cài đặt riêng của tác giả, một lần chia ngẫu nhiên (chưa kiểm số lần lặp); lợi thế của họ CLBP là ~2 điểm trên 900 ảnh test.
