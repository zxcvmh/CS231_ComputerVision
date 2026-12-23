# GLCM và các lựa chọn làm giàu phương pháp LBP + SVM (NEU-CLS)

Nhãn nguồn: **[V]** đã đọc nguồn gốc/bảng số trong phiên này; **[N]** lấy từ ghi chú cũ trong `docs/theory/` (không tái kiểm); **[Chưa kiểm]** không xác minh được; **[Suy luận]** lập luận của researcher, không có nguồn. Số của các bài khác protocol (50/50, 80/20, CV) **không so trực tiếp** với 258/270 của ta.

## 0. Kết luận trước

1. **Nên thêm GLCM, nhưng chỉ MỘT khối nhỏ, toàn ảnh, 60 chiều** (mục 5). Lý do chính (đều là lập luận, chưa có thực nghiệm của ta): (a) LBP chỉ giữ dấu của chênh lệch, bỏ độ lớn; GLCM giữ độ lớn và hướng ở khoảng cách 1–4 px; (b) có bằng chứng gián tiếp là GLCM giảm ít hơn LBP-họ-hàng dưới nhiễu (Fu 2023: GLCM+SVM 88.1 -> 67.8, AECLBP+SVM 98.9 -> 39.9 [V]).
2. **Không có bài nào tách đóng góp của GLCM khi đặt thêm lên LBP trên NEU-CLS** [V qua các nguồn dưới]. Mọi bài đều đo "LBP+GLCM" như một khối. Vì vậy "GLCM sửa In<->Sc" là **giả thuyết**, không phải sự thật văn liệu.
3. **GLCM sẽ không tự sửa blur** (blur σ1–3 -> 16.7% = đoán một lớp). Cả LBP R=1 và GLCM d=1 đều là đặc trưng bậc cao tần; blur làm dịch cả hai. Đòn bẩy hợp lệ duy nhất theo protocol (corruption chỉ áp lúc eval) là tiền xử lý cố định hoặc đặc trưng thô hơn (mục 4).
4. **Rủi ro mới do GLCM**: GLCM KHÔNG bất biến độ sáng đơn điệu (LBP thì có). Thêm GLCM có thể làm robustness đổi sáng/tương phản (±20/±40, 0.5/0.75) tệ hơn LBP đơn. Cần chuẩn hóa độ sáng từng ảnh trước khi lượng tử hóa (mục 3.4).
5. Phương án thay thế xếp hạng: **multi-scale riu2 LBP** (đúng chuẩn văn liệu NEU, cùng ngân sách chiều) là hạng 2; HOG/Gabor không khuyến nghị.

## 1. Bộ slide mẫu của nhóm khác (`/home/zxcvmh/Downloads/CS231_CV_Slide.pdf`)

Đã đọc trang 1–21 (trang 22–24, thường là kết luận, tool không trả về; **chưa đọc**).
- Đề tài: phân loại chất liệu bề mặt, bộ Matador, 57 lớp, ảnh RGB 256x256, 7238 ảnh, split 70/15/15 seed 2026 (tr. 4, 15, 19).
- Cấu trúc: Giới thiệu (lý do, phát biểu bài toán ký hiệu D, L, x, y; thách thức) -> Phương pháp (3 hướng: thủ công, CNN tự học, pretrained) -> Thực nghiệm (dữ liệu, độ đo, bảng kết quả) -> Kết luận (tr. 2, 4, 7).
- Đặc trưng cổ điển: HOG (xám, 9 hướng, ô 16x16, block 2x2 -> 8100 chiều) nối với histogram HSV 3D (16x8x8 = 1024 chiều); SVM RBF OvO (tr. 8–11).
- Chi tiết đáng học: chuẩn hóa từng nhánh bằng `StandardScaler` rồi **chia √d** để hai khối đóng góp 50%-50% vào khoảng cách (HOG 8100 chiều át HSV 1024 chiều nếu không cân bằng: 88.8% vs 11.2%) (tr. 11). Đây là tiền lệ trực tiếp cho cách ghép LBP + GLCM ở mục 5.
- Chọn mô hình theo Val Macro-F1; báo Val và Test; kết quả cổ điển thấp (HOG+HSV+SVM: Test Acc 49.91%, Macro-F1 0.4384; HOG riêng 26.89%) so với ResNet-18 82.23% (tr. 21). Bài của họ chỉ báo 1 seed, không CI.
- Điểm yếu để ta tránh: không có CI/McNemar, không có phân tích lỗi theo lớp trong phần đã đọc, ghép đặc trưng không ablation.

## 2. Văn liệu: GLCM/Haralick trên NEU(-CLS)

| Nguồn | Đặc trưng / classifier | Protocol | Số | Ghi chú |
|---|---|---|---|---|
| Fu et al., Front. Neurorobot. 2023, [PMC9971584](https://pmc.ncbi.nlm.nih.gov/articles/PMC9971584/) [V] | GLCM, AELTP, AECLBP x SVM/NNC/MLR | "NEU", 80/20 (1440/360), test nhiễu Gauss SNR 20 dB | GLCM+SVM 88.1 -> 67.8 nhiễu; GLCM+NNC 89.7 -> 71.0; AECLBP+SVM 98.9 -> 39.9 | Không nêu tham số GLCM. Bằng chứng thực nghiệm duy nhất về GLCM vs LBP-họ-hàng dưới nhiễu. Test nhiễu nhưng cách train (sạch?) cần đọc kỹ [Chưa kiểm]. |
| Belila et al., Materials 17(23):5873, 2024, [PMC11642679](https://pmc.ncbi.nlm.nih.gov/articles/PMC11642679/) [V] | wavelet Haar + GLCM (5 thuộc tính) + LBP + thống kê bậc 1 + phổ, RFE, RBF-SVM | NEU-CLS, 10-fold CV, grid C, gamma | 99.67% (đặc trưng ghép); không có số của GLCM riêng | RFE làm giảm/ghép đặc trưng, không tách GLCM. Số rất cao + CV ngẫu nhiên: nghi near-duplicate [N]. |
| Luo et al., IEEE TIM 2018 (GCLBP), [bản chấp nhận](https://uhra.herts.ac.uk/id/eprint/7330/1/sun_aam.pdf) [V Table VIII] | LBP họ riu2 đa tỉ lệ + NNC | NEU 300/lớp, **150 train/150 test mỗi lớp**, ngẫu nhiên | LBP riu2 (8,1)+(16,2)+(24,3) / VAR: 95.21%, 864 chiều; CLBP S/M/C: 97.21%; ICNLP 99.11% | Không so GLCM. Ngữ cảnh cho multi-scale. Train/lớp = 150 (ta 210). |
| Appl. Sci. 9(24):5449 [N] ([MDPI](https://www.mdpi.com/2076-3417/9/24/5449)) | HOG, GLCM + SVM/LR | 70/20/10, 5-fold | GLCM+SVM 88.06; GLCM+HOG 92.22; HOG+SVM 78.61 | Chưa tái kiểm trong phiên này. |
| `hsuhas154/industrial-defect-analysis` (repo cá nhân, không bình duyệt) [V README + `configs/neu_baseline.yaml`](https://github.com/hsuhas154/industrial-defect-analysis) | LBP riu2 đa tỉ lệ (8,1),(16,2),(24,3) **toàn ảnh** + GLCM (32 mức, d = 1,2,4,8, 4 góc, 6 thuộc tính) = 102 chiều | 70/15/15 seed 42, split theo nhóm near-dup, test 269 | LBP+GLCM: LR 98.88, SVM 98.51, kNN 94.05; thêm HOG (1866-d) **không** tốt hơn (XGB 94.42, RF 90.71) | Giống split của ta. Số 1 ảnh = 0.37%. README nói HOG thêm vào làm SVM/LR tệ hơn. Không tách LBP/GLCM. Số 248 nhóm near-dup/1583 ảnh: chưa ai tái lập độc lập [N]. |
| Alamsyah et al., TURBO 15(2) 2026 [N] | LBP u (P8,R1; 10 bin, toàn ảnh) + GLCM 40-d, SVM RBF | 5-fold CV, không test riêng | LBP+GLCM Macro-F1 0.981 | LBP và GLCM không tách riêng; không trích "LBP đạt 98%". |
| Zaghdoudi et al., ICATS 2017 (GLCM + HOG + SVM, thép) [Chưa kiểm số gốc; số 90.16% từ [survey](https://Mdpi.Com/2227-9709/11/2/25) qua snippet] | | | 90.16% | Không rõ dataset có phải NEU không. Không dùng. |

Kết luận văn liệu: (i) GLCM riêng ~88–90% trên NEU (80/20, 70/20/10; **không so với ta**), thấp hơn LBP-họ-hàng sạch (98%) nhưng chịu nhiễu hơn; (ii) LBP+GLCM ghép luôn cao (≈98%) nhưng không bài nào tách phần góp của GLCM; (iii) tham số GLCM hầu như không được nêu (Fu, Belila không nêu; hsuhas154 nêu 32 mức, d=1,2,4,8).

## 3. GLCM: toán, thiết kế, API

### 3.1 Định nghĩa (Haralick–Shanmugam 1973; công thức theo [skimage docs](https://scikit-image.org/docs/stable/api/skimage.feature.html#skimage.feature.graycoprops) [V])
Ảnh xám đã lượng tử về `L` mức, `I in {0..L-1}^{H x W}`. Với độ dời `(d, θ)` (θ=0: pixel bên phải; θ=π/2: pixel phía trên, theo docstring skimage):

`P_{d,θ}(i,j) = #{p : I(p)=i, I(p + d·u_θ)=j}`, shape `(L, L)`.
- `symmetric=True`: đếm cả `(i,j)` lẫn `(j,i)` -> `P = Pᵀ`; `normed=True`: chia tổng nên `Σ P = 1` (xem như pmf cặp xám).
- Tensor trả về: `(L, L, #distances, #angles)`.
- Thuộc tính (mỗi `(d,θ)` một số): contrast `Σ P (i-j)²`; dissimilarity `Σ P |i-j|`; homogeneity `Σ P/(1+(i-j)²)`; ASM `Σ P²`; energy `√ASM` (**ASM và energy dư thừa, chỉ giữ một**); correlation `Σ P (i-μ_i)(j-μ_j)/√(σ_i²σ_j²)`. Docs không nói xử lý σ=0 (ảnh/vùng phẳng) -> correlation có thể NaN/chia 0 [Chưa kiểm]; phải kiểm `np.isfinite` trên 1800 ảnh.
- Chữ ký (đã xác nhận trên docs): `graycomatrix(image, distances, angles, levels=None, symmetric=False, normed=False)`; `graycoprops(P, prop='contrast')` trả mảng `(#d, #angles)`; uint8 mặc định, ảnh khác uint8 phải đặt `levels`. Tên cũ `greycomatrix` đã đổi từ v0.19.

### 3.2 Trực giác: LBP vs GLCM
| | LBP (u2, R=1) | GLCM |
|---|---|---|
| Thông tin | dấu của `g_p - g_c`, 8 láng giềng; histogram mẫu cục bộ | thống kê bậc 2 của **giá trị** cặp xám cách `d` px theo hướng `θ` |
| Độ lớn chênh | bỏ | giữ (contrast, dissimilarity) |
| Hướng | giữ một phần (mã không xoay-bất biến với `nri_uniform`) | giữ rõ (từng góc riêng) |
| Tầm | 1 px | `d` px (1,2,4) |
| Bất biến độ sáng đơn điệu | có | **không** (phụ thuộc mức tuyệt đối sau lượng tử) |
Cách này giải thích vì sao GLCM *có thể* bổ sung; nó không chứng minh In/Sc được sửa [Suy luận].

### 3.3 Lựa chọn thiết kế thường gặp
| Tham số | Lựa chọn thường gặp | Tác dụng/đánh đổi |
|---|---|---|
| `levels` | 8/16/32/64 (hsuhas154 dùng 32 [V]; Alamsyah/Fu không nêu) | ít mức -> ma trận dày, ước lượng ổn định, mất chi tiết biên độ thấp; nhiều mức -> ma trận thưa. Không có quy tắc chung; feature phụ thuộc mạnh vào lượng tử ([Haralick-invariant, PMC6386443](https://pmc.ncbi.nlm.nih.gov/articles/PMC6386443)). Với 40000 cặp/ảnh thì 16 mức (256 ô) ổn. |
| `distances` | 1 hoặc {1,2,4(,8)} | d lớn bắt cấu trúc thô hơn (nét xước dài) |
| `angles` | 0, π/4, π/2, 3π/4; hoặc trung bình 4 góc cho bất biến xoay | **không trung bình** nếu muốn hướng (xước thường theo hướng cán) |
| `symmetric`, `normed` | True, True (ví dụ skimage dùng cả hai) | bỏ hướng ± của cặp; thành pmf, độc lập kích thước ảnh |
| thuộc tính | contrast, dissimilarity, homogeneity, energy, correlation | 5 giá trị gần nhau về nghĩa (contrast ~ dissimilarity); tương quan nội bộ cao nhưng SVM RBF chịu được sau chuẩn hóa |
| toàn ảnh hay theo ô | toàn ảnh (hsuhas154 [V], Alamsyah [N]) | theo ô nhân chiều lên g² lần |

### 3.4 Chuẩn hóa và ghép với histogram LBP
- Chuẩn hóa độ sáng **trước** lượng tử: `lo, hi = np.percentile(img, [1, 99]); q = clip((img-lo)/(hi-lo),0,1)*(L-1)` rồi `astype(uint8)`. Không dùng min-max (nhiễu đẩy cực trị). Đây là lựa chọn của researcher [Suy luận]; trong repo/bài tham khảo không thấy.
- Đặc trưng GLCM có thang khác nhau (contrast ~ chục, homogeneity trong [0,1]) -> `StandardScaler` **fit trên train**, rồi chia `√d_glcm` (tiền lệ slide tham khảo tr. 11).
- Ghép với kernel đã tính sẵn: `K = K_lbp * K_glcm`, `K_lbp = exp(-γ1 ‖√h - √h'‖²)`, `K_glcm = exp(-γ2 ‖z - z'‖²)` (tích hai RBF = một RBF trên vector ghép có hai γ); đặt `γ2 = 1/60` (quy tắc "scale", không tinh chỉnh) để không thêm siêu tham số cần quét. Cần PSD: tích kernel PSD là PSD.

## 4. Phương án thay thế (so với GLCM)

| Phương án | Thêm gì | Chiều | Chi phí / độ khó cài | Giải thích viva | Bằng chứng NEU |
|---|---|---|---|---|---|
| **GLCM toàn ảnh** (khuyến nghị) | độ lớn + hướng, tầm 1–4 px, bậc 2 | +60 | thấp (đếm cặp bằng `np.bincount`, ~15 dòng) | dễ ("đếm cặp xám cạnh nhau"); nhiều tham số để bị vặn | gián tiếp (mục 2) |
| **LBP đa tỉ lệ riu2** (8,1)+(16,2)+(24,3) | tầm 1->3 px, bất biến xoay | 10+18+26 = 54 mỗi vùng (216 với g=2, ngang 236 hiện tại) | trung bình: lấy mẫu vòng tròn nội suy song tuyến (cần giải thích nội suy), đối chiếu `skimage` `method='uniform'` (= riu2, P+2 bin) | tốt: cùng lý thuyết LBP; [Ojala 2002, bản đa phân giải](https://link.springer.com/content/pdf/10.1007/3-540-45054-8_27.pdf) | có: Luo 2018 [V] (nhưng kèm VAR, NNC, không cô lập đa tỉ lệ) |
| **LBP trên ảnh Gauss-mượt** (σ_s≈1) | giảm nhạy nhiễu cao tần | +0 | 1 dòng (`cv2.GaussianBlur`) | Gaussian có trong T6 | RCLBP (Gyimah 2021, [arXiv 2112.04021](https://arxiv.org/abs/2112.04021)) dùng NL-means + wavelet trước CLBP để chống nhiễu; claim chi tiết [Chưa kiểm] vì PDF không đọc được |
| **riu2 thay u2 ở R=1** | bất biến xoay | 10 thay 59 | thấp | **Rủi ro**: xoay-bất biến bỏ hướng nét xước (Sc) -> có thể hại In/Sc [Suy luận] | Luo dùng riu2 |
| **LBP + HOG** | hướng gradient thô, ô 16x16, tầm xa | +1764..20736 | đã có kiến thức T7 | rất dễ (trong slide) | hsuhas154: thêm HOG làm SVM/LR **tệ hơn** [V]; Appl. Sci. 5449: GLCM+HOG 92.2 > GLCM 88.1 [N]. Không nhất quán. |
| **LBP + thống kê cường độ/gradient** (mean, std, skew, kurt, mean|∇|) | mức xám, độ tương phản toàn ảnh | ~6 | rất thấp | T2/T6 | Belila có thống kê bậc 1 [V] nhưng ghép lẫn |
| **Gabor** | bộ lọc hướng/tần số, rất hợp nét xước | 4 hướng x 3 tần x 2 thống kê = 24+ | trung bình, thêm 3–4 siêu tham số | khó hơn, ngoài slide | không có số NEU-CLS tin cậy; claim "Gabor phù hợp nhất" (Xiao 2017) chỉ từ snippet, dataset khác [Chưa kiểm] |
| **CLBP_M** (thêm độ lớn chênh vào LBP) | giữ độ lớn như GLCM nhưng cùng khung LBP | +10 mỗi vùng (ước lượng, chưa kiểm) | trung bình | rất mạch lạc với LBP | CLBP 97.21 vs LBP/VAR 95.21 (Luo [V], khác protocol) |

## 5. Khuyến nghị: MỘT thiết kế

**LBP(u2, P=8, R=1, 59 bin) x lưới 2x2 [giữ nguyên] + một khối GLCM toàn ảnh 60 chiều, ghép bằng tích kernel RBF.**

GLCM block: ảnh -> chuẩn hóa percentile 1–99 -> 16 mức -> `graycomatrix(distances=[1,2,4], angles=[0,π/4,π/2,3π/4], levels=16, symmetric=True, normed=True)` -> `graycoprops` x {contrast, dissimilarity, homogeneity, energy, correlation} -> `5 x 3 x 4 = 60` chiều -> StandardScaler (fit train) -> RBF với `γ2 = 1/60`.

Vì sao chọn cái này, không chọn cái khác:
- Ít bộ phận chuyển động nhất cho thêm *thông tin mới*: không đụng đến pipeline LBP đã chạy và đã đối chiếu `skimage`; chỉ cộng một khối độc lập, nên McNemar so trực tiếp "LBP" vs "LBP+GLCM" cùng split.
- Multi-scale riu2 đổi nhiều thứ cùng lúc (mã, số bin, lấy mẫu nội suy, mất hướng); khó quy nguyên nhân nếu kết quả đổi.
- Khối toàn ảnh (không lưới) tránh nhân chiều (E2 trong `hypotheses.md`: 4x4 đã quá thưa với 1260 mẫu).
- Có thể trình bày với 3 hình: ma trận GLCM của một ảnh Sc và một ảnh In ở θ=0 và θ=π/2.

**Bỏ gì để notebook gọn** (đề xuất): quét g=1,4,5 (giữ 1 và 2); kernel linear/chi2 (giữ RBF-sqrt); KNN; quét nhiều (C,γ) quá rộng. Giữ: chọn theo val và quy tắc 1-SE đã chốt.

**Cần bổ sung vào kiểm tra, không thêm thí nghiệm rộng**: (1) kiểm `isfinite` cho feature GLCM; (2) kiểm tra chéo: tự cài đếm cặp bằng numpy và so `graycomatrix` trên 3 ảnh (đối chiếu giống cách đã làm với LBP).

## 6. Giả thuyết kiểm chứng được (cũng đã ghi vào `docs/hypotheses.md`)

- **G1** val/test của LBP+GLCM cao hơn LBP đơn 0–3 điểm; với 270 ảnh phần lớn sẽ không đạt McNemar p<0.05. Sai nếu: tụt (< -1) hoặc tăng > 4.
- **G2** In<->Sc giảm từ 7/12 lỗi xuống <=4 lỗi trên test (ghi chú: số rất nhỏ, chỉ đếm). Sai nếu >= 6. Lý do: contrast/dissimilarity theo góc 0 vs π/2 phân biệt nét dài có hướng và dải dày; nhưng d<=4 vẫn là tầm ngắn, nên không chắc.
- **G3** nhiễu σ=5: LBP+GLCM cao hơn LBP đơn >= 10 điểm; σ=20: cả hai gần chance (<= 25%). Lý do: lượng tử 16 mức (độ rộng bin 16) hấp thụ một phần nhiễu nhỏ; LBP R=1 đổi dấu ngẫu nhiên.
- **G4** đổi sáng ±40 và tương phản 0.5: nếu **không** chuẩn hóa percentile, LBP+GLCM thấp hơn LBP đơn >= 10 điểm; có chuẩn hóa thì chênh < 5 điểm. Lý do: LBP bất biến đơn điệu, GLCM thì không.
- **G5** blur σ1–3: LBP+GLCM vẫn <= 30% (không sửa blur). Sai nếu > 50%.
- **G6** (chỉ nếu chạy phương án hạng 2) multi-scale riu2 cùng ngân sách chiều: val trong 1 SE của LBP đơn; giảm lỗi nhiễu nhỏ.

## 7. Viva: 8 câu hỏi về GLCM

1. **GLCM là gì, kích thước?** Ma trận đếm số cặp pixel `(i, j)` cách nhau `(d, θ)`; shape `(L, L)` cho mỗi `(d, θ)`; skimage trả `(L, L, #d, #θ)`. Chuẩn hóa tổng bằng 1 thì là pmf của cặp xám.
2. **Vì sao lượng tử về 16 mức?** `256x256` ô thì với 40000 cặp mỗi ảnh gần như toàn 0 và chiều quá lớn; 16 mức cho ma trận dày hơn. Đánh đổi là mất biên độ nhỏ; không có quy tắc chung (cần nói "chọn, không tối ưu", và ghi trong báo cáo).
3. **`symmetric=True` làm gì, vì sao dùng?** Đếm cả `(i,j)` và `(j,i)`, nên `P = Pᵀ`; đặc trưng không phụ thuộc chiều đi (trái->phải vs phải->trái).
4. **Contrast, dissimilarity, homogeneity nói gì?** Contrast `Σ P (i-j)²` phạt mạnh chênh lớn; dissimilarity `Σ P |i-j|` tuyến tính; homogeneity `Σ P/(1+(i-j)²)` lớn khi các cặp gần đường chéo (vùng phẳng). Energy = √ASM, đo độ tập trung của pmf. Energy và ASM dư thừa nên chỉ giữ một.
5. **GLCM khác LBP chỗ nào, vì sao hai cái bổ sung nhau?** LBP chỉ giữ dấu, bất biến đơn điệu; GLCM giữ độ lớn và hướng nhưng không bất biến độ sáng. Bổ sung nhau về loại thông tin, đây là lập luận, chưa phải kết quả đo.
6. **Vì sao không trung bình 4 góc?** Trung bình cho bất biến xoay nhưng mất hướng; vết xước có hướng ưu tiên nên hướng là tín hiệu. Đánh đổi: nhạy xoay ảnh (NEU không xoay).
7. **Ghép hai khối thế nào cho công bằng?** `StandardScaler` rồi chia `√d` (như slide tham khảo tr. 11), hoặc tích hai RBF với `γ2 = 1/60`; tránh để khối lớn chiếm khoảng cách. Tích kernel PSD nên hợp lệ với `SVC(kernel='precomputed')`.
8. **Nếu kết quả không tăng thì sao? Nếu tăng 1 điểm?** Với test 270 ảnh, 1 ảnh = 0.37%, chênh < 1–2 điểm không có ý nghĩa; so cặp bằng McNemar chính xác trên cùng ảnh; chọn cấu hình bằng val, không bằng test.
9. (bonus) **Correlation bị NaN khi nào?** Khi `σ_i` hoặc `σ_j` bằng 0 (ma trận một mức, ví dụ vùng phẳng); docs skimage không nêu cách xử lý [Chưa kiểm], nên phải kiểm `isfinite`.

## 8. Chỗ người chấm khó tính sẽ vặn

- "GLCM không có trong slide; sao biết nó có ích?" -> Chỉ có bằng chứng gián tiếp ở mục 2; phải thừa nhận không tách được đóng góp, và dựa vào ablation hai cấu hình của chính ta (LBP vs LBP+GLCM) trên cùng val/test.
- "Tham số `levels`, `distances`, `angles` chọn dựa trên gì?" -> hsuhas154 dùng 32 mức, d=1,2,4,8 (repo cá nhân) và ta chọn 16 mức, d=1,2,4 theo ngân sách chiều, không tinh chỉnh. Nói thẳng là lựa chọn mặc định, không có quy tắc chung.
- "Test 270 ảnh mà nói thêm GLCM tốt hơn 2 ảnh?" -> Không kết luận; báo CI Wilson và McNemar.
- "Near-duplicate trong NEU?" -> hsuhas154 báo 248 nhóm/1583 ảnh [N, chưa tái lập độc lập]; dHash của ta cho false positive nhiều (`hypotheses.md` E4); split của ta không theo nhóm nên 95.56% có thể lạc quan. Cần nói rõ trong báo cáo.
- "Vì sao blur phá hết (16.7%)?" -> chuẩn bị giải thích: blur làm các chênh lệch cục bộ thu về 0, mã LBP dồn vào vài mẫu mịn (ví dụ gần như toàn "phẳng/đơn điệu"), histogram rời xa phân bố train; mô hình SVM chưa thấy dạng này nên rơi về một lớp [Suy luận, nên xác minh bằng việc in phân bố nhãn dự đoán và histogram trung bình].
- "Bất biến độ sáng của LBP có còn khi thêm GLCM không?" -> Không còn trọn vẹn; đó là lý do chuẩn hóa percentile.

## 9. Nguồn chưa đọc/không xác minh được
Zaghdoudi 2017 (full text), Xiao 2017 (Gabor), RCLBP (arXiv 2112.04021; PDF fetch không đọc được text, chỉ dùng abstract qua search), trang 22–24 của slide mẫu, Appl. Sci. 9(24):5449 (chỉ từ ghi chú cũ).
