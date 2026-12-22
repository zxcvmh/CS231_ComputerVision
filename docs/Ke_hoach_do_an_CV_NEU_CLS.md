# Kế hoạch Đồ án Môn học Thị giác Máy tính (CS231) — Phân loại Khuyết tật Bề mặt Thép (NEU-CLS)

> **Mục tiêu:** Đạt mức **Xuất sắc (95–100 điểm)** theo Phiếu đánh giá đồ án môn học (UIT), đồng thời đảm bảo **sinh viên mới học CV hiểu rõ bản chất toán học & kiến trúc** và **chạy thực nghiệm nhẹ nhàng trên Kaggle GPU miễn phí**.

---

## 1. Chiến lược "Ăn điểm" theo Phiếu đánh giá UIT

Dựa trên bảng điểm chi tiết trong phiếu đánh giá (thang 100 điểm, chấm riêng từng thành viên):

1. **Mục 3 chiếm tới 30/100 điểm** (*"Trình bày dễ hiểu và làm nổi bật điểm khác biệt giữa các phương pháp"*):
   - Nếu cả 3 bạn cùng chọn 3 mạng CNN na ná nhau (ví dụ ResNet50, VGG16, DenseNet121) thì rất khó phân biệt bản chất và kết quả đều bão hòa ~99%.
   - **Giải pháp:** 3 thành viên đại diện cho **3 bước tiến hóa của Thị giác máy tính** (Đặc trưng thủ công $\rightarrow$ CNN thuần túy $\rightarrow$ Cơ chế Attention / Transformer).
2. **Mục 2.1 chiếm 15/100 điểm** (*"Phát biểu bài toán"*):
   - Cần phát biểu chặt chẽ cả **bối cảnh công nghiệp**, **ký hiệu toán học** (Input/Output), và **3 thách thức thị giác đặc thù của tập NEU-CLS** (biến thiên độ sáng, khác biệt nội lớp lớn, tương đồng liên lớp cao).
3. **Mục 4.4 (5 điểm) & Mục 5 (5 điểm)**:
   - Bắt buộc có **chương trình Demo trực quan** và **thực nghiệm mở rộng (Ablation Study) khác tài liệu gốc**, kèm phân tích các ca dự đoán sai (*Error Analysis*).
4. **Mục 6 (5 điểm)**:
   - Nội dung slide trình bày đầy đủ, dễ hiểu, **lưu ý bắt buộc đánh số trang**.

---

## 2. Đề xuất 3 Hướng cho 3 Thành viên (Lựa chọn Phương pháp)

Mỗi thành viên phụ trách **1 hệ tư tưởng (paradigm)**. Dưới đây là các lựa chọn từ dễ hiểu nhất đến nâng cao nhẹ để từng bạn chọn theo sở thích:

### Thành viên 1: Đặc trưng Thủ công + Học máy Truyền thống (Classical CV + ML)
> **Vai trò trong nhóm:** Làm nền tảng chuẩn môn Nhập môn CV — giúp cả nhóm hiểu *"trước khi có Deep Learning, con người trích xuất kết cấu và cạnh của vết lỗi thép bằng toán học như thế nào"*. Chạy CPU vài giây là xong.

| Lựa chọn | Phương pháp cụ thể | Độ dễ hiểu | Vì sao nên chọn? |
|---|---|---|---|
| **Option 1A (Khuyên dùng)** | **LBP + HOG + SVM (RBF/Linear)** | ⭐⭐⭐⭐⭐ | Cực kỳ trực quan: **LBP** bắt vi kết cấu bề mặt (`pitted_surface`, `patches`, `crazing`), còn **HOG** bắt hướng cạnh/gradient (`scratches`, `inclusion`). Ghép 2 vector đặc trưng lại đạt ~90–94% trên NEU-CLS. |
| **Option 1B** | **GLCM (Haralick) + Bộ lọc Gabor + Random Forest / SVM** | ⭐⭐⭐⭐ | Kinh điển cho phân tích texture bề mặt: GLCM đo thống kê đồng xuất hiện mức xám (contrast, homogeneity, energy), Gabor đo phản hồi theo nhiều tần số & góc xoay. |
| **Option 1C** | **Bag of Visual Words (SIFT/ORB + K-Means + SVM)** | ⭐⭐⭐⭐ | Đúng giáo trình CS231 kinh điển. Rất hay để phân tích vì sao keypoint rời rạc hoạt động kém hơn đặc trưng mật độ dày (LBP/HOG) trên bề mặt thép mờ. |

---

### Thành viên 2: Mạng Tích chập Thuần túy & Học chuyển giao (Pure CNN & Transfer Learning)
> **Vai trò trong nhóm:** Cầu nối từ *"bộ lọc cố định do người viết"* (TV1) sang *"bộ lọc tích chập tự học theo phân cấp"* (tầng nông học cạnh/vân, tầng sâu học hình thái vết lỗi).

| Lựa chọn | Phương pháp cụ thể | Độ dễ hiểu | Vì sao nên chọn? |
|---|---|---|---|
| **Option 2A (Khuyên dùng)** | **ResNet-18 (Transfer Learning)** | ⭐⭐⭐⭐⭐ | Kiến trúc sáng sủa, rất dễ vẽ khối **Residual Block** $y = F(x) + x$ lên slide để giải thích cách chống triệt tiêu đạo hàm. Cực dễ trích xuất bản đồ nhiệt **Grad-CAM**. |
| **Option 2B** | **MobileNetV2 hoặc MobileNetV3-Small** | ⭐⭐⭐⭐ | Góc nhìn triển khai thực tế tại nhà máy thép (camera nhúng/Edge): giải thích **Depthwise Separable Convolution** giúp giảm 8–10 lần tham số so với CNN thường mà độ chính xác vẫn ~98–99%. |
| **Option 2C** | **Tự code Custom CNN 4 tầng + đối sánh với VGG16** | ⭐⭐⭐⭐⭐ | Tự tay thiết kế `Conv -> BatchNorm -> ReLU -> MaxPool` giúp sinh viên mới học hiểu tận gốc kích thước tensor, receptive field, số tham số, rồi so với mạng pretrained. |

---

### Thành viên 3: Cơ chế Attention hoặc Vision Transformer Gọn nhẹ (Modern CV)
> **Vai trò trong nhóm:** Nêu bật hạn chế của tích chập thuần túy ở TV2 (*xử lý vùng nền thép lành và vùng vết lỗi nhỏ với trọng số ngang nhau, tầm nhìn cục bộ*) $\rightarrow$ giải quyết bằng **Attention**.

| Lựa chọn | Phương pháp cụ thể | Độ dễ hiểu | Vì sao nên chọn? |
|---|---|---|---|
| **Option 3A (Khuyên dùng nhất)** | **ResNet-18 + CBAM (Convolutional Block Attention Module)** | ⭐⭐⭐⭐⭐ | **Điểm vàng cho SV mới học:** Tự code module CBAM chỉ ~35 dòng PyTorch gắn vào chính ResNet-18 của TV2. Cực dễ giải thích 2 câu hỏi: *Channel Attention* ("chú ý kênh đặc trưng nào?") và *Spatial Attention* ("chú ý vùng tọa độ nào trên tấm thép?"). So sánh trực diện 1-1 với TV2. |
| **Option 3B** | **ViT-Tiny hoặc Swin-Tiny (qua thư viện `timm`)** | ⭐⭐⭐ | Đại diện hướng Transformer: chia ảnh thành các patch $16 \times 16$, dùng **Self-Attention** để kết nối ngữ cảnh toàn cục (hợp với vết nứt mạng nhện `crazing` hay vết xước dài `scratches`). |
| **Option 3C** | **EfficientNet-B0 (MBConv + Squeeze-and-Excitation Attention)** | ⭐⭐⭐⭐ | Kết hợp Compound Scaling (cân bằng độ sâu - độ rộng - độ phân giải) và cơ chế chú ý kênh SE-Block. |

> **Tổ hợp "Đẹp & Dễ hiểu nhất" cho nhóm mới học CV:**
> - **TV1:** `LBP + HOG + SVM`
> - **TV2:** `ResNet-18` (Pretrained)
> - **TV3:** `ResNet-18 + CBAM Attention` *(hoặc `ViT-Tiny` nếu TV3 muốn tìm hiểu Transformer)*
>
> **Mạch thuyết trình:** Bộ lọc toán học tay (TV1) $\rightarrow$ Bộ lọc tích chập tự học (TV2) $\rightarrow$ Tích chập có cơ chế tập trung sự chú ý vào vùng khuyết tật (TV3).

---

## 3. Thiết kế Thực nghiệm Chuẩn & Nhẹ trên Kaggle

### 3.1. Giao thức chia dữ liệu cố định (Tránh rò rỉ dữ liệu & so sánh công bằng)
- Tập `NEU-CLS` gồm **1.800 ảnh grayscale kích thước `200×200`** (`.bmp`), 6 lớp × 300 ảnh/lớp: `Crazing (Cr)`, `Inclusion (In)`, `Patches (Pa)`, `Pitted Surface (PS)`, `Rolled-in Scale (RS)`, `Scratches (Sc)`.
- **Quy tắc bắt buộc:** Chạy 1 script duy nhất tạo file `splits.csv` theo **Stratified Split (`seed = 42`)**:
  - **Train:** 70% = **1.260 ảnh** (210 ảnh/lớp)
  - **Validation:** 15% = **270 ảnh** (45 ảnh/lớp) — dùng chọn hyperparameter & lưu checkpoint tốt nhất.
  - **Test:** 15% = **270 ảnh** (45 ảnh/lớp) — **khóa cứng**, chỉ chạy đánh giá đúng 1 lần cuối để lập bảng so sánh chung.

### 3.2. Độ đo đánh giá (Mục 4.2 — 10 điểm)
1. **Accuracy tổng thể** & **Macro Precision / Macro Recall / Macro F1-score**.
2. **Per-class Recall & Confusion Matrix (6×6):** Giải thích rõ trong dây chuyền cán thép, bỏ sót lỗi nguy hiểm như vết nứt `crazing` hay tạp chất `inclusion` (Recall thấp) gây hậu quả nghiêm trọng hơn báo nhầm.
3. **Độ đo hiệu năng thực tế:** Thời gian xử lý trung bình **1 ảnh (ms/image)** và **Số lượng tham số / Kích thước model (MB)**.

### 3.3. Quy trình chạy trên Kaggle để tiết kiệm tài nguyên máy
1. Tạo **1 Kaggle Dataset riêng của nhóm** chứa thư mục `NEU-CLS` + file `splits.csv`.
2. Dựng **1 Notebook khung (Template)** có sẵn hàm đọc `splits.csv` và hàm tính đủ bộ metric + vẽ Confusion Matrix.
3. Ba thành viên fork Notebook đó ra chạy trên **Kaggle GPU T4 miễn phí**:
   - Với 1.260 ảnh `200×200` (resize `224×224`), train ResNet-18 hoặc CBAM 30 epochs trên GPU T4 chỉ mất **~1.5 – 3 phút/lần chạy**.
4. Sau khi train xong, tải file trọng số (`.joblib`, `.pth`) về máy cá nhân để chạy **App Demo**.

---

## 4. Đề xuất các Ablation Study "Nhẹ nhàng nhưng Đào sâu" (Ăn điểm Mục 4.4 & 5)

> **Lưu ý thực tế:** Nếu dùng 100% tập train + Pretrained CNN, độ chính xác trên NEU-CLS dễ chạm ngưỡng **99%**, khiến chênh lệch giữa TV2 và TV3 chỉ là 1–2 tấm ảnh. Các Ablation dưới đây chạy rất nhanh (< 10 phút trên Kaggle) nhưng giúp bóc tách bản chất rất rõ:

### Ablation 1 (Cho TV1 — Hiểu bản chất đặc trưng): Tách lẻ vs. Kết hợp đặc trưng & Tiền xử lý CLAHE
- So sánh 4 cấu hình: `Chỉ LBP` vs `Chỉ HOG` vs `LBP + HOG` vs `CLAHE (cân bằng sáng cục bộ) + LBP + HOG`.
- **Insight kỳ vọng:** Nhìn F1 từng lớp sẽ thấy `HOG` giỏi bắt `scratches` (có hướng cạnh rõ) nhưng yếu ở `pitted_surface` (lỗ rỗ li ti); `LBP` thì ngược lại; khi ghép `LBP + HOG` hai bên bù trừ nhau.

### Ablation 2 (Cho TV2 & TV3 — Hiểu bản chất Transfer Learning): Scratch vs. Freeze Backbone vs. Full Fine-tuning
- So sánh 3 chế độ huấn luyện trên cùng kiến trúc:
  1. *Train from Scratch* (khởi tạo trọng số ngẫu nhiên).
  2. *Feature Extractor* (đóng băng toàn bộ backbone ImageNet, chỉ train tầng Linear cuối).
  3. *Full Fine-tuning* (mở khóa tinh chỉnh toàn mạng với learning rate nhỏ `1e-4`).
- **Insight kỳ vọng:** Dù ImageNet là ảnh màu tự nhiên khác hẳn ảnh xám bề mặt thép, các bộ lọc cạnh/kết cấu ở tầng đầu vẫn tái sử dụng rất tốt và hội tụ nhanh.

### Ablation 3 (Cho cả nhóm — Kịch bản khan hiếm dữ liệu / Low-Data Regime) ⭐ *Rất khuyến khích*
- Giữ nguyên tập Test 270 ảnh, thử huấn luyện cả 3 phương pháp khi chỉ có **10% (21 ảnh/lớp)**, **25% (52 ảnh/lớp)**, **50%**, và **100%** dữ liệu Train.
- **Insight kỳ vọng:** Khi dữ liệu ít (giống thực tế nhà máy mới vận hành ít mẫu lỗi), mô hình học từ đầu dễ overfit, trong khi `LBP+HOG+SVM` và `Transfer Learning + Attention` giữ độ ổn định ra sao? Biểu đồ đường (Line chart) 4 mốc này rất thuyết phục hội đồng.

### Ablation 4 (Kiểm thử độ bền vững - Robustness trước nhiễu camera nhà máy)
- **Không cần train lại!** Lấy đúng 3 model tốt nhất của 3 bạn, đem chấm trên tập Test bị biến đổi giả lập môi trường nhà máy:
  - Thay đổi độ sáng/tương phản ($\gamma = 0.6, 1.4$) do đèn chiếu bề mặt thép không đều.
  - Thêm nhiễu Gaussian hoặc làm mờ chuyển động nhẹ (*Motion Blur* — giả lập băng chuyền thép chạy nhanh).
- **Insight kỳ vọng:** Phương pháp thủ công (LBP/HOG) nhạy cảm với nhiễu/độ sáng thế nào so với CNN và Attention?

### Ablation 5 (Giải thích hộp đen bằng Grad-CAM & Phân tích ca sai - Error Analysis)
- Vẽ song song trên cùng 1 tấm ảnh thép: **Ảnh gốc** $\rightarrow$ **Ảnh đặc trưng HOG / bản đồ LBP (TV1)** $\rightarrow$ **Grad-CAM của ResNet-18 (TV2)** $\rightarrow$ **Grad-CAM của ResNet-18 + CBAM (TV3)**.
- In ra **toàn bộ các ảnh bị đoán sai** trên tập Test (thường chỉ 2–15 ảnh) để nhóm phân tích nguyên nhân (ví dụ: ảnh chứa đồng thời `inclusion` và `scratches` chồng lên nhau).

---

## 5. Lộ trình Thực hiện 4 Giai đoạn & Phân công

| Giai đoạn | Công việc chung & Phân công | Sản phẩm đầu ra (Mapping Phiếu chấm) |
|---|---|---|
| **Tuần 1: Khởi tạo & EDA** | - Tải `NEU-CLS`, kiểm tra kích thước/mức xám, tạo `splits.csv` cố định.<br>- Vẽ biểu đồ phân phối độ sáng (histogram mức xám) của 6 lớp & bảng ảnh minh họa đặc trưng từng lỗi.<br>- Đẩy Dataset lên Kaggle. | Đủ tư liệu cho **Mục 1 (5đ)**, **Mục 2.1 (15đ)**, **Mục 2.2 (5đ)**, **Mục 4.1 (10đ)**. |
| **Tuần 2: Baseline 3 Phương pháp** | - **TV1:** Code notebook `LBP + HOG + SVM` + trực quan hóa ảnh HOG/LBP.<br>- **TV2:** Code notebook `ResNet-18` + vẽ learning curves (loss/acc).<br>- **TV3:** Code notebook `ResNet-18 + CBAM` (hoặc `ViT-Tiny`). | Chạy xong bảng kết quả chính trên cùng tập Test cho **Mục 3 (30đ)**, **Mục 4.2 (10đ)**, **Mục 4.3 (5đ)**. |
| **Tuần 3: Ablation & Giải thích** | - Mỗi thành viên chạy 1–2 Ablation nhẹ (Tách đặc trưng, Scratch vs Fine-tune, Low-data 10%–100%, hoặc Robustness).<br>- Trích xuất Grad-CAM & tổng hợp các ảnh đoán sai. | Ăn điểm **Mục 4.4 - thực nghiệm khác tài liệu (5đ)** & **Mục 5 - nhận xét/kết luận (5đ)**. |
| **Tuần 4: App Demo & Slide** | - Dựng App **Streamlit / Gradio** chạy nhẹ trên laptop: upload 1 ảnh thép $\rightarrow$ hiện dự đoán + xác suất của cả 3 mô hình (TV1, TV2, TV3) + ảnh HOG/Grad-CAM.<br>- Làm slide (**nhớ đánh số trang!**) & luyện Q&A chéo giữa 3 bạn. | Hoàn thiện **Mục 4.4 - Demo**, **Mục 6 - Slide có đánh số trang (5đ)**, **Mục 7 - Hỏi đáp (5đ)**. |
