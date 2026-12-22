# Giao thức chung cho nhóm: phân loại NEU-CLS (CS231)

> **⚠️ Cảnh báo: file này do AI (Claude, cùng các agent phụ) soạn.** Nó có thể sai, thiếu, hoặc nghe rất hợp lý nhưng không đúng. **Đừng tin 100%, và đừng thấy hợp lý thì tin.** Mỗi người nên tự kiểm tra lại: mở nguồn gốc, tự tính lại các con số, thử thực tế (nhất là các mục gắn **[Chưa kiểm]**). Mọi thứ ở đây là **đề xuất để nhóm xem xét và phản biện**, không phải quy định. Nếu thầy hỏi thì phải tự giải thích được bằng hiểu biết của mình, không phải bằng "tài liệu nói vậy".

Mục đích: để ba người chạy riêng ba phương pháp khác nhau mà vẫn so sánh công bằng và tái lập được. Mọi thứ dưới đây chỉ khác nhau ở **phương pháp**; dữ liệu, cách chia, đầu ra và cách chấm điểm là **một**.

Cách đọc nhãn độ tin cậy:
- **[Đã kiểm]** đã đọc trực tiếp nguồn hoặc tự tính.
- **[Chưa kiểm]** lấy từ kiến thức chung hoặc tìm kiếm, chưa mở lại nguồn. Cần thử trước khi tin.
- **[Đề xuất]** là quy ước đề nghị nhóm thống nhất, không phải sự thật.

Mọi con số accuracy trong các plan trước (90–95%, 98–99%...) là **phỏng đoán chưa kiểm chứng**. Đừng trích như kết quả.

---

## 1. Dataset

- NEU-CLS: 1800 ảnh xám 200×200, 6 lớp × 300 (Cr, In, Pa, PS, RS, Sc). Trang chính thức của tác giả: <https://faculty.neu.edu.cn/songkechen/zh_CN/zdylm/263270/list/index.htm> **[Đã kiểm]**. Trang chỉ ghi "xin trích dẫn", không nêu giấy phép.
- **Bản gốc không có split train/val/test** **[Đã kiểm]** (trang chính thức không nhắc split). Mỗi paper tự chia (Luo 2019: 50/50; Gyimah 2021: 80/20), nên số công bố chỉ so được khi cùng protocol.
- **Cẩn thận với bản Kaggle.** Nhiều bản "NEU" trên Kaggle thực ra là NEU-DET (có file `.xml` bounding box) và đã chia sẵn theo cách của người đăng, ví dụ bản `kaustubhdikshit/neu-surface-defect-database` chia 1440/360 **[Đã kiểm qua danh sách file]**. Bản có vẻ là NEU-CLS gốc, chưa chia: `chinmoydeb785/neu-cls` (1800 file `.bmp`, mỗi lớp 300, tên `Cr_1.bmp`...) **[Đã kiểm danh sách file; chưa tải, chưa so nội dung với bản tác giả]**.
- Trích dẫn: K. Song & Y. Yan, *A noise robust method based on completed local binary patterns for hot-rolled steel strip surface defects*, Applied Surface Science 285:858–864, 2013.
- **[Đề xuất]** Cả nhóm dùng **đúng một bản**, kèm file `manifest.csv` (path, sha256, mode, size). Ai tải bản khác thì phải so manifest. Để Kaggle Dataset ở chế độ private vì quyền phân phối lại chưa rõ.

## 2. Phần đóng băng chung (không ai tự đổi)

| # | Hạng mục | Quy định |
|---|---|---|
| 1 | Nhãn | `classes.json` cố định thứ tự alphabet: Cr, In, Pa, PS, RS, Sc thành 0..5. Không dùng ImageFolder tự sắp xếp. |
| 2 | Khóa ảnh | Đường dẫn **tương đối** so với gốc dataset. |
| 3 | Chia dữ liệu | `splits.csv` (path, label, split) sinh từ **một** script. Stratified, seed 42, 70/15/15 = 210/45/45 mỗi lớp (1260/270/270). |
| 4 | Test | Khóa. Chạm đúng một lần khi đã chốt cấu hình. Log lần chạm (thời điểm, cấu hình). |
| 5 | Fit | **Chỉ dùng train để fit** (kể cả làm tập tham chiếu của KNN). Val chỉ để chọn cấu hình/checkpoint. Không refit trên train+val. |
| 6 | Loader | Một hàm đọc `.bmp` thành uint8 xám 200×200: `PIL.Image.open(p).convert("L")`. Assert shape (200,200), dtype uint8. Không dùng `cv2.imread` mặc định (trả 3 kênh BGR). |
| 7 | Đầu ra | `results/<method>/preds_{val,test}.csv`: path, y_true, y_pred, prob_0..prob_5. |
| 8 | Chấm điểm | **Một** `evaluate.py`. Lấy `y_true` từ `splits.csv`, không lấy từ file preds. Assert tập path trong preds đúng bằng tập split (test: 270 dòng). |
| 9 | Biến đổi đầu vào | Sau bước 6 là việc riêng từng phương pháp. **Phải ghi vào báo cáo** (resize, nội suy, nhân kênh, chuẩn hóa, augmentation). Test không bao giờ augment. |

Gợi ý biến đổi riêng:
- LBP+KNN: ảnh xám 200×200 gốc, không chuẩn hóa.
- ResNet/CNN: resize 224, nhân 3 kênh, chuẩn hóa theo weights đang dùng.
- ViT (timm): lấy mean/std qua `timm.data.resolve_data_config`. Weights ViT thường **không** dùng mean/std của ImageNet cổ điển **[Chưa kiểm ở phiên bản cụ thể]**.

## 2b. Các cách chia dữ liệu khác (để nhóm cân nhắc)

Mục 2 đề xuất hold-out 70/15/15. Dưới đây là các lựa chọn khác và đánh đổi của chúng. **[Đề xuất / lập luận, chưa kiểm bằng thực nghiệm]**

| Cách chia | Cụ thể trên NEU-CLS | Ưu | Nhược |
|---|---|---|---|
| **Hold-out 70/15/15** (đang đề xuất) | 1260/270/270, một lần | Đơn giản, dễ giải thích, hợp với DL (train lâu), có test khóa | Test chỉ 270 ảnh, 1 ảnh = 0,37%, số nhiễu |
| **Hold-out 50/50** như Luo et al. 2019 | 900 train, 900 test | So được với paper đó, test lớn nên CI hẹp hơn | Train ít, không có tập val riêng (phải tách thêm từ train) |
| **Hold-out 80/20** như Gyimah et al. 2021 | 1440 train, 360 test, chọn tham số bằng 10-fold CV trên train | So được với paper đó, nhiều dữ liệu train | DL chạy CV 10 lần rất tốn |
| **5-fold stratified CV** | mỗi fold 360 ảnh test, 1440 train | Dùng hết dữ liệu, có std theo fold, ổn định hơn một split | DL tốn 5 lần thời gian; mất khái niệm "một test khóa duy nhất"; chọn hyperparameter bằng gì (xem nested CV) |
| **Nested CV** (vòng ngoài đánh giá, vòng trong chọn tham số) | ví dụ ngoài 5-fold, trong 3-fold | Ước lượng ít thiên lệch khi có chọn tham số | Rất tốn, khó giải thích; thực tế chỉ hợp phương pháp rẻ như KNN |
| **Hold-out lặp (repeated stratified split)** | cùng tỉ lệ 70/15/15 nhưng nhiều seed (5–10) | Đo được phương sai do cách chia | Tốn thời gian; các split chồng lấp nên các lần chạy không độc lập hoàn toàn; không dùng để chọn cấu hình |
| **Chia theo nhóm (StratifiedGroupKFold)** | chỉ khi mục 3 phát hiện ảnh gần trùng | Ngăn ảnh gần giống nhau rơi vào cả train và test | Chỉ cần khi thực sự có nhóm; có thể làm tỉ lệ lớp lệch nhẹ |

**Đề xuất:**
- **Giữ hold-out 70/15/15 làm kết quả chính chung cho cả nhóm.** Lý do: ba người cùng so một test, DL chạy được trong thời gian hợp lý.
- **Bổ sung phụ, không thay thế:** phương pháp rẻ (KNN) có thể báo thêm 5-fold CV hoặc hold-out lặp để cho thấy độ ổn định của con số. Phần này chỉ để báo cáo và so sánh, **không dùng để chọn cấu hình**.
- Nếu muốn so với paper nào, phải **chạy lại đúng protocol của paper đó** (ví dụ 50/50). Không so trực tiếp số của split khác.
- Dù chọn cách nào, **phải chốt trước khi ai chạy**, và mọi người dùng cùng một cách. Đổi cách chia sau khi đã thấy kết quả là chọn theo kết quả (p-hacking).

## 3. Kiểm tra ảnh trùng và gần trùng (làm TRƯỚC khi sinh splits.csv)

Chưa ai công bố đã kiểm tra việc này trên NEU **[Chưa kiểm; không tìm thấy nguồn, cả hai chiều]**. Nếu ảnh gần trùng rơi vào cả train và test thì số đẹp giả.

1. Hash đúng (sha256) toàn bộ ảnh để bắt trùng tuyệt đối.
2. Perceptual hash + nearest-neighbor trên một đặc trưng đơn giản. **Chọn ngưỡng trước**, xem bằng mắt top-20 cặp gần nhất.
3. Nếu có cặp gần trùng: **không xóa âm thầm**. Gom nhóm và chia bằng `StratifiedGroupKFold`, hoặc báo accuracy cả khi có và không có các ảnh test bị flag. Ghi rõ nếu không xác minh được nguồn gốc ảnh.

## 4. Ngân sách tune, chọn checkpoint

- **[Đề xuất]** Mọi người ghi **số cấu hình đã thử trên val**. KNN thử 5 giá trị k còn DL thử 30 cấu hình là so sánh lệch. Thống nhất một trần chung, hoặc báo cáo kèm số cấu hình.
- Val chỉ 270 ảnh, accuracy val có thể chạm 100% ở nhiều epoch. Chọn checkpoint theo **val loss**, nếu hòa lấy epoch sớm nhất.
- So ResNet-18 với ResNet-18+CBAM: cùng epoch, learning rate, augmentation, seed. Chỉ khác đúng phần CBAM (module CBAM khởi tạo ngẫu nhiên chèn vào backbone pretrained nên dễ lẫn công thức train).

## 5. Tái lập, môi trường

- Đặt seed cho python/numpy/torch/DataLoader worker (`generator`, `worker_init_fn`), bật `use_deterministic_algorithms`. GPU khác nhau không cho kết quả giống từng bit (<https://pytorch.org/docs/stable/notes/randomness.html>) **[Chưa kiểm chi tiết]**. Ghi rõ GPU từng lần chạy.
- Ghi phiên bản torch, torchvision, timm, scikit-learn, scikit-image, numpy ở cell đầu notebook. Với LBP ghi rõ `method` (`default`/`uniform`/`ror`), P và R.
- **Resize** là nguồn lệch ngầm (nội suy PIL khác tensor, `antialias` đổi mặc định giữa các bản torchvision) **[Chưa kiểm]**. Ghi rõ cách resize.
- **Chạy offline (RTX 6000):** không có internet. Weights ResNet/timm phải tải sẵn rồi attach thành Kaggle Dataset, nạp bằng `weights=None` + `load_state_dict(..., weights_only=True)`. Với timm, dùng `pretrained=False` rồi nạp file, hoặc `pretrained_cfg_overlay=dict(file=...)` **[Chưa kiểm ở phiên bản bạn dùng, hãy thử]**. **Chạy thử một lần với internet tắt** trước ngày chạy chính. Package cần attach dạng wheel.
- **Kiểm GPU trước:** nếu GPU trên Kaggle là kiến trúc mới (sm_120), torch cũ báo "no kernel image", cần torch ≥ 2.7 build CUDA 12.8 (<https://pytorch.org/blog/pytorch-2-7/>) **[Chưa kiểm]**. Chạy `torch.cuda.get_device_capability()` và một lệnh `.cuda()` thử.

## 6. Thống kê với test chỉ 270 ảnh

Các con số tự tính **[Đã kiểm]**:
- 1 ảnh = 0,37%.
- CI 95% (xấp xỉ chuẩn) khoảng ±1,19% khi accuracy 99%, và ±2,6% khi 95%.
- McNemar exact hai phía cần ít nhất **6** ảnh bất đồng và cả 6 cùng chiều mới có p < 0,05 (5:0 cho p = 0,0625). Nghĩa là hai mô hình cùng ~99% **gần như chắc chắn không phân biệt được** bằng một split 270 ảnh.

Quy định **[Đề xuất]**:
1. CI cho accuracy: **Wilson hoặc Clopper-Pearson**, không dùng bootstrap percentile (suy biến khi accuracy gần 100%, ví dụ ra khoảng [1,1]).
2. So cặp mô hình: **McNemar exact** (`statsmodels ... mcnemar(..., exact=True)`). Khi so nhiều cặp, dùng hiệu chỉnh **Holm** hoặc ghi rõ là exploratory.
3. Test cân bằng 45 ảnh/lớp nên accuracy = micro-F1 = macro-recall (suy ra bằng toán). Chỉ macro-F1 và macro-precision mang thêm thông tin. Báo accuracy làm chính, đừng trình bày macro như phát hiện mới.
4. KNN deterministic nên không có std theo seed, DL có. Quy ước trước McNemar chạy trên seed nào (seed trung vị, hoặc trung bình prob của 3 seed). 3 seed là ít để tin std.
5. Một split cho phương sai split. Bổ sung (tùy chọn): chạy thêm vài seed split khác chỉ để **so sánh**, không dùng để chọn cấu hình.
6. Khi hai mô hình cùng ~99%: **không xếp hạng theo accuracy**. Báo CI chồng lấp và p của McNemar, rồi so tiêu chí phụ (độ trễ, kích thước, low-data, robustness) và xem hai mô hình có sai trên cùng những ảnh khó không.
7. Nguồn: Dietterich 1998 (doi 10.1162/089976698300017197); Demšar 2006 (JMLR 7:1–30) **[Chưa mở lại]**.

## 7. Xác suất và calibration

- Xác suất của KNN là tỉ lệ phiếu (chỉ có k+1 giá trị rời rạc, k=1 cho one-hot). Log-loss sẽ vô hạn nếu không clip. Softmax của DL thường overconfident. Vì vậy ECE, NLL, Brier **không so trực tiếp được** giữa hai loại, và ECE với n=270 rất nhiễu (Guo et al. 2017, arXiv 1706.04599 **[Chưa mở lại]**).
- SVM (nếu ai dùng) cần Platt scaling để có prob, và `predict()` có thể khác `argmax(prob)`. Quy ước: `y_pred = argmax(prob)` cho thống nhất.

## 8. Robustness (không train lại)

- Một hàm `corrupt(img, loại, mức, seed)` nhận uint8 200×200, dùng RNG riêng theo (path, seed), clip về [0,255], áp dụng **trước** biến đổi riêng của từng phương pháp.
- **Chốt một bảng tham số duy nhất trước khi chạy** (ví dụ 4 mức mỗi loại). Hai plan hiện có tham số khác nhau (γ 0,6/1,4 so với ±30%; σ 10/20), cần thống nhất.
- Motion blur và Gaussian noise là hai phép khác nhau, đừng gộp.
- **Cảnh báo công bằng:** nếu một mô hình được train với augmentation trùng loại nhiễu (ColorJitter, blur) thì bài test robustness thực chất đã train trên loại nhiễu đó. Công bố bảng augmentation của từng người. LBP về lý thuyết bất biến với biến đổi đơn điệu của mức xám, nên bài test độ sáng nghiêng sẵn về LBP. Nên nói rõ điều này khi diễn giải.
- Báo đường cong accuracy theo mức nhiễu và độ giảm tương đối so với ảnh sạch (Hendrycks & Dietterich 2019, arXiv 1903.12261 **[Chưa mở lại]**).

## 9. Low-data (10/25/50/100%)

- Một file duy nhất liệt kê ảnh train của từng mốc, sinh một lần. Các subset **lồng nhau** (10% ⊂ 25% ⊂ 50%) và stratified.
- Quy tắc làm tròn **[Đề xuất]**: `floor(p × 210)` mỗi lớp, tức 21, 52, 105, 210.
- Lặp ≥3 lần rút mẫu cho mỗi mốc, vì 21 ảnh/lớp rút một lần rất nhiễu.
- Val vẫn giữ 270 ảnh, lớn hơn cả train ở mốc 10% (126 ảnh), không thực tế như tình huống nhà máy. Nêu rõ giới hạn này, và quyết định trước có tune lại ở từng mốc hay giữ cố định cấu hình.

## 10. Đo tốc độ và kích thước

- CPU, batch 1, cố định thread (cả `torch.set_num_threads` **và** `OMP_NUM_THREADS`/`MKL_NUM_THREADS`, vì numpy/BLAS của KNN vẫn chạy nhiều thread), warm-up 10 lần, trung bình 100 lần.
- Đo **end-to-end** (đọc ảnh, biến đổi, trích đặc trưng, dự đoán). Với LBP phải tính cả thời gian trích LBP.
- Một người đo cả ba mô hình trong **cùng một session** để cùng CPU.
- KNN không có "params" theo nghĩa DL: kích thước mô hình là toàn bộ ma trận train 1260×D, và mỗi truy vấn brute-force O(N·D). Ghi rõ định nghĩa, đừng đem so ngây thơ với params của CNN.

## 11. Phân tích kết quả

- **Ghi dự đoán trước khi chạy** (file `docs/hypotheses.md`, chỉ thêm vào cuối, không sửa), kèm lý do lý thuyết. Dự đoán sai là kết quả tốt để phân tích.
- **Error analysis:** in toàn bộ ảnh bị đoán sai, kèm nhãn thật, nhãn dự đoán, và 3 láng giềng gần nhất (với KNN). Kiểm tra xem có phải nhãn sai hoặc ảnh mơ hồ. Cặp lớp hay nhầm (crazing, rolled-in scale, pitted surface) là **giả thuyết**, chưa kiểm chứng.
- **Ablation có đối chứng:** đổi một yếu tố mỗi lần, cùng split, cùng seed, chọn bằng val không bằng test. Chênh dưới 1–2% thì không kết luận.
- Test chỉ được dùng để **báo cáo**. Robustness, low-data, error analysis chấm trên test thì không được quay lại sửa mô hình.
- Câu thầy dễ vặn: "~99% nghĩa là gì với n=270?", "tại sao so với paper 99% là không công bằng (khác protocol, split ngẫu nhiên có thể rò rỉ)?", "tập test cùng camera nên tổng quát hóa sang nhà máy thật thế nào?".

## 12. Điều cần sửa hoặc lưu ý trong `Ke_hoach_do_an_CV_NEU_CLS.md`

Đây là các góc nhìn của người phản biện, **không phải chê**. Số dòng theo file hiện tại.

- Các con số chưa kiểm chứng: dòng 32 (~90–94%), dòng 44 (~98–99%), dòng 85 (1,5–3 phút), dòng 92 (~99%), dòng 117 (2–15 ảnh sai). Nên ghi là phỏng đoán.
- Dòng 44: "giảm 8–10 lần tham số" chỉ đúng cho một lớp conv 3×3 (tỉ lệ khoảng 1/N + 1/9), không đúng cho cả mạng.
- Dòng 43: "chống triệt tiêu đạo hàm" là cách nói đơn giản hóa. He et al. đặt vấn đề là **degradation** (mạng sâu hơn lại train tệ hơn).
- Dòng 107: "học từ đầu dễ overfit" nhưng bộ ba chính không có mô hình nào train từ đầu. Chỉ đúng nếu Ablation 2 có chạy "from scratch".
- Dòng 112: Gaussian noise không phải motion blur.
- Dòng 78: ý "bỏ sót crazing nguy hiểm hơn" chưa có nguồn. Nên viết là giả định.
- Dòng 70–74: thiếu bước kiểm tra ảnh trùng và thiếu quy định "chỉ fit trên train".
- Mục 3.3 ghi Kaggle T4 online. Nếu ai chạy offline thì phải attach weights (xem mục 5 ở trên).
- Chưa có CI/McNemar/nhiều seed (xem mục 6).
- **CLAHE** (dòng 95) là tiền xử lý riêng của người làm phương pháp cổ điển. Nếu bật thì chỉ là một ablation của người đó, không phải preprocess chung cho cả nhóm.
- **Phương pháp cổ điển khác với gợi ý của plan.** Plan gợi ý LBP+HOG+SVM, còn người làm phần này chọn **LBP+KNN** (baseline: histogram xám+KNN). Đề nghị không ai khác làm LBP+KNN để khỏi trùng. Một hệ quả tiện: KNN và ResNet đều đa lớp tự nhiên, nên cột `prob_0..5` dễ xuất (KNN cho tỉ lệ phiếu). SVM mới phải xử lý Platt scaling.
- **Grad-CAM (Ablation 5, dòng 116) không áp dụng cho LBP+KNN.** So sánh trực quan giữa các phương pháp chỉ làm được ở mức ảnh gốc và bản đồ LBP, không phải cùng một loại bản đồ. Grad-CAM chỉ so được giữa ResNet-18 và ResNet-18+CBAM.

---

## 13. Phần mang theo (người đề xuất cung cấp)

**Chưa có, đang là kế hoạch.** Sau khi nhóm đồng ý giao thức này, có thể dựng:

1. `make_splits.py`: tải manifest, kiểm tra trùng/gần trùng (mục 3), sinh `classes.json`, `splits.csv`, file subset low-data.
2. `evaluate.py`: đọc `preds_*.csv`, lấy `y_true` từ `splits.csv`, tính accuracy, macro P/R/F1, từng lớp, confusion matrix 6×6, CI Wilson, McNemar exact có Holm.
3. `corrupt.py`: hàm làm nhiễu dùng chung kèm bảng tham số.
4. `timing.py`: giao thức đo tốc độ mục 10.

Phần phương pháp riêng (LBP+KNN, ResNet, CBAM...) không nằm trong gói chung.

## 14. Việc cần thống nhất trước khi ai code

- [ ] Bản dataset nào, manifest hash là gì.
- [ ] Chỉ fit trên train (khuyến nghị) hay refit train+val.
- [ ] Trần số cấu hình tune trên val.
- [ ] Bảng tham số robustness.
- [ ] Quy tắc làm tròn low-data và số lần lặp.
- [ ] Seed nào dùng cho McNemar với DL.
- [ ] Ai chạy đo tốc độ, trên máy nào.
- [ ] Chạy offline hay online, weights lấy ở đâu.

---

*Nguồn tổng hợp: trang chính thức NEU, danh sách file các bản Kaggle (đọc qua CLI), hai báo cáo phản biện độc lập (một nghiên cứu, một kiểm tra đối kháng). Các mục ghi "Chưa kiểm" cần xác nhận trước khi dùng.*
