# Dự đoán trước khi chạy (append-only)

## LBP + SVM, protocol A (splits.csv 70/15/15) — ghi 2026-12-23, TRƯỚC khi chạy `05_lbp_svm.ipynb`
Nguồn lý do: `docs/theory/lbp_svm_research.md` mục 6. Đây là giả thuyết, chưa phải kết quả. Ghi đúng/sai + lý do sau khi chạy, bên dưới từng mục.

- **E1 (kernel):** chi2 >= RBF trên sqrt-hist > RBF Euclid > linear; chi2 hơn Euclid khoảng 1–4 điểm val. Nếu chênh < 2 điểm thì không kết luận được (1 SE val ≈ 1.8%). Lý do: histogram là phân phối, chi2 cân bằng theo bin hiếm.
- **E2 (lưới):** val tăng từ 1x1 đến 4x4 rồi bão hòa hoặc giảm nhẹ ở 5x5 (1475 chiều > 1260 mẫu). Chỉ dự đoán hướng, không dự đoán độ lớn.
- **E4 (gần trùng):** nếu repo hsuhas154 đúng cho NEU-CLS, accuracy test ở nhóm "có họ hàng trong train" cao hơn nhóm còn lại >= 3 điểm. Nếu chênh ≈ 0 thì bác một phần claim đó. Lưu ý: dHash toàn ảnh có thể bỏ sót ảnh cắt chồng lấn nên đây là cận dưới của "họ hàng"; ít lỗi nên Fisher yếu.
- **E6 (tiền xử lý, chưa làm trong notebook):** equalization toàn cục ≈ không đổi (|Δ| < 1 điểm, vì là ánh xạ đơn điệu); CLAHE không giúp hoặc hại 1–3 điểm, hại rõ hơn dưới nhiễu.
- **So sánh với LBP+KNN cũ (242/270 = 89.63%):** dự đoán LBP+SVM-chi2 cao hơn, khoảng +2–5 điểm trên test, nhưng McNemar với n=270 có thể chưa đạt p<0.05.

## Quy tắc chọn cấu hình và quy tắc nhãn — ghi 2026-12-23, TRƯỚC khi chạy `05_lbp_svm.ipynb`
- **Quy tắc 1-SE:** chọn cấu hình ĐƠN GIẢN NHẤT có val-acc >= (val-acc tốt nhất − 1 SE), SE = sqrt(p(1−p)/270) (~1.8 điểm). Đơn giản = ít chiều trước, rồi kernel đơn giản (linear < rbf < chi2), rồi C nhỏ, rồi c nhỏ. Lý do: với 270 ảnh val, chênh nhỏ hơn ~1.8 điểm là nhiễu.
- **Quy tắc nhãn:** y_pred = `SVC.predict` ở mọi nơi (chọn cấu hình, preds_val/test.csv, metric test, robustness). `predict_proba` (Platt) chỉ dùng cho prob_*, ROC-AUC, log-loss. In số ảnh `predict` khác `argmax(prob)` làm chẩn đoán.


## Kết quả LBP + SVM (protocol A) — ghi 2026-12-23, SAU khi chạy (analyst; chưa qua auditor). Chi tiết: `docs/analysis_lbp_svm.md`
- **E1: INCONCLUSIVE (chi2 vs rbf), CONFIRMED (linear thua).** g=2: chi2 98.52, rbf_sqrt 98.15, rbf 97.78, linear 91.48 (val). chi2 hơn rbf 0.74 điểm (2 ảnh) < 1 SE; "hơn 1–4 điểm" không đạt. Cấu hình chọn bằng 1-SE là rbf_sqrt (C=10, c=1, g=2), không phải chi2.
- **E2: REFUTED về hướng.** chi2 (C=10,c=1): 1x1 96.67, 2x2 98.15, 4x4 96.30, 5x5 96.30; đỉnh ở 2x2, không tăng tới 4x4. Chênh 4x4 vs 2x2 = 5 ảnh val; chỉ đo 1 cặp (C,c); không có g=3. Giải thích khả dĩ (giả thuyết): 1260 mẫu với 944–1475 chiều => histogram mỗi ô thưa, ô nhỏ đo kém; 2x2 giữ bố cục thô.
- **E4: REFUTED về hướng, nhưng phép đo vô hiệu.** Họ hàng 63/68 = 92.65% vs không 195/202 = 96.53% (-3.9 điểm), Fisher p = 0.18. dHash 8x9 ngưỡng 6 gắn 480/1800 "họ hàng" và hình `near_dup_pairs.png` cho thấy hầu hết cặp ham=0 khác nhau về hình => false positive nhiều. Không kết luận được về claim hsuhas154.
- **So với LBP+KNN: hướng ĐÚNG, độ lớn VƯỢT dự đoán, "chưa chắc có ý nghĩa" SAI.** 258/270 (95.56%) vs 242/270 (89.63%): +5.93 điểm, McNemar chính xác 22 vs 6, p = 0.0037. Confound: đổi cả đặc trưng lẫn classifier.
- **E6:** chưa làm.
- **Quy tắc 1-SE / nhãn:** 1-SE thực tế = 0.74 điểm (không phải ~1.8); 11/87 cấu hình trong ngưỡng, rbf thường lọt ra ngoài 5e-5. predict vs argmax lệch val 1, test 4 (test argmax = 94.81%).

## Thêm khối GLCM vào LBP + SVM — ghi 2026-12-23, TRƯỚC khi chạy. Chi tiết: `docs/theory/glcm_and_texture_options.md` mục 5-6
Thiết kế: LBP u2(8,1) lưới 2x2 (giữ nguyên) + GLCM toàn ảnh 60 chiều (chuẩn hóa percentile 1-99, 16 mức, d=1,2,4, 4 góc, symmetric, normed, 5 thuộc tính), tích kernel RBF, gamma_glcm = 1/60. Đây là giả thuyết, chưa phải kết quả.
- **G1:** val/test của LBP+GLCM cao hơn LBP đơn 0-3 điểm; McNemar phần lớn không p<0.05 (n=270). Sai nếu tụt hơn 1 điểm hoặc tăng hơn 4.
- **G2:** lỗi In<->Sc trên test giảm từ 7/12 xuống <=4. Sai nếu >=6. (Số lỗi rất nhỏ, chỉ mô tả.)
- **G3:** nhiễu sigma=5: LBP+GLCM cao hơn LBP đơn >=10 điểm; sigma=20 cả hai <=25%. Lý do: bin lượng tử rộng 16 hấp thụ một phần nhiễu nhỏ.
- **G4:** đổi sáng +-40 và tương phản 0.5: không chuẩn hóa percentile thì LBP+GLCM thấp hơn LBP đơn >=10 điểm; có chuẩn hóa thì chênh <5 điểm. Lý do: LBP bất biến đơn điệu, GLCM không.
- **G5:** blur sigma 1-3: LBP+GLCM vẫn <=30% (GLCM không sửa blur). Sai nếu >50%.
- **G6 (chỉ nếu chạy):** LBP đa tỉ lệ riu2 cùng ngân sách chiều: val trong 1 SE của LBP đơn.

## Đa tỉ lệ LBP / CLBP_M / làm mượt / sửa dự đoán G3 — ghi 2026-12-23, TRƯỚC khi chạy. Chi tiết: `docs/theory/next_step_texture_features.md`
Đây là giả thuyết, chưa phải kết quả. Không sửa G1-G6 phía trên; mục này bổ sung/phản biện G3.
- **M1 (đa tỉ lệ lai C1/C2 vs baseline):** val trong ±1 SE (0.74 điểm) của baseline; không đạt McNemar p<0.05 trên test. Sai nếu tăng > +1.5 điểm val hoặc tụt > -1.5. Lý do: val baseline đã 98.15% (5 lỗi), trần thấp.
- **M2 (blur):** C1/C2 vẫn <= 35% ở blur σ=1 (đo trên val bằng `corrupt`, mô hình train sạch). Sai nếu > 50%. Lý do: khối (8,1) vẫn trong vector, nối = tích kernel RBF nên một khối lạc kéo K về 0.
- **M3 (hướng):** C3 (cả ba riu2) có nhiều lỗi In<->Sc OOF (train+val, 5-fold) hơn C2, chênh >= 15% tương đối. Sai nếu ít hơn hoặc bằng. Lý do: riu2 bỏ hướng nét xước.
- **M4 (làm mượt trước, chẩn đoán):** baseline + Gaussian σ_s=1: val sạch tụt <= 2 điểm; noise σ=5 >= 80% (hiện 58.1% test); blur σ=1 >= 50% (hiện 16.67%); blur σ=3 vẫn <= 30%. Sai nếu noise σ=5 < 70% hoặc sạch tụt > 3. Lý do: std nhiễu trắng còn ~0.28x sau Gaussian σ=1; train cũng làm mượt nên lệch phân phối nhỏ hơn.
- **M5 (CLBP_M, dự phòng):** thêm M vào (8,1): lỗi In<->Sc OOF giảm >= 20% tương đối; noise σ=5 không cải thiện quá +10 điểm (Gyimah: CLBP cũng sập ở 30-40 dB). Sai nếu In<->Sc không giảm hoặc noise tăng > +20.
- **M6 (sửa G3, GLCM):** nếu ghép GLCM bằng nối vector/tích kernel (như thiết kế gốc), acc ở noise σ=5 chênh LBP đơn trong ±10 điểm (G3 "≥ +10" sẽ sai); nếu ghép bằng **tổng kernel** (K_lbp+K_glcm)/2 thì ≥ +10 điểm. Lý do: tích kernel -> K≈0 khi khối LBP lạc. Kiểm chéo: Fu 2023 [N] GLCM+SVM tụt ít hơn AECLBP+SVM dưới nhiễu.
- **M7 (ghi chú kỹ thuật GLCM):** với `distances=[1,2,4]`, 10 chiều trong khối 60-d trùng hệt (d=1 và d=2 ở góc π/4, 3π/4; đã chạy xác nhận với skimage 0.26.0). Không phải dự đoán mà là sửa lỗi thiết kế; không có kết quả của G1-G5 nào được chạy với thiết kế này.
