# Đối chiếu DenMune

Chạy từ thư mục gốc bằng Python 3.13.12 với numpy 2.4.3, scipy 1.17.1 và scikit-learn 1.10.0.

    python benchmark.py
    python plot_stability.py

## Cách đọc bảng

- comparison.csv tổng hợp các dòng có NMI cao nhất. Mốc NMI lấy từ Bảng 8 và 9 của paper/paper.pdf. error_pct là độ lệch tuyệt đối chia cho mốc rồi nhân 100. Wine không có mốc.
- *_sweep.csv giữ mọi K từ 1 đến 50 hoặc 1 đến 200 cho Pen-Based Digits. Các file npz chứa đúng tọa độ X và nhãn y dùng khi tính điểm. Pen-Based Digits và Wine dùng t-SNE seed 42, perplexity 30. Chỉ Wine được chuẩn hóa trước.
- *_ablation.csv so sánh hai chế độ tại K tốt nhất của bản đầy đủ. Khi bỏ bước gán điểm yếu, các điểm này nhận nhãn -1. ACC tính nhiễu là sai, NMI và ARI coi nhiễu là một nhóm riêng.
- *_KMeans.csv và *_Spectral.csv lưu 100 lượt theo seed 0–99 với số cụm thật. Theo mục 4.2, benchmark.py dùng mặc định scikit-learn cho hai đối chứng, khác với cấu hình láng giềng trong src/baselines.py. Không giả định phiên bản thư viện giống tác giả.
- Chọn K hoặc seed theo nhãn thật để tái hiện mức tốt nhất. Các điểm này không phải đánh giá trên tập kiểm tra độc lập. ACC và ARI được lấy cùng lượt tốt nhất theo NMI.
- Jain tại K=20 có 2 điểm nhiễu và 1 điểm sai cụm sau ghép nhãn. Trên Spiral, K-Means++ cho NMI gần 0 dù ACC khoảng 0,35. NMI và ACC đo các tính chất khác nhau. Chưa xác minh được nguyên nhân chênh lệch với mốc 0,31.
