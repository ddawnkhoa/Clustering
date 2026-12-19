# DenMune — Đồ án phân cụm ứng dụng

Nhóm sẽ tự cài đặt DenMune bằng Python và tái hiện một phần thực nghiệm trong bài [DenMune: Density Peak Based Clustering Using Mutual Nearest Neighbors](paper/paper.pdf) của Mohamed Abbas, Adel El-Zoghabi và Amin Shoukry. [Mã nguồn của tác giả](https://github.com/scikit-learn-contrib/denmune-clustering-algorithm) chỉ dùng để đối chiếu kết quả.

## Thành viên

| Họ tên | MSSV | Phụ trách |
| --- | --- | --- |
| Lý Đăng Khoa | 24127060 | Thuật toán, kiểm thử, độ ổn định theo K và ablation |
| Hồ Gia Phúc | 24127217 | Dữ liệu, độ đo, so sánh hiệu năng và đánh giá trên dữ liệu mới |


## Cấu trúc thư mục

- [paper/](paper/) chứa PDF bài báo gốc.
- [src/](src/) dành cho mã Python của thuật toán, xử lý dữ liệu và các độ đo.
- [notebooks/](notebooks/) dành cho các notebook Google Colab.
- [data/](data/) dành cho dữ liệu thực nghiệm.

## Kế hoạch thực nghiệm

| Notebook dự kiến | Mục tiêu | Google Colab | W&B |
| --- | --- | --- | --- |
| 01_main.ipynb | So sánh NMI trên Aggregation, Spiral và Jain theo Bảng 8 | — | — |
| 02_stability.ipynb | Khảo sát K từ 1 đến 200 trên Pen-Based Digits theo Hình 7 | — | — |
| 03_ablation.ipynb | Đánh giá ảnh hưởng của bước gán điểm yếu | — | — |
| 04_wine.ipynb | Đánh giá trên bộ dữ liệu Wine | — | — |

Nhóm báo cáo ACC, NMI, ARI và tỷ lệ nhiễu.

## Chạy thực nghiệm

Từ thư mục Group_5, dùng Python 3.9 trở lên trong môi trường riêng. Các lệnh dưới đây chạy cả khi chưa có CSV kết quả.

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python -m src.benchmark
python -m src.wine_seeds
python -m src.plot_stability
```

Nhóm sẽ viết báo cáo bằng LaTeX sau. Notebook Colab và W&B chưa được tích hợp. Thư mục results chứa các CSV cục bộ, được Git bỏ qua.

### Dữ liệu và giao thức

- src/data.py tải Aggregation, Spiral, Jain và hai phần Pen-Based Digits từ [kho của tác giả](https://github.com/egy1st/datasets/tree/dd90854f92cb5ef73b4146606c1c158c32e69b94/denmune), kiểm tra SHA-256 và lưu trong data/raw. Wine lấy từ sklearn.datasets.load_wine. Lần đầu cần mạng nếu thiếu dữ liệu.
- Giữ nguyên tọa độ 2D. Với dữ liệu nhiều chiều, dùng t-SNE seed 42, perplexity 30, khởi tạo PCA, learning rate auto. Chỉ chuẩn hóa Wine. Cùng một bản chiếu trong data/processed được dùng cho mọi K. Xem results/environment.json để biết phiên bản chạy.
- Bảng 8 dùng ba bộ tổng hợp. Hai đối chứng dùng số cụm thật, mặc định scikit-learn và seed 0–99. Quét K từ 1 đến 50 cho ba bộ này và Wine, từ 1 đến 200 với Pen-Based Digits cho Hình 7 và Bảng 9. Chọn NMI cao nhất, nếu hòa lấy cấu hình đầu tiên. Chọn theo nhãn thật có thể khiến điểm cao hơn khi triển khai thực tế.
- comparison.csv ghi NMI tốt nhất, trung bình, ACC và ARI ở lượt tốt nhất. Sai lệch tương đối bằng 100 × |NMI nhóm − NMI bài báo| / NMI bài báo. Các mốc đã được tác giả làm tròn. ACC dùng Hungarian, điểm nhiễu bị tính sai. NMI và ARI giữ nhiễu như một nhóm.
- *_sweep.csv ghi thời gian fit, CPU và RSS của tiến trình sau fit. RSS gồm bộ nhớ thư viện và bộ nhớ đã cấp phát trước đó. Đo một lần mỗi K, chạy song song ba tiến trình nên chỉ dùng để tham khảo.
- *_ablation.csv so sánh bản đầy đủ và bản chỉ giữ seed tại cùng K. recovery.csv đánh giá riêng phần mở rộng gán lại khi các láng giềng tương hỗ đã có nhãn nhất trí. Có thể chạy python -m src.compare_recovery để kiểm tra lại trên các sweep đã lưu.

### Đối chiếu riêng với tác giả

Chỉ chạy bước này trong môi trường riêng sau benchmark. Gói denmune không được dùng trong thuật toán của nhóm. Cài các thư viện phục vụ đối chiếu rồi chạy từ Group_5.

```sh
python -m pip install -r requirements.txt pandas matplotlib seaborn anytree treelib
python -m pip install --no-deps denmune==1.18.5
python -m src.reference_check
```

Dùng cùng phiên bản scikit-learn cho cả hai môi trường. Kết quả được lưu trong `results/reference.csv`. Nếu có ngtpy, script dùng NGT. Trên Windows thiếu ngtpy, script cung cấp tìm kiếm chính xác cKDTree qua giao diện tương thích, giữ nguyên mã gói tác giả và quy đổi nhãn âm về -1. Đây là đối chiếu có thay đổi bộ tìm láng giềng. Khi đồng khoảng cách, giao diện này trả đúng K láng giềng còn bản nhóm giữ tất cả điểm ở biên K.

### Đối chiếu NGT nguyên bản trên Linux

Chạy riêng trong môi trường Linux x86-64 với Python 3.11 sau khi tạo các file data/processed/*.npz và results/*_best.csv từ benchmark. Dùng lại đúng các file này để tránh thay đổi bản chiếu t-SNE. Bước này chỉ phục vụ đối chiếu.

```sh
python -m pip install numpy==1.26.4 scipy==1.13.1 scikit-learn==1.5.2 pandas==2.2.3 matplotlib==3.9.4 seaborn==0.13.2 anytree treelib ngt==2.9.3
python -m pip install --no-deps denmune==1.18.5
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg python -m src.reference_ngt
```

Script yêu cầu ngtpy và tạo chỉ mục mới cho từng bộ dữ liệu. File results/ngt_labels.npz giữ nhãn âm nguyên bản. Trong results/reference_ngt.csv, mọi nhãn âm được quy về -1 khi chấm. Cột ours là NMI của nhóm, agreement_ari đo sự đồng thuận giữa hai dự đoán. Cột sha256_X là mã băm của mảng tọa độ theo thứ tự C.

Mỗi tập chạy một lần với K tốt nhất của nhóm. Đây là phép so sánh ở cùng K, không phải tối ưu riêng K cho gói tác giả. NGT tìm láng giềng gần đúng nên kết quả có thể thay đổi giữa các lần dựng chỉ mục.
