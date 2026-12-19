# DenMune — Đồ án phân cụm ứng dụng

[Báo cáo PDF](Report.pdf) · [Bài báo gốc](paper/paper.pdf) · [Dự án Weights & Biases](https://forge.coreweave.com/wandb/ldkhoa3006-ho-chi-minh-university-of-science/denmune-clustering) · [Kết quả thực nghiệm](results/)

Nhóm đã tự cài đặt DenMune bằng Python và tái hiện một phần thực nghiệm trong bài [DenMune: Density Peak Based Clustering Using Mutual Nearest Neighbors](paper/paper.pdf) của Mohamed Abbas, Adel El-Zoghabi và Amin Shoukry. [Mã nguồn của tác giả](https://github.com/scikit-learn-contrib/denmune-clustering-algorithm) chỉ dùng để đối chiếu kết quả.

## Thành viên

| Họ tên | MSSV | Phụ trách | Mức đóng góp |
| --- | --- | --- | ---: |
| Lý Đăng Khoa | 24127060 | Thuật toán, kiểm thử, độ ổn định theo K và ablation | 100% |
| Hồ Gia Phúc | 24127217 | Dữ liệu, độ đo, so sánh hiệu năng và đánh giá trên dữ liệu mới | 100% |


## Cấu trúc thư mục

- [paper/](paper/) chứa PDF bài báo gốc.
- [src/](src/) dành cho mã Python của thuật toán, xử lý dữ liệu và các độ đo.
- [tests/](tests/) chứa các kiểm thử tự động.
- [results/](results/) chứa bảng so sánh, biểu đồ và kết quả đối chiếu với tác giả.
- [data/](data/) dành cho dữ liệu thực nghiệm.

## Notebook thực nghiệm

| Notebook | Mục tiêu | Google Colab | Kết quả |
| --- | --- | --- | --- | ---: |
| `01_main.ipynb` | So sánh NMI trên Aggregation, Spiral và Jain theo Bảng 8 | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1ZhUqt0b3H30QF12fWn40dDHb7JKZlczQ) | [Xem kết quả](results/comparison.csv) |
| `02_stability.ipynb` | Khảo sát K từ 1 đến 200 trên Pen-Based Digits theo Hình 7 | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1lfrx5NKiCY0CZQYKoX3qGRtjJGHDPU_d) | [Xem kết quả](results/stability.svg) |
| `03_ablation.ipynb` | Đánh giá ảnh hưởng của bước gán điểm yếu | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1WgA-0IImO0Wk3kdDXWWe9lhmngSDsLgr) | `recovery.csv` (tạo khi chạy) |
| `04_wine.ipynb` | Đánh giá trên bộ dữ liệu Wine | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1Kcmmpa5-c--kvtzO1nTF6tYZWAFkHiTH) | `wine_seeds.csv` (tạo khi chạy) |

### Theo dõi trên W&B

Mở [Workspace của dự án](https://forge.coreweave.com/wandb/ldkhoa3006-ho-chi-minh-university-of-science/denmune-clustering/workspace) để xem các lần chạy đã đồng bộ. Trong **Runs**, tìm theo tên tập dữ liệu hoặc tên lần chạy, chẳng hạn `DenMune-wine` hay `wine-tsne-sensitivity`. Các lượt quét K chi tiết được lưu trong thư mục `results/` khi chạy cục bộ.

Để chạy trên Colab, mở notebook tương ứng và chạy các ô theo thứ tự. Chỉ chạy ô ghi W&B khi muốn tạo thêm lượt chạy. Nếu ô đăng nhập dùng `userdata.get('wandb')`, tạo secret tên `wandb` trong Colab và bật **Notebook access**. Không ghi khóa API vào notebook hoặc repo.

## Kết quả chính

| Tập dữ liệu | K | NMI bài báo | NMI nhóm | ACC | ARI |
| --- | ---: | ---: | ---: | ---: | ---: |
| Aggregation | 10 | 0,99 | 0,9860 | 0,9911 | 0,9903 |
| Spiral | 4 | 1,00 | 1,0000 | 1,0000 | 1,0000 |
| Jain | 20 | 1,00 | 0,9454 | 0,9920 | 0,9722 |
| Pen-Based Digits | 82 | 0,88 | 0,8686 | 0,7918 | 0,8052 |
| Wine | 43 | — | 0,8374 | 0,9494 | 0,8574 |

Sai lệch tương đối tuyệt đối trung bình của DenMune trên bốn tập có mốc công bố là **1,79%**. Wine là tập bổ sung. Các chỉ số trong mỗi dòng được lấy tại cùng K có NMI cao nhất. Xem [bảng so sánh đầy đủ](results/comparison.csv), [độ ổn định theo K](results/stability.svg) và [đối chiếu với NGT nguyên bản](results/reference_ngt.csv).

## Chạy thực nghiệm

Từ thư mục Group_5, dùng Python 3.9 trở lên trong môi trường riêng. Ví dụ dưới đây dùng PowerShell trên Windows. Trên Linux hoặc macOS, thay lệnh kích hoạt bằng `source .venv/bin/activate`. Các lệnh dưới đây chạy cả khi chưa có CSV kết quả.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python -m src.benchmark
python -m src.wine_seeds
python -m src.plot_stability
```

Các lệnh trên chạy độc lập với W&B. Lệnh benchmark tạo lại các bảng kết quả. Xem [phiên bản môi trường thực nghiệm](results/environment.json) để đối chiếu.

### Dữ liệu và giao thức

- src/data.py tải Aggregation, Spiral, Jain và hai phần Pen-Based Digits từ [kho của tác giả](https://github.com/egy1st/datasets/tree/dd90854f92cb5ef73b4146606c1c158c32e69b94/denmune), kiểm tra SHA-256 và lưu trong data/raw. Wine lấy từ sklearn.datasets.load_wine. Lần đầu cần mạng nếu thiếu dữ liệu.
- Giữ nguyên tọa độ 2D. Với dữ liệu nhiều chiều, dùng t-SNE seed 42, perplexity 30, khởi tạo PCA, learning rate auto. Chỉ chuẩn hóa Wine. Cùng một bản chiếu trong data/processed được dùng cho mọi K. Xem results/environment.json để biết phiên bản chạy.
- Bảng 8 dùng ba bộ tổng hợp. Hai đối chứng dùng số cụm thật, mặc định scikit-learn và seed 0–99. Quét K từ 1 đến 50 cho ba bộ này và Wine, từ 1 đến 200 với Pen-Based Digits cho Hình 7 và Bảng 9. Chọn NMI cao nhất, nếu hòa lấy cấu hình đầu tiên. Chọn theo nhãn thật có thể khiến điểm cao hơn khi triển khai thực tế.
- comparison.csv ghi NMI tốt nhất, trung bình, ACC và ARI ở lượt tốt nhất. Sai lệch tương đối bằng 100 × |NMI nhóm − NMI bài báo| / NMI bài báo. Các mốc đã được tác giả làm tròn. ACC dùng Hungarian, điểm nhiễu bị tính sai. NMI và ARI giữ nhiễu như một nhóm.
- `*_sweep.csv` ghi thời gian fit, CPU và RSS của tiến trình sau fit. RSS gồm bộ nhớ thư viện và bộ nhớ đã cấp phát trước đó. Đo một lần mỗi K, chạy song song ba tiến trình nên chỉ dùng để tham khảo.
- `*_ablation.csv` so sánh bản đầy đủ và bản chỉ giữ seed tại cùng K. recovery.csv đánh giá riêng phần mở rộng gán lại khi các láng giềng tương hỗ đã có nhãn nhất trí. Có thể chạy python -m src.compare_recovery để kiểm tra lại trên các sweep đã lưu.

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
