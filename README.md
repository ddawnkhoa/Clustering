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
| 02_stability.ipynb | Khảo sát K từ 1 đến 200 trên Optical Digits theo Hình 7 | — | — |
| 03_ablation.ipynb | Đánh giá ảnh hưởng của bước gán điểm yếu | — | — |
| 04_wine.ipynb | Đánh giá trên bộ dữ liệu Wine | — | — |

Nhóm dự kiến báo cáo ACC, NMI, ARI và tỷ lệ nhiễu.

## Chạy thực nghiệm

Repository đang ở bước khởi tạo. Chưa có notebook để chạy. Nhóm sẽ bổ sung hướng dẫn cài đặt Python 3.9 trở lên, nguồn và phiên bản dữ liệu, liên kết Colab và dự án Weights & Biases (W&B) khi có thực nghiệm. Báo cáo cuối kỳ sẽ được đặt tại `Report.pdf` ở thư mục gốc.
