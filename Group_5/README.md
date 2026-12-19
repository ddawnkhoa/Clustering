# DenMune — Đồ án phân cụm ứng dụng

[Báo cáo PDF](Report.pdf) · [Bài báo gốc](paper/paper.pdf) · [Dự án Weights & Biases](https://forge.coreweave.com/wandb/ldkhoa3006-ho-chi-minh-university-of-science/denmune-clustering) · [Kết quả thực nghiệm](results/)

## Thành viên và phân công

| Họ tên | MSSV | Phụ trách | Mức đóng góp |
| --- | --- | --- | ---: |
| Lý Đăng Khoa | 24127060 | Thuật toán, kiểm thử, độ ổn định theo K và ablation | 100% |
| Hồ Gia Phúc | 24127217 | Dữ liệu, độ đo, so sánh hiệu năng và đánh giá trên dữ liệu mới | 100% |

## Cài đặt và chạy

Trong thư mục `Group_5`, dùng Python 3.9 trở lên và chạy các lệnh sau trong môi trường ảo. Lần đầu cần Internet để tải dữ liệu.

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python -m src.benchmark
python -m src.wine_seeds
python -m src.plot_stability
```

Kết quả được lưu trong `results/`. Để chạy trên Google Colab, mở notebook bên dưới và chạy các ô theo thứ tự. Chỉ chạy ô ghi W&B khi muốn tạo lượt chạy mới.

## Notebook và thực nghiệm

| Notebook | Google Colab | View W&B | Lượt chạy trên W&B |
| --- | :---: | :---: | --- |
| [01_main.ipynb](notebooks/01_main.ipynb) | [Mở Colab](https://colab.research.google.com/drive/1ZhUqt0b3H30QF12fWn40dDHb7JKZlczQ) | **View 01**<br>So sánh chính | Aggregation · [DenMune](https://forge.coreweave.com/wandb/ldkhoa3006-ho-chi-minh-university-of-science/denmune-clustering/runs/w5uxl5ge) · [K-Means](https://forge.coreweave.com/wandb/ldkhoa3006-ho-chi-minh-university-of-science/denmune-clustering/runs/omwr30dj) · [Spectral Clustering](https://forge.coreweave.com/wandb/ldkhoa3006-ho-chi-minh-university-of-science/denmune-clustering/runs/2up11snl)<br>Spiral · [DenMune](https://forge.coreweave.com/wandb/ldkhoa3006-ho-chi-minh-university-of-science/denmune-clustering/runs/rlo6zplb) · [K-Means](https://forge.coreweave.com/wandb/ldkhoa3006-ho-chi-minh-university-of-science/denmune-clustering/runs/asomih2k) · [Spectral Clustering](https://forge.coreweave.com/wandb/ldkhoa3006-ho-chi-minh-university-of-science/denmune-clustering/runs/dar89152)<br>Jain · [DenMune](https://forge.coreweave.com/wandb/ldkhoa3006-ho-chi-minh-university-of-science/denmune-clustering/runs/k8tfzjhy) · [K-Means](https://forge.coreweave.com/wandb/ldkhoa3006-ho-chi-minh-university-of-science/denmune-clustering/runs/oyw95n0d) · [Spectral Clustering](https://forge.coreweave.com/wandb/ldkhoa3006-ho-chi-minh-university-of-science/denmune-clustering/runs/6447q4e1) |
| [02_stability.ipynb](notebooks/02_stability.ipynb) | [Mở Colab](https://colab.research.google.com/drive/1lfrx5NKiCY0CZQYKoX3qGRtjJGHDPU_d) | **View 02**<br>Độ ổn định theo K | [Pen-Based Digits theo K](https://forge.coreweave.com/wandb/ldkhoa3006-ho-chi-minh-university-of-science/denmune-clustering/runs/slmp0c3n) |
| [03_ablation.ipynb](notebooks/03_ablation.ipynb) | [Mở Colab](https://colab.research.google.com/drive/1WgA-0IImO0Wk3kdDXWWe9lhmngSDsLgr) | **View 03**<br>Ablation Study và Noise Recovery | Aggregation · [Seed Only](https://forge.coreweave.com/wandb/ldkhoa3006-ho-chi-minh-university-of-science/denmune-clustering/runs/3t8p4j5p) · [Original](https://forge.coreweave.com/wandb/ldkhoa3006-ho-chi-minh-university-of-science/denmune-clustering/runs/3ktynkzq) · [Noise Recovery](https://forge.coreweave.com/wandb/ldkhoa3006-ho-chi-minh-university-of-science/denmune-clustering/runs/3os3op0v)<br>Spiral · [Seed Only](https://forge.coreweave.com/wandb/ldkhoa3006-ho-chi-minh-university-of-science/denmune-clustering/runs/sv9hfwam) · [Original](https://forge.coreweave.com/wandb/ldkhoa3006-ho-chi-minh-university-of-science/denmune-clustering/runs/q9iu7rmg) · [Noise Recovery](https://forge.coreweave.com/wandb/ldkhoa3006-ho-chi-minh-university-of-science/denmune-clustering/runs/cv6b27hm)<br>Jain · [Seed Only](https://forge.coreweave.com/wandb/ldkhoa3006-ho-chi-minh-university-of-science/denmune-clustering/runs/ph80gnmh) · [Original](https://forge.coreweave.com/wandb/ldkhoa3006-ho-chi-minh-university-of-science/denmune-clustering/runs/65grxxb1) · [Noise Recovery](https://forge.coreweave.com/wandb/ldkhoa3006-ho-chi-minh-university-of-science/denmune-clustering/runs/49ho47mq)<br>Pen-Based Digits · [Seed Only](https://forge.coreweave.com/wandb/ldkhoa3006-ho-chi-minh-university-of-science/denmune-clustering/runs/74n3z4bh) · [Original](https://forge.coreweave.com/wandb/ldkhoa3006-ho-chi-minh-university-of-science/denmune-clustering/runs/446kzbjx) · [Noise Recovery](https://forge.coreweave.com/wandb/ldkhoa3006-ho-chi-minh-university-of-science/denmune-clustering/runs/hvfm7moz)<br>Wine · [Seed Only](https://forge.coreweave.com/wandb/ldkhoa3006-ho-chi-minh-university-of-science/denmune-clustering/runs/vhl6nw8e) · [Original](https://forge.coreweave.com/wandb/ldkhoa3006-ho-chi-minh-university-of-science/denmune-clustering/runs/y9wdrj4n) · [Noise Recovery](https://forge.coreweave.com/wandb/ldkhoa3006-ho-chi-minh-university-of-science/denmune-clustering/runs/mwvi7bxa)<br>[Jain · Noise Recovery Sensitivity](https://forge.coreweave.com/wandb/ldkhoa3006-ho-chi-minh-university-of-science/denmune-clustering/runs/64z2anl4) |
| [04_wine.ipynb](notebooks/04_wine.ipynb) | [Mở Colab](https://colab.research.google.com/drive/1Kcmmpa5-c--kvtzO1nTF6tYZWAFkHiTH) | **View 04**<br>Wine | [DenMune trên Wine](https://forge.coreweave.com/wandb/ldkhoa3006-ho-chi-minh-university-of-science/denmune-clustering/runs/f03z4q60)<br>[Độ nhạy của t-SNE](https://forge.coreweave.com/wandb/ldkhoa3006-ho-chi-minh-university-of-science/denmune-clustering/runs/zvnzm8pi) |
