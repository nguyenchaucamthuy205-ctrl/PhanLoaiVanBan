# Ứng dụng học máy vào phân loại văn bản (AG News)

Tiểu luận học phần Nhập môn Học máy – Trường Đại học Quy Nhơn.
Sinh viên: Nguyễn Châu Cẩm Thúy – MSSV 4651130093.

So sánh các mô hình phân loại chủ đề tin tức (World, Sports, Business, Sci/Tech) trên bộ dữ liệu AG News:
TF-IDF + Naive Bayes / Logistic Regression / LinearSVC, K-Means (không giám sát), CNN, BiLSTM và DistilBERT.

## Cấu trúc thư mục
- `thuc_nghiem_ag_news.py`: mã nguồn thực nghiệm đầy đủ (dữ liệu, EDA, huấn luyện, đánh giá, xuất kết quả).
- `notebooks/chay_distilbert_colab.ipynb`: notebook chạy DistilBERT trên Google Colab (GPU).
- `results/`: kết quả thực tế (bảng CSV/JSON, ma trận nhầm lẫn, hình khảo sát dữ liệu, đường cong huấn luyện, các mẫu bị dự đoán sai).
- `requirements.txt`: thư viện cần cài.

## Dữ liệu
Không đưa dữ liệu lên repo. Script tự tải `train.csv` và `test.csv` của AG News từ GitHub khi chạy
(nguồn: https://github.com/mhjabreel/CharCnn_Keras/tree/master/data/ag_news_csv).
Bộ dữ liệu gốc: Zhang, Zhao, LeCun (2015).

## Cách chạy
```bash
pip install -r requirements.txt
# Phần học máy truyền thống + K-Means
N_TRAIN=30000 RUN_ML=1 RUN_DL=0 TAG=_ml python thuc_nghiem_ag_news.py
# CNN và BiLSTM (chạy riêng để tiết kiệm RAM)
N_TRAIN=30000 RUN_ML=0 RUN_DL=1 TAG=_dl python thuc_nghiem_ag_news.py
# DistilBERT (cần GPU, ví dụ Google Colab T4)
N_TRAIN=30000 RUN_ML=0 RUN_DL=0 RUN_BERT=1 TAG=_bert python thuc_nghiem_ag_news.py
```
Biến môi trường: `N_TRAIN` (0 = dùng đủ 120.000 mẫu), `RUN_ML`, `RUN_DL`, `RUN_BERT` (0/1), `TAG` (hậu tố tên file kết quả).

## Kết quả (7.600 mẫu kiểm tra, một lần chạy, seed 42, huấn luyện trên 27.000 mẫu)
| Mô hình | Accuracy (%) | F1 macro (%) | Thời gian huấn luyện (s) |
|---|---|---|---|
| Naive Bayes + TF-IDF | 90,42 | 90,38 | 0,2 |
| Logistic Regression + TF-IDF | 90,63 | 90,61 | 21,0 |
| LinearSVC + TF-IDF | 90,97 | 90,95 | 2,7 |
| CNN | 90,00 | 89,99 | 41,6 |
| BiLSTM | 90,07 | 90,02 | 165,8 |
| DistilBERT (GPU T4) | 92,74 | 92,73 | 168,3 |
| K-Means (không giám sát) | 64,45 | 56,07 | 3,2 |

Thời gian của DistilBERT đo trên GPU, các mô hình còn lại đo trên CPU nên chỉ mang tính tham khảo.
Kết quả DistilBERT được chạy trên Google Colab: thêm `ket_qua_bert.csv` và `cm_DistilBERT.png` từ lần chạy đó vào `results/`.
