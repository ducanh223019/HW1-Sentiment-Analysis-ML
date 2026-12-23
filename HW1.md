# HW1 — Sentiment Analysis using Machine Learning

**Môn học:** Machine Learning  
**Bài tập về nhà:** Phân loại cảm xúc văn bản bằng các thuật toán Machine Learning

## 1. Mục tiêu bài tập

Xây dựng hệ thống phân loại cảm xúc của các câu đánh giá bằng hai phương pháp biểu diễn văn bản Bag of Words (BoW) và TF-IDF kết hợp với các thuật toán Machine Learning đã học trong Lab03.

Sau khi hoàn thành bài tập, sinh viên có thể:

- Khám phá, tiền xử lý và phân chia tập dữ liệu văn bản.
- Áp dụng BoW và TF-IDF để chuyển đổi văn bản thành vector đặc trưng.
- Huấn luyện các thuật toán phân loại và Ensemble Learning.
- Thực hiện Hyperparameter Tuning trên Validation Set.
- Đánh giá, so sánh performance của các cấu hình trên Testing Set.
- Phân tích kết quả thực nghiệm, các trường hợp dự đoán sai và đề xuất hướng cải thiện.

## 2. Dataset

Sử dụng bộ dữ liệu **Sentiment Labelled Sentences** từ UCI Machine Learning Repository.

- Nguồn: [UCI Sentiment Labelled Sentences](https://archive.ics.uci.edu/dataset/331/sentiment+labelled+sentences)
- Ngôn ngữ: tiếng Anh.
- Bài toán: Binary Sentiment Classification.
- Tổng số mẫu gốc: 3.000.
- Nhãn: 0 — Negative; 1 — Positive.
- Giấy phép: CC BY 4.0.

| Nguồn dữ liệu | Lĩnh vực | Tên file | Positive | Negative | Tổng số mẫu |
|---|---|---|---:|---:|---:|
| Amazon | Đánh giá sản phẩm | `amazon_cells_labelled.txt` | 500 | 500 | 1.000 |
| IMDb | Đánh giá phim | `imdb_labelled.txt` | 500 | 500 | 1.000 |
| Yelp | Đánh giá nhà hàng | `yelp_labelled.txt` | 500 | 500 | 1.000 |
| **Tổng cộng** | | | **1.500** | **1.500** | **3.000** |

Mỗi dòng trong dữ liệu gồm một câu đánh giá và nhãn, được phân cách bằng ký tự tab. Sinh viên tải và kết hợp cả ba file.

Ví dụ minh họa (không trích từ dataset):

| Review | Label |
|---|---:|
| The food was delicious and the service was excellent. | 1 |
| The product stopped working after one day. | 0 |
| I really enjoyed the movie. | 1 |
| The experience was disappointing. | 0 |

## 3. Yêu cầu
Sử dụng tập dữ liệu Sentiment Labelled Sentences để xây dựng hệ thống phân loại cảm xúc văn bản. Sinh viên thực hiện các yêu cầu sau:
- Khám phá, phân tích và tiền xử lý dữ liệu.
- Áp dụng các phương pháp biểu diễn văn bản BoW và TF-IDF.
- Xây dựng và huấn luyện các mô hình phân loại bằng các thuật toán Machine Learning và Ensemble Learning đã học.
- Thực hiện tối ưu hyperparameter nhằm cải thiện hiệu quả mô hình.
- Đánh giá, so sánh và trực quan hóa kết quả thực nghiệm giữa các mô hình.
- Phân tích, nhận xét kết quả, giải thích sự khác biệt về hiệu quả giữa các mô hình và đề xuất hướng cải thiện.
Sinh viên chủ động lựa chọn phương pháp triển khai, thiết lập thực nghiệm và trình bày kết quả. Các nhận xét và kết luận cần dựa trên kết quả thực nghiệm cụ thể.

## 4. Yêu cầu nộp bài

Sinh viên nộp một  **HW1_MSSV_HoTen.zip** hoặc file HW1_MSSV_HoTen.ipynb


- Báo cáo trình bày thông tin sinh viên, phương pháp, bảng kết quả, biểu đồ, phân tích và kết luận.
- File CSV cần có tên thuật toán, feature, bộ hyperparameter (nếu liên quan), tên tập đánh giá và các giá trị metric tương ứng.
- Code phải chạy được theo hướng dẫn trong README và tái tạo lại kết quả. Nếu không đóng gói dữ liệu, README phải chỉ rõ cách tải, vị trí đặt ba file và cách đọc.
- Không nộp thư mục môi trường ảo, thư mục cache, dữ liệu không liên quan hoặc các checkpoint dung lượng lớn.
- Ghi nguồn dataset, thư viện và tài liệu tham khảo. Không sử dụng kết quả test để điều chỉnh grid hoặc chọn lại hyperparameter.

