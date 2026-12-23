# HW1 — Phân loại cảm xúc văn bản với Bag of Words và TF-IDF

Bài tập về nhà môn Machine Learning (HW1): xây dựng và đánh giá hệ thống phân loại cảm xúc nhị phân trên bộ **UCI Sentiment Labelled Sentences** (3.000 câu từ Amazon, IMDb và Yelp), so sánh trực tiếp **Bag of Words (BoW)** và **TF-IDF** theo kiến trúc hai tầng gồm **14 thuật toán** (**9 thuật toán cốt lõi `Lab03`** + **5 thuật toán mở rộng hiệu năng cao**) cùng mô hình cơ sở **Dummy**.

- **Sinh viên thực hiện:** Lê Nguyễn Đức Anh
- **MSSV:** 2451060001
- **Notebook chính:** `HW1_2451060001_LeNguyenDucAnh.ipynb`

---

## 1. Dữ liệu và cách đọc an toàn

- **Nguồn dữ liệu:** [UCI Machine Learning Repository — Sentiment Labelled Sentences (ID 331)](https://archive.ics.uci.edu/dataset/331/sentiment+labelled+sentences)
- **Giấy phép:** CC BY 4.0
- **Link tải trực tiếp (ZIP):** `https://archive.ics.uci.edu/static/public/331/sentiment+labelled+sentences.zip`
- **Vị trí đặt file:** đặt cả 3 file `.txt` vào thư mục `data/` trong thư mục gốc của dự án:
  - `data/amazon_cells_labelled.txt` (1.000 câu: 500 Positive, 500 Negative)
  - `data/imdb_labelled.txt` (1.000 câu: 500 Positive, 500 Negative)
  - `data/yelp_labelled.txt` (1.000 câu: 500 Positive, 500 Negative)
  *(Nếu thiếu file trong `data/`, hàm `ensure_dataset` trong `src/data_prep.py` sẽ tự động tải và giải nén từ UCI.)*

**Lưu ý về cách đọc TSV:** không dùng `pd.read_csv(path, sep="\t", header=None)` mặc định vì `imdb_labelled.txt` chứa dấu ngoặc kép `"` mở không đóng khiến pandas nuốt mất **252/1.000 dòng IMDb**, và không dùng `str.splitlines()` vì ký tự `\x85` tách sai thành 1.002 dòng. Dự án đọc trực tiếp từng dòng từ file handle và tách nhãn bằng `line.rstrip("\r\n").rsplit("\t", 1)` để giữ đủ 3.000 mẫu (sau khi khử 33 bản sao qua 3 mức còn **2.967 mẫu sạch**, 0 xung đột nhãn).

---

## 2. Chạy hoàn toàn Offline (Không cần `nltk.download()`)

Toàn bộ mã nguồn chạy tái lập offline trên Python 3.12 mà **không cần tải corpus NLTK hay cài `wordcloud` / `xgboost`**:

- Danh sách 179 stopwords tiếng Anh của NLTK được nhúng tĩnh trong `src/data_prep.py` (`NLTK_ENGLISH_STOPWORDS`).
- Bước lemmatization ở `P4`/`P5` dùng `WordNetLemmatizer` nếu có sẵn `wordnet`, ngược lại chuyển sang bộ chuẩn hóa thuần Python (`_simple_plural_lemma`).
- Biểu đồ `fig04_top_terms_sentiment.png` dùng `WordCloud` nếu có sẵn, ngược lại tự vẽ biểu đồ Weighted Log-Odds Z-score bằng `matplotlib`.

---

## 3. Hướng dẫn cài đặt và tái tạo kết quả

Thực hiện trong thư mục gốc `hw1_sentiment_analysis/` với Python 3.12:

```powershell
# 1. Cài đặt thư viện
pip install -r requirements.txt

# 2. Chạy bộ kiểm thử tự động (chống rò rỉ dữ liệu, Pipeline, CV, kiểm định thống kê & schema CSV)
python -m pytest tests/ -v

# 3. Thực thi lại toàn bộ notebook từ đầu (tái tạo 11 file CSV và 15 biểu đồ PNG)
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=600 HW1_2451060001_LeNguyenDucAnh.ipynb
```

Mọi phép chia và huấn luyện cố định `RANDOM_STATE = 42`.

---

## 4. Cấu trúc thư mục dự án

```text
hw1_sentiment_analysis/
├── .gitignore
├── HW1.md
├── HW1_2451060001_LeNguyenDucAnh.ipynb   # Notebook báo cáo & thực thi end-to-end (Phần 0..7)
├── README.md
├── requirements.txt
├── data/
│   ├── amazon_cells_labelled.txt
│   ├── imdb_labelled.txt
│   └── yelp_labelled.txt
├── src/
│   ├── __init__.py
│   ├── data_prep.py        # Đọc TSV rsplit, kiểm toán 252 dòng, khử trùng lặp 3 mức, chia 70/15/15 theo leak_group
│   ├── eda.py              # EDA chỉ trên Train (fig01..fig05), ablation tiền xử lý P0..P5 (fig06)
│   ├── modeling.py         # 14 thuật toán (9 Lab03 Core + 5 Mở rộng) + Dummy, vectorizer đồng nhất
│   ├── evaluation.py       # Tuning Val, 5-fold CV, DT depth curve, Refit 85%, Test, Wilcoxon/McNemar & lỗi
│   └── visualization.py    # Vẽ 9 biểu đồ đánh giá (fig07..fig15)
├── tests/
│   ├── test_data_eda.py
│   └── test_modeling_eval.py
├── results/
│   ├── data_statistics.csv
│   ├── preprocessing_ablation.csv
│   ├── tuning_val_results.csv
│   ├── selected_configs.csv
│   ├── decision_tree_depth.csv
│   ├── cv_stability_results.csv
│   ├── final_test_results.csv
│   ├── statistical_tests.csv
│   ├── all_experiments_summary.csv
│   ├── domain_breakdown_test.csv
│   └── error_analysis_test.csv
└── figures/                # fig01_eda_overview.png ... fig15_roc_pr_curves.png
```

---

## 5. Tóm tắt kết quả thực nghiệm & Thiết kế phương pháp

### Kiến trúc hai tầng (14 thuật toán × 2 biểu diễn + `Dummy` = 29 cấu hình)
- **`Lab03 Core` (9 thuật toán):** `Naive Bayes`, `Logistic Regression`, `KNN` (cosine), `SVM` (`LinearSVC`), `Decision Tree`, `Random Forest`, `Hard Voting` (`NB + LR + SVM`), `Bagging`, `AdaBoost`.
- **`Mở rộng` (5 thuật toán hiệu năng cao cho văn bản thưa):** `Complement NB`, `RBF SVM` (Platt calibration), `Extra Trees`, `Soft Voting` (5 họ đa dạng), `Stacking` (5-fold OOF với `Logistic Regression`).
- **Baseline (1):** `DummyClassifier(strategy="most_frequent")`.

### Kết quả chính trên 5-fold CV (`Train + Val`) và Held-out Test (`N = 443`, Refit 85%)

- **Tiền xử lý (chọn trên Validation):** `P5_Clean_SentimentSW_Lemma` (giữ 37 từ phủ định/tương phản/cường độ + lemmatization) đạt Mean Validation `F1 = 0,8366` (so với `P2_Clean_StandardSW = 0,7870`).
- **Top cấu hình trên Test:**
  - Hạng #1: **`Stacking` (`BoW`, `final_estimator__C=1.0`)** — `F1 = 0,8368` (95% CI `[0,802; 0,873]`), `Accuracy = 0,8397`, `ROC_AUC = 0,9027`, `PR_AUC = 0,9128`, `LogLoss = 0,4027`, **`Brier = 0,1193`**. Cũng đứng **#1 trên 5-fold CV** (`CV F1 = 0,8464 ± 0,0177`).
  - Hạng #2: **`Soft Voting` (`BoW`, `weights=[2,1.5,1.5,1.5,1]`)** — `F1 = 0,8349`, `Accuracy = 0,8375`, **`ROC_AUC = 0,9040`**, **`LogLoss = 0,4020`**.
  - Hạng #3: **`Complement NB` (`BoW`, `alpha=0.5`)** — `F1 = 0,8329`, `Accuracy = 0,8397`, `ROC_AUC = 0,8997` (`~0,13s` huấn luyện).
  - Hạng #4 (tốt nhất trong `Lab03 Core`): **`Naive Bayes` (`BoW`, `alpha=0.5`)** — `F1 = 0,8290`, `Accuracy = 0,8352`, `ROC_AUC = 0,8997`.
  - Mốc đối chiếu **`Dummy` (`most_frequent`)**: `F1 = 0,6657`, `Accuracy = 0,4989`, `Macro_F1 = 0,3328`, `ROC_AUC = 0,5000`.
- **Tổng hợp theo phạm vi:** trung bình nhóm `Mở rộng` đạt `Test F1 = 0,8183` (`ROC_AUC = 0,8918`), cao hơn trung bình nhóm `Lab03 Core` (`F1 = 0,7947`, `ROC_AUC = 0,8537`).
- **Refit `Train + Val` (85%):** cải thiện `Test F1` ở **25/28 cấu hình** (chỉ 3 giảm nhẹ).
- **Kiểm định thống kê:** chênh lệch trung bình `TF-IDF - BoW = -0,0037` F1 (Wilcoxon `p = 0,5830` cho F1, `p = 0,5879` cho `ROC_AUC`); McNemar giữa `#1 Stacking (BoW)` và `#4 Naive Bayes (BoW)` cho `p_Holm = 1,0000`.

### Các điểm nổi bật trong thiết kế thực nghiệm
1. **Kiến trúc hai tầng bám sát `Lab03` kết hợp mở rộng có chủ đích:** bao phủ đầy đủ 9 thuật toán cốt lõi của `Lab03`, đồng thời bổ sung 5 mô hình chuyên biệt cho văn bản thưa giúp `Stacking (BoW)` đạt `F1 = 0,8368`, `Brier = 0,1193`.
2. **So sánh BoW vs TF-IDF có kiểm soát:** khóa đồng nhất `ngram_range=(1, 2)`, `min_df=1` bên trong `sklearn.pipeline.Pipeline`, ngăn rò rỉ từ vựng giữa các tập và đo chính xác thời gian huấn luyện/dự đoán end-to-end.
3. **Tuning gọn ưu tiên mặc định + 5-fold Stratified Group CV:** dùng lưới 142 lượt thử với cấu hình mặc định tại `Candidate_ID = 0` để tránh quá khớp trên 445 mẫu Validation, đồng thời kiểm chứng độ ổn định bằng 5-fold CV (xác nhận `Stacking (BoW)` nhất quán đứng #1 trên cả CV lẫn Test).
4. **Đánh giá xác suất, kiểm định & phân tích lỗi toàn diện:** bổ sung `PR_AUC`, `LogLoss`, `Brier`, ROC/PR curves (`fig15`), đường cong quá khớp `Decision Tree` (`fig08`), kiểm định Wilcoxon + McNemar (Holm), phân tích 2.479 lượt lỗi trên 28 cấu hình tuned (`fig14`), chạy offline hoàn toàn và khóa chất lượng bằng 17 unit test `pytest`.

---

## 6. Tài liệu tham khảo

1. Kotzias, D., Denil, M., De Freitas, N., & Smyth, P. (2015). *From Group to Individual Labels using Deep Features*. KDD 2015. [UCI Sentiment Labelled Sentences](https://archive.ics.uci.edu/dataset/331/sentiment+labelled+sentences).
2. Pedregosa, F., et al. (2011). *Scikit-learn: Machine Learning in Python*. JMLR 12, 2825–2830.
3. Monroe, B. L., Colaresi, M. P., & Quinn, K. M. (2008). *Fightin' Words: Lexical Feature Selection and Evaluation for Identifying the Content of Political Conflict*. Political Analysis, 16(4), 372–403.
4. Maas, A. L., et al. (2011). *Learning Word Vectors for Sentiment Analysis*. ACL 2011.
5. GitHub Repository: [ducanh223019/HW1-Sentiment-Analysis-ML](https://github.com/ducanh223019/HW1-Sentiment-Analysis-ML).
