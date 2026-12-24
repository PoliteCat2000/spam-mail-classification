# Phân loại tin nhắn spam bằng thuật toán naive bayes và logistic regression

Dự án này phân loại tin nhắn văn bản thành ham hoặc spam . Có hai mô hình được cài đặt là Multinomial Naive Bayes và Logistic Regression, dùng chung một pipeline tiền xử lý văn bản và trích xuất đặc trưng Bag-of-Words.

---

## 1. Tổng quan dự án

Bài toán đặt ra khá đơn giản: cho nội dung một tin nhắn, đoán xem nó là ham hay spam. Đây là bài toán phân loại nhị phân. Vì mô hình học máy chỉ làm việc với số, nên trước tiên phải xử lý văn bản rồi chuyển thành ma trận đặc trưng số (dạng thưa để tiết kiệm bộ nhớ).

Code chia làm hai mô hình, mỗi mô hình nằm ở một module riêng:

- **Multinomial Naive Bayes**: tính xác suất của từng từ theo từng lớp dựa trên số lần xuất hiện, có làm mượt Laplace.
- **Logistic Regression**: học trọng số bằng một quy trình tối ưu hóa lặp.

Cả hai mô hình đều dùng chung phần chuyển văn bản thành đặc trưng. README này chủ yếu nói về dữ liệu đầu vào và các bước tiền xử lý; phần công thức mô hình và đánh giá thực nghiệm sẽ ghi ở chỗ khác.

---

## 2. Bộ dữ liệu

Trong thư mục `data/raw/` có sẵn ba file CSV đã chia sẵn:

| File | Mục đích | Tổng tin nhắn | Ham | Spam |
|-|-|-|-|-|
| train.csv | Huấn luyện | 47.392 | 28.560 | 18.832 |
| val.csv | Kiểm định và chọn ngưỡng quyết định | 5.923 | 3.476 | 2.447 |
| test.csv | Đánh giá | 5.926 | 3.595 | 2.331 |
| **Tổng** | | **59.241** | **35.631** | **23.610** |

Mỗi file CSV có hai cột:

| Cột | Mô tả | Ví dụ |
|-|-|-|
| text | Nội dung tin nhắn thô | Yeah why not, is the gang all ready |
| label | Nhãn tin nhắn | ham hoặc spam |

`src/data_loader.py` đọc file bằng `pandas.read_csv()` rồi mã hóa nhãn:

- ham → 0
- spam → 1

Dữ liệu đã được chia sẵn trong repo, loader không tự chia lại. Kiểm tra các file CSV thì thấy không có giá trị thiếu ở text hay label. Có vài dòng trùng lặp nhưng loader hiện tại không lọc bỏ.

**Nguồn dữ liệu**: Trong mã nguồn không ghi rõ bộ dữ liệu gốc lấy từ đâu. Cần bổ sung trích dẫn hoặc URL chính thức sau khi xác minh, đừng gán nguồn khi chưa có bằng chứng.

---

## 3. Cấu trúc dự án

```
spam-mail-classification/
│
├── main.py                     # Điểm vào chính (hiện chỉ có comment)
├── scratch.py                  # Script thử nghiệm: huấn luyện, validate, đánh giá
├── requirements.txt            # Danh sách thư viện cần cài
│
├── data/
│   └── raw/
│       ├── train.csv
│       ├── val.csv
│       └── test.csv
│
├── models/
│   └── spam_model.joblib       # Mô hình đã huấn luyện
│
└── src/
    ├── config.py               # Đường dẫn và hằng số cấu hình
    ├── data_loader.py          # Đọc CSV và mã hóa nhãn
    ├── preprocessing.py        # Hàm clean_text()
    ├── features.py             # Lớp BagOfWords
    ├── train.py                # Hàm training() và select_model()
    ├── evaluate.py             # Hàm evaluate()
    ├── predict.py              # Hàm predict()
    ├── __init__.py
    │
    └── model/
        ├── base.py             # Lớp trừu tượng Model
        ├── naive_bayes.py      # Cài đặt NaiveBayes
        ├── logistic_regression.py  # Cài đặt LogisticRegression
        └── __init__.py
```

---

## 4. Công nghệ sử dụng

`requirements.txt` khai báo các thư viện sau:

| Thư viện | Dùng để làm gì |
|-|-|
| Python | Ngôn ngữ chính của dự án. |
| Pandas | Đọc CSV, lưu text và label dưới dạng DataFrame/Series. |
| NumPy | Tính toán mảng, đếm tần suất từ, tính toán số cho mô hình. |
| NLTK | Lấy danh sách stopwords tiếng Anh khi tokenize. |
| SciPy | Lưu đặc trưng Bag-of-Words dạng ma trận thưa (`lil_matrix` rồi chuyển sang CSR). |
| Scikit-learn | Tính các chỉ số đánh giá: accuracy, F1-score, confusion matrix, classification report. |
| Joblib | Lưu và tải mô hình đã huấn luyện. |
| Matplotlib | Có khai báo nhưng không thấy chỗ nào trong code dùng để vẽ. |

Ngoài ra còn dùng các module chuẩn của Python như `re`, `pathlib`, `typing`.

**Lưu ý**: Cả Naive Bayes và Logistic Regression đều được tự cài đặt bằng lớp Python riêng, dùng NumPy và SciPy cho tính toán. Scikit-learn chỉ dùng để tính chỉ số đánh giá, không gọi mô hình có sẵn của nó.

---

## 5. Tiền xử lý dữ liệu

Mục đích của bước này là thay các chi tiết hay thay đổi (link, số tiền, phần trăm, số, dấu câu lặp) bằng token chung, để các tin nhắn tương tự nhau có cách biểu diễn giống nhau. Ví dụ kết quả của `clean_text()`:

| Tin nhắn gốc | Sau khi chuẩn hóa |
|-|-|
| Call now to receive the $50,000 prize | call now to receive the prize |
| Visit https://example.com today | visit today |
| You won 25%!!! | you won `<MULTI_EXCLAM>` |
| Your code is 4821? | your code is ? |

Sau khi chuẩn hóa, tokenizer tách từ và token đặc biệt ra, rồi bỏ stopwords tiếng Anh. Cùng một quy trình được áp dụng cho train, val, test và tin nhắn mới để mọi thứ nhất quán.

---

## 6. Trích xuất đặc trưng: Bag of Words

Mô hình học máy không tính toán trực tiếp trên văn bản thô được. Vì vậy mỗi tin nhắn được chuyển thành vector tần suất token thông qua lớp `BagOfWords` trong `src/features.py`.

### 6.1 Xây dựng từ vựng (`fit`)

Hàm `fit` quét các tin nhắn trong tập train, tìm các token khác nhau và đếm số lần xuất hiện của từng token. Dựa vào số đếm đó để quyết định giữ token nào, rồi ánh xạ từ vựng giữ lại sang các cột đặc trưng.

Từ vựng chỉ được xây từ tập train. Tập val và test không được tham gia vào việc xây từ vựng, vì nếu dùng chúng thì thông tin từ dữ liệu đánh giá sẽ bị rò rỉ vào quá trình huấn luyện. Các tập sau này sẽ dùng lại từ vựng của tập train.

### 6.2 Vector hóa văn bản (`transform`)

Mỗi tin nhắn được biểu diễn thành một hàng số đếm token, mỗi cột ứng với một token trong từ vựng đã học. Token không có trong từ vựng thì không tạo đặc trưng nào. Đây chính là Bag of Words: chỉ quan tâm từ xuất hiện bao nhiêu lần, không quan tâm thứ tự.

Ví dụ minh họa (không phải kết quả thật từ dữ liệu):

Từ vựng: `['claim', 'free', 'meeting']`

| Tin nhắn | claim | free | meeting |
|-|-|-|-|
| claim free free | 1 | 2 | 0 |
| meeting | 0 | 0 | 1 |

### 6.3 Vì sao dùng ma trận thưa?

Đa số tin nhắn chỉ dùng một phần rất nhỏ của cả từ vựng. Nếu dùng ma trận đặc thì sẽ tốn chỗ cho rất nhiều số 0. Ma trận thưa chỉ lưu các giá trị khác 0, tiết kiệm bộ nhớ hơn và vẫn hỗ trợ các phép toán mà mô hình cần.

### 6.4 Liên hệ với huấn luyện

Khi huấn luyện, gọi `fit_transform()` trên văn bản train để vừa học từ vựng vừa thu được ma trận đặc trưng train. Sau đó mỗi mô hình gọi `transform()` để biểu diễn val, test hoặc tin nhắn mới theo đúng từ vựng đã học.

---

## 7. Triển khai mô hình

### 7.1 Lớp cơ sở `Model` (`src/model/base.py`)

Lớp `Model` là lớp trừu tượng, định nghĩa giao diện chung cho cả hai mô hình:

- `__init__(vectorizer=None)`: nếu không truyền vectorizer thì mặc định dùng `BagOfWords`.
- `fit(X_train_set, y_train_set)`: huấn luyện (lớp con tự cài).
- `predict(texts)`: dự đoán nhãn cho văn bản mới (lớp con tự cài).
- `validate(X_val, y_val)`: chọn ngưỡng quyết định tốt nhất trên tập val (lớp con tự cài).

### 7.2 Multinomial Naive Bayes (`src/model/naive_bayes.py`)

**Huấn luyện (`fit`)**:

- Gọi `vectorizer.fit_transform()` trên văn bản train để có ma trận đếm token `X_train`.
- Tách mask cho ham (`y == 0`) và spam (`y == 1`).
- Tính tổng số token mỗi lớp: `total_ham_tokens`, `total_spam_tokens`.
- Tính tần suất từ theo lớp: `ham_fq`, `spam_fq` (sum theo trục 0).
- Làm mượt Laplace với `alpha = 1`:

  ```
  P(w | ham)  = (ham_fq[w]  + alpha) / (total_ham_tokens  + alpha * vocab_size)
  P(w | spam) = (spam_fq[w] + alpha) / (total_spam_tokens + alpha * vocab_size)
  ```

- Lưu xác suất tiên nghiệm của mỗi lớp: `_prior_ham`, `_prior_spam` (tỷ lệ mẫu mỗi lớp).

**Dự đoán (`predict`)**:

- Biến đổi văn bản đầu vào bằng `vectorizer.transform()`.
- Tính log-xác suất cho mỗi lớp:

  ```
  log P(ham  | x) ∝ X @ log(P(w | ham))  + log(prior_ham)
  log P(spam | x) ∝ X @ log(P(w | spam)) + log(prior_spam)
  ```

- Nếu `log_probs_spam - log_probs_ham > T` thì đoán spam, ngược lại là ham. Mặc định `T = 0`.

**Kiểm định (`validate`)**:

- Thử `T` trong `np.linspace(-10, 10, 21)`.
- Với mỗi `T`, tính F1-score trên tập val.
- Chọn `T` cho F1 cao nhất rồi lưu lại.

### 7.3 Logistic Regression (`src/model/logistic_regression.py`)

**Huấn luyện (`fit`)**:

- Gọi `vectorizer.fit_transform()` trên văn bản train.
- Thêm cột bias (toàn số 1) vào ma trận đặc trưng bằng `hstack`.
- Khởi tạo `theta` ngẫu nhiên nhỏ (chuẩn tắc × 0.01), seed cố định 42.
- Tối ưu hóa lặp với momentum (kiểu Nesterov):
  - `num_iterations = 100_000`, `sample_size = 100`, `gamma = 0.9`, `lr = 0.03`.
  - Mỗi vòng: lấy ngẫu nhiên 100 mẫu, tính gradient của hàm mất mát logistic, cập nhật `v` và `theta`.
- Cứ 10.000 vòng (và vòng cuối) thì tính và in loss trung bình trên toàn tập train.
- Lưu `theta` sau khi huấn luyện.

**Hàm sigmoid**:

```python
def sigmoid(self, x):
    x = np.clip(x, -500, 500)
    return 1 / (1 + np.e ** -x)
```

**Dự đoán (`predict`)**:

- Biến đổi văn bản đầu vào và thêm cột bias.
- Tính xác suất `sigmoid(X @ theta)`.
- Nếu xác suất `>= T` thì đoán spam, ngược lại là ham. Mặc định `T = 0.5`.

**Kiểm định (`validate`)**:

- Thử `T` trong `np.linspace(0.1, 0.9, 11)`.
- Với mỗi `T`, tính F1-score trên tập val.
- Chọn `T` cho F1 cao nhất rồi lưu lại.

---

## 8. Huấn luyện & Kiểm định

### 8.1 Chọn mô hình (`src/train.py`)

Hàm `select_model(selection)` ánh xạ số nguyên sang lớp mô hình:

| Giá trị | Mô hình |
|-|-|
| 0 | `NaiveBayes` |
| 1 | `LogisticRegression` |

Nếu giá trị không hợp lệ thì in "Invalid selection!" và trả về `None`.

### 8.2 Quy trình huấn luyện (`training`)

1. Chọn mô hình theo `model_selection`.
2. Gọi `load_data()` để tải train, test, val.
3. Lấy `X_train = train['text']`, `y_train = train['label']`.
4. Gọi `model.fit(X_train, y_train)`.
5. Tạo thư mục `models/` nếu chưa có.
6. Lưu mô hình vào `config.MODEL_PATH` bằng `joblib.dump()`.
7. Trả về mô hình đã huấn luyện.

### 8.3 Quy trình kiểm định (`scratch.py`)

`scratch.py` minh họa các bước đánh giá:

1. Tải dữ liệu test và val.
2. Tải mô hình đã lưu từ `models/spam_model.joblib`.
3. **Không validate**: gọi `evaluate(model, X_test, y_test)` với ngưỡng mặc định.
4. **Có validate**: gọi `model.validate(X_val, y_val)` để chọn ngưỡng tối ưu trên val, sau đó gọi `evaluate(model, X_test, y_test)`.
5. In "COMPLETE" khi xong.

### 8.4 Hàm đánh giá (`src/evaluate.py`)

Hàm `evaluate(model, X_test, y_test)`:

- Gọi `model.predict(X_test)` để lấy dự đoán.
- In `classification_report` với tên lớp `['ham', 'spam']`.
- In `confusion_matrix`.
- In `Accuracy` theo phần trăm (2 chữ số thập phân).

---

## 9. Kết quả thực nghiệm

> **Lưu ý**: Mục này cần điền sau khi chạy thực tế phiên bản GitHub chính xác. Đừng trích dẫn accuracy hay F1 khi chưa xác minh.

Khi chạy `scratch.py` với mô hình đã huấn luyện, kết quả sẽ in ra theo dạng:

```
Without validate
              precision    recall  f1-score   support

         ham        ...       ...       ...      ...
        spam        ...       ...       ...      ...

    accuracy                            ...      ...
   macro avg        ...       ...       ...      ...
weighted avg        ...       ...       ...      ...

[[... ...]
 [... ...]]
Accuracy: ...%

With validate
              precision    recall  f1-score   support

         ham        ...       ...       ...      ...
        spam        ...       ...       ...      ...

    accuracy                            ...      ...
   macro avg        ...       ...       ...      ...
weighted avg        ...       ...       ...      ...

[[... ...]
 [... ...]]
Accuracy: ...%

COMPLETE
```

Để có kết quả đầy đủ, chạy:

```python
from src.train import training
training(0)  # Naive Bayes
# hoặc
training(1)  # Logistic Regression
```

rồi chạy `scratch.py` để đánh giá.

---

## 10. Cài đặt & Sử dụng

### 10.1 Cài đặt

```bash
pip install -r requirements.txt
```

### 10.2 Huấn luyện mô hình

Mở `scratch.py` và bỏ comment dòng huấn luyện tương ứng:

```python
from src.train import training

# Huấn luyện Naive Bayes (nhanh hơn)
training(0)

# Hoặc Logistic Regression (lâu hơn)
# training(1)
```

Chạy:

```bash
python scratch.py
```

Mô hình sẽ được lưu vào `models/spam_model.joblib`.

### 10.3 Đánh giá mô hình

Chạy `scratch.py` (sau khi đã huấn luyện) để xem kết quả trên tập test, cả trước và sau khi validate ngưỡng trên tập val.

### 10.4 Dự đoán tin nhắn mới

```python
from src.predict import predict

# Một tin nhắn
result = predict("Congratulations! You won a free prize!")
print(result)  # [1] nghĩa là spam

# Nhiều tin nhắn
results = predict([
    "Hey, are we still meeting for lunch?",
    "You have won $1000! Call now!"
])
print(results)
```

### 10.5 Cấu hình (`src/config.py`)

| Hằng số | Giá trị | Ý nghĩa |
|-|-|-|
| `BASE_DIR` | Thư mục gốc dự án | Đường dẫn nền |
| `TRAIN_PATH` | `data/raw/train.csv` | Tập huấn luyện |
| `TEST_PATH` | `data/raw/test.csv` | Tập kiểm tra |
| `VAL_PATH` | `data/raw/val.csv` | Tập kiểm định |
| `MODEL_PATH` | `models/spam_model.joblib` | Nơi lưu mô hình |
| `TEST_SIZE` | `0.2` | (hiện không dùng trong loader) |
| `RANDOM_STATE` | `42` | (hiện không dùng trong loader) |

---

## 11. Hạn chế & Hướng phát triển

### 11.1 Hạn chế hiện tại

- **Dữ liệu trùng lặp**: CSV có dòng trùng nhưng loader không lọc, có thể làm kết quả đánh giá kém khách quan.
- **Nguồn dữ liệu chưa rõ**: Không có trích dẫn hay URL chính thức cho bộ dữ liệu gốc.
- **`main.py` chưa hoàn thiện**: Hiện chỉ có comment `# Something in here`, chưa có điểm vào chính thức.
- **`TEST_SIZE` và `RANDOM_STATE` không dùng**: Khai báo trong `config.py` nhưng `data_loader.py` không dùng (vì dữ liệu đã chia sẵn).
- **Matplotlib không dùng**: Có trong `requirements.txt` nhưng không có chỗ nào vẽ biểu đồ.
- **Logistic Regression chậm**: 100.000 vòng lặp, cứ 10.000 vòng lại tính loss trên toàn tập train nên huấn luyện mất khá nhiều thời gian.
- **Không có early stopping**: Logistic Regression luôn chạy đủ 100.000 vòng.
- **Ngưỡng chỉ tối ưu F1**: `validate()` chỉ tối ưu F1-score, không xét precision, recall hay chi phí false positive/false negative.
- **Chưa kiểm tra đầu vào**: `predict()` không kiểm tra đầu vào hợp lệ (ví dụ `None`, chuỗi rỗng).
- **Chưa xử lý mất cân bằng lớp**: Dữ liệu ham nhiều hơn spam nhưng không có class weighting hay resampling.
- **Chưa có cross-validation**: Chỉ đánh giá trên một tập kiểm định cố định.

### 11.2 Hướng phát triển

- **Lọc trùng lặp**: Thêm bước loại bỏ dòng trùng trong `data_loader.py` trước khi huấn luyện/đánh giá.
- **Bổ sung nguồn dữ liệu**: Ghi rõ trích dẫn hoặc URL chính thức của bộ dữ liệu gốc.
- **Hoàn thiện `main.py`**: Xây CLI cho huấn luyện, đánh giá và dự đoán.
- **Thêm early stopping**: Logistic Regression dừng sớm khi loss không cải thiện.
- **Tối ưu siêu tham số**: Thử các giá trị `lr`, `gamma`, `sample_size`, `num_iterations` khác nhau.
- **Đánh giá đa chỉ số**: Mở rộng `validate()` để tối ưu theo precision, recall hoặc F-beta tùy mục tiêu.
- **Xử lý mất cân bằng lớp**: Thêm class weighting hoặc kỹ thuật resampling.
- **Cross-validation**: Thêm k-fold để kết quả ổn định hơn.
- **Vẽ biểu đồ**: Dùng Matplotlib để trực quan hóa confusion matrix, đường loss, phân phối xác suất.
- **Cải thiện tiền xử lý**: Thêm stemming/lemmatization, xử lý từ viết tắt, chuẩn hóa tốt hơn.
- **Thử mô hình khác**: SVM, Random Forest, Gradient Boosting, hoặc mô hình dựa trên embedding.
- **Đóng gói mô hình**: Cung cấp API hoặc giao diện web để dự đoán trực tuyến.
- **Viết unit test**: Kiểm thử các hàm tiền xử lý, trích xuất đặc trưng và mô hình.
