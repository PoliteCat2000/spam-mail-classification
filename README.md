# Phân loại Thư rác bằng Học Máy

Dự án này phân loại các tin nhắn văn bản thành ham (tin nhắn hợp lệ) hoặc spam (tin nhắn không mong muốn). Dự án triển khai hai bộ phân loại học máy, Multinomial Naive Bayes và Logistic Regression, với chung một quy trình tiền xử lý văn bản và trích xuất đặc trưng Bag-of-Words.

---

## 1. Tổng quan dự án

Phát hiện thư rác là một bài toán phân loại văn bản nhị phân: cho nội dung của một tin nhắn, hệ thống dự đoán xem nó thuộc danh mục ham hay spam. Vì các mô hình học máy yêu cầu đầu vào là số, dự án trước tiên xử lý văn bản tin nhắn và chuyển nó thành một ma trận đặc trưng số thưa (sparse numerical feature matrix).

Cơ sở mã cung cấp hai bộ phân loại được triển khai trong các mô-đun riêng biệt:

- **Multinomial Naive Bayes**: ước lượng xác suất từ theo từng lớp từ số lượng token, sử dụng làm mượt cộng thêm (additive/Laplace smoothing).
- **Logistic Regression**: học trọng số mô hình bằng một quy trình tối ưu hóa lặp.

Cả hai bộ phân loại đều dùng chung quy trình chuyển văn bản thành đặc trưng. Bản thảo README này tập trung vào dữ liệu đầu vào và các giai đoạn tiền xử lý; công thức mô hình và đánh giá thực nghiệm sẽ được ghi chép riêng.

---

## 2. Bộ dữ liệu

Kho lưu trữ chứa ba tệp CSV đã được chia sẵn dưới thư mục `data/raw/`:

| Tệp | Mục đích | Tổng số tin nhắn | Ham | Spam |
|-|-|-|-|-|
| train.csv | Huấn luyện mô hình | 47.392 | 28.560 | 18.832 |
| val.csv | Kiểm định và chọn ngưỡng quyết định | 5.923 | 3.476 | 2.447 |
| test.csv | Đánh giá mô hình | 5.926 | 3.595 | 2.331 |
| **Tổng** | | **59.241** | **35.631** | **23.610** |

Mỗi tệp CSV chứa hai cột:

| Cột | Mô tả | Ví dụ |
|-|-|-|
| text | Nội dung tin nhắn thô | Yeah why not, is the gang all ready |
| label | Danh mục tin nhắn | ham hoặc spam |

`src/data_loader.py` đọc các tệp bằng `pandas.read_csv()` và mã hóa nhãn mục tiêu phân loại như sau:

- ham → 0
- spam → 1

Dữ liệu đã được chia sẵn thành tập huấn luyện, kiểm định và kiểm tra trong kho lưu trữ; trình tải dữ liệu không tạo phân chia mới. Việc kiểm tra các tệp CSV đi kèm cho thấy không có giá trị thiếu trong text hoặc label. Có các hàng trùng lặp, và trình tải hiện tại không loại bỏ chúng.

**Nguồn gốc bộ dữ liệu**: Nguồn gốc bộ dữ liệu gốc không được ghi chép trong các tệp mã nguồn của ZIP. Hãy thêm trích dẫn hoặc URL chính thức sau khi xác minh thay vì gán nguồn mà không có bằng chứng.

---

## 3. Cấu trúc dự án

```
spam-mail-classification/
│
├── main.py                     # Điểm vào chính (hiện mới chỉ có comment)
├── scratch.py                  # Script thử nghiệm: huấn luyện, validate, đánh giá
├── requirements.txt            # Danh sách phụ thuộc
│
├── data/
│   └── raw/
│       ├── train.csv           # Tập huấn luyện
│       ├── val.csv             # Tập kiểm định
│       └── test.csv            # Tập kiểm tra
│
├── models/
│   └── spam_model.joblib       # Mô hình đã huấn luyện được lưu lại
│
└── src/
    ├── config.py               # Đường dẫn và hằng số cấu hình
    ├── data_loader.py          # Đọc CSV và mã hóa nhãn
    ├── preprocessing.py        # Hàm clean_text() chuẩn hóa văn bản
    ├── features.py             # Lớp BagOfWords (fit, transform, fit_transform)
    ├── train.py                # Hàm training() và select_model()
    ├── evaluate.py             # Hàm evaluate() in báo cáo đánh giá
    ├── predict.py              # Hàm predict() tải mô hình và dự đoán
    ├── __init__.py
    │
    └── model/
        ├── base.py             # Lớp trừu tượng Model
        ├── naive_bayes.py      # Triển khai NaiveBayes
        ├── logistic_regression.py  # Triển khai LogisticRegression
        └── __init__.py
```

---

## 4. Công nghệ sử dụng

Tệp `requirements.txt` của dự án khai báo các phụ thuộc sau:

| Công nghệ | Vai trò trong dự án này |
|-|-|
| Python | Ngôn ngữ lập trình được sử dụng xuyên suốt dự án. |
| Pandas | Đọc dữ liệu CSV và lưu trữ văn bản tin nhắn và nhãn dưới dạng DataFrame/Series. |
| NumPy | Hỗ trợ các phép toán mảng, đếm tần suất từ và tính toán số học cho mô hình. |
| NLTK | Cung cấp stopwords tiếng Anh được dùng trong quá trình token hóa. |
| SciPy | Lưu trữ đặc trưng Bag-of-Words dưới dạng ma trận thưa (`lil_matrix` chuyển thành CSR). |
| Scikit-learn | Cung cấp các chỉ số đánh giá như accuracy, F1-score, confusion matrix và classification report. |
| Joblib | Tuần tự hóa và tải mô hình đã huấn luyện. |
| Matplotlib | Được liệt kê là phụ thuộc, nhưng không có lệnh vẽ biểu đồ nào xuất hiện trong các tệp mã nguồn Python đã kiểm tra. |

Dự án còn sử dụng các mô-đun thư viện chuẩn của Python như `re` (biểu thức chính quy), `pathlib` và `typing`.

**Ghi chú triển khai**: Dự án tự triển khai cả Naive Bayes và Logistic Regression trong các lớp Python riêng, sử dụng NumPy và SciPy cho các tính toán nền tảng. Scikit-learn được dùng cho các chỉ số đánh giá; dự án không gọi các bộ ước lượng Naive Bayes hoặc Logistic Regression tích hợp sẵn của nó.

---

## 5. Tiền xử lý dữ liệu

Dự án thay thế các chi tiết biến đổi như liên kết, số tiền tệ, phần trăm, số và dấu câu lặp lại bằng các token dùng chung. Điều này giúp các tin nhắn tương tự có cách biểu diễn nhất quán. Bảng dưới đây cho thấy ví dụ về hiệu ứng tổng thể của `clean_text()`:

| Tin nhắn gốc | Tin nhắn đã chuẩn hóa |
|-|-|
| Call now to receive the $50,000 prize | call now to receive the prize |
| Visit https://example.com today | visit today |
| You won 25%!!! | you won `<MULTI_EXCLAM>` |
| Your code is 4821? | your code is ? |

Sau khi chuẩn hóa, bộ token hóa trích xuất các từ và token đặc biệt và loại bỏ stopwords tiếng Anh. Cùng một quy trình tiền xử lý được áp dụng cho tập huấn luyện, kiểm định, kiểm tra và các tin nhắn mới để tất cả dữ liệu tuân theo một định dạng nhất quán.

---

## 6. Trích xuất đặc trưng: Bag of Words

Các mô hình học máy không thể trực tiếp thực hiện các tính toán số học này trên văn bản thô. Dự án chuyển đổi mỗi tin nhắn thành một vector tần suất token thông qua lớp `BagOfWords` tùy chỉnh trong `src/features.py`.

### 6.1 Xây dựng từ vựng (`fit`)

Phương thức xây dựng từ vựng quét các tin nhắn huấn luyện, xác định các token riêng biệt và đếm tần suất xuất hiện của mỗi token. Các số đếm đó quyết định token nào được giữ lại; từ vựng được giữ lại sau đó được ánh xạ tới các cột đặc trưng.

Từ vựng chỉ được xây dựng từ tập huấn luyện. Dữ liệu kiểm định và kiểm tra không được ảnh hưởng đến những gì mô hình học trong quá trình huấn luyện; sử dụng chúng để xây dựng từ vựng sẽ làm rò rỉ thông tin từ dữ liệu đánh giá. Các tập dữ liệu sau này tái sử dụng từ vựng huấn luyện.

### 6.2 Vector hóa văn bản (`transform`)

Bộ vector hóa biểu diễn mỗi tin nhắn dưới dạng một hàng số đếm token, với một cột cho mỗi token trong từ vựng đã học. Các token không có trong từ vựng đó không thêm đặc trưng nào. Cách biểu diễn này được gọi là Bag of Words: nó ghi lại tần suất xuất hiện của các từ, nhưng không ghi thứ tự của chúng.

Ví dụ minh họa (không phải đầu ra được trích dẫn từ bộ dữ liệu):

Từ vựng: `['claim', 'free', 'meeting']`

| Tin nhắn | claim | free | meeting |
|-|-|-|-|
| claim free free | 1 | 2 | 0 |
| meeting | 0 | 0 | 1 |

### 6.3 Tại sao dùng ma trận thưa?

Hầu hết các tin nhắn chỉ sử dụng một phần nhỏ của toàn bộ từ vựng. Một ma trận đặc sẽ cấp phát không gian cho nhiều số không. Ma trận thưa lưu trữ các số đếm khác không hiệu quả hơn và hỗ trợ các phép toán ma trận được dùng bởi các triển khai mô hình.

### 6.4 Liên hệ với huấn luyện mô hình

Quy trình huấn luyện gọi `fit_transform()` trên văn bản huấn luyện để học từ vựng và thu được ma trận đặc trưng huấn luyện. Mỗi bộ phân loại sau đó gọi `transform()` để biểu diễn các tin nhắn kiểm định, kiểm tra hoặc mới bằng chính từ vựng đã học đó.

---

## 7. Triển khai mô hình

### 7.1 Lớp cơ sở `Model` (`src/model/base.py`)

Lớp trừu tượng `Model` định nghĩa giao diện chung cho cả hai bộ phân loại:

- `__init__(vectorizer=None)`: khởi tạo với một `BagOfWords` mặc định nếu không truyền vào.
- `fit(X_train_set, y_train_set)`: huấn luyện mô hình (lớp con triển khai).
- `predict(texts)`: dự đoán nhãn cho văn bản mới (lớp con triển khai).
- `validate(X_val, y_val)`: chọn ngưỡng quyết định tốt nhất trên tập kiểm định (lớp con triển khai).

### 7.2 Multinomial Naive Bayes (`src/model/naive_bayes.py`)

**Huấn luyện (`fit`)**:

- Gọi `vectorizer.fit_transform()` trên văn bản huấn luyện để thu được ma trận đếm token `X_train`.
- Tách mặt nạ ham (`y == 0`) và spam (`y == 1`).
- Tính tổng số token của mỗi lớp: `total_ham_tokens`, `total_spam_tokens`.
- Tính tần suất từ theo từng lớp: `ham_fq`, `spam_fq` (tổng theo trục 0).
- Áp dụng làm mượt Laplace với `alpha = 1`:

  ```
  P(w | ham)  = (ham_fq[w]  + alpha) / (total_ham_tokens  + alpha * vocab_size)
  P(w | spam) = (spam_fq[w] + alpha) / (total_spam_tokens + alpha * vocab_size)
  ```

- Lưu xác suất tiên nghiệm lớp: `_prior_ham`, `_prior_spam` (tỷ lệ mẫu của mỗi lớp).

**Dự đoán (`predict`)**:

- Biến đổi văn bản đầu vào bằng `vectorizer.transform()`.
- Tính log-xác suất cho mỗi lớp:

  ```
  log P(ham  | x) ∝ X @ log(P(w | ham))  + log(prior_ham)
  log P(spam | x) ∝ X @ log(P(w | spam)) + log(prior_spam)
  ```

- Dự đoán spam nếu `log_probs_spam - log_probs_ham > T`, ngược lại là ham. Ngưỡng `T` mặc định là `0`.

**Kiểm định (`validate`)**:

- Duyệt `T` trong `np.linspace(-10, 10, 21)`.
- Với mỗi `T`, tính F1-score trên tập kiểm định.
- Chọn `T` cho F1-score cao nhất và lưu lại.

### 7.3 Logistic Regression (`src/model/logistic_regression.py`)

**Huấn luyện (`fit`)**:

- Gọi `vectorizer.fit_transform()` trên văn bản huấn luyện.
- Thêm cột bias (toàn số 1) vào ma trận đặc trưng bằng `hstack`.
- Khởi tạo trọng số `theta` ngẫu nhiên nhỏ (chuẩn tắc × 0.01) với seed cố định 42.
- Sử dụng tối ưu hóa lặp với momentum (thuật toán kiểu Nesterov):
   - `num_iterations = 100_000`, `sample_size = 100`, `gamma = 0.9`, `lr = 0.03`.
   - Mỗi vòng: lấy mẫu ngẫu nhiên 100 mẫu, tính gradient của hàm mất mát logistic, cập nhật `v` và `theta`.
- Cứ mỗi 10.000 vòng (và vòng cuối), tính và in loss trung bình trên toàn bộ tập huấn luyện.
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
- Dự đoán spam nếu xác suất `>= T`, ngược lại là ham. Ngưỡng `T` mặc định là `0.5`.

**Kiểm định (`validate`)**:

- Duyệt `T` trong `np.linspace(0.1, 0.9, 11)`.
- Với mỗi `T`, tính F1-score trên tập kiểm định.
- Chọn `T` cho F1-score cao nhất và lưu lại.

---

## 8. Huấn luyện & Kiểm định

### 8.1 Chọn mô hình (`src/train.py`)

Hàm `select_model(selection)` ánh xạ số nguyên sang lớp mô hình:

| Giá trị | Mô hình |
|-|-|
| 0 | `NaiveBayes` |
| 1 | `LogisticRegression` |

Nếu giá trị không hợp lệ, in thông báo "Invalid selection!" và trả về `None`.

### 8.2 Quy trình huấn luyện (`training`)

1. Chọn mô hình theo `model_selection`.
2. Gọi `load_data()` để tải train, test, val.
3. Lấy `X_train = train['text']`, `y_train = train['label']`.
4. Gọi `model.fit(X_train, y_train)`.
5. Tạo thư mục `models/` nếu chưa có.
6. Lưu mô hình vào `config.MODEL_PATH` bằng `joblib.dump()`.
7. Trả về mô hình đã huấn luyện.

### 8.3 Quy trình kiểm định (`scratch.py`)

Script `scratch.py` minh họa quy trình đánh giá:

1. Tải dữ liệu test và val.
2. Tải mô hình đã lưu từ `models/spam_model.joblib`.
3. **Đánh giá không validate**: gọi `evaluate(model, X_test, y_test)` với ngưỡng mặc định.
4. **Đánh giá có validate**: gọi `model.validate(X_val, y_val)` để chọn ngưỡng tối ưu trên tập val, sau đó gọi `evaluate(model, X_test, y_test)`.
5. In "COMPLETE" khi xong.

### 8.4 Hàm đánh giá (`src/evaluate.py`)

Hàm `evaluate(model, X_test, y_test)`:

- Gọi `model.predict(X_test)` để lấy dự đoán.
- In `classification_report` với tên lớp `['ham', 'spam']`.
- In `confusion_matrix`.
- In `Accuracy` theo phần trăm (2 chữ số thập phân).

---

## 9. Kết quả thực nghiệm

> **Lưu ý**: Phần này cần được điền sau khi chạy thực tế phiên bản GitHub chính xác. Không trích dẫn điểm accuracy hoặc F1 nếu chưa xác minh.

Khi chạy `scratch.py` với mô hình đã huấn luyện, kết quả sẽ được in ra theo định dạng:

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

Để có kết quả thực nghiệm đầy đủ, cần chạy:

```python
from src.train import training
training(0)  # Naive Bayes
# hoặc
training(1)  # Logistic Regression
```

sau đó chạy `scratch.py` để đánh giá.

---

## 10. Cài đặt & Sử dụng

### 10.1 Cài đặt

```bash
# Cài đặt các phụ thuộc
pip install -r requirements.txt
```

### 10.2 Huấn luyện mô hình

Mở `scratch.py` và bỏ comment dòng huấn luyện tương ứng:

```python
from src.train import training

# Huấn luyện Naive Bayes (nhanh hơn)
training(0)

# Hoặc huấn luyện Logistic Regression (lâu hơn)
# training(1)
```

Chạy:

```bash
python scratch.py
```

Mô hình sẽ được lưu vào `models/spam_model.joblib`.

### 10.3 Đánh giá mô hình

Chạy `scratch.py` (sau khi đã huấn luyện) để xem kết quả đánh giá trên tập test, cả trước và sau khi validate ngưỡng trên tập val.

### 10.4 Dự đoán tin nhắn mới

```python
from src.predict import predict

# Dự đoán một tin nhắn
result = predict("Congratulations! You won a free prize!")
print(result)  # [1] nghĩa là spam

# Dự đoán nhiều tin nhắn
results = predict([
    "Hey, are we still meeting for lunch?",
    "You have won $1000! Call now!"
])
print(results)
```

### 10.5 Cấu trúc cấu hình (`src/config.py`)

| Hằng số | Giá trị | Ý nghĩa |
|-|-|-|
| `BASE_DIR` | Thư mục gốc dự án | Đường dẫn nền |
| `TRAIN_PATH` | `data/raw/train.csv` | Tập huấn luyện |
| `TEST_PATH` | `data/raw/test.csv` | Tập kiểm tra |
| `VAL_PATH` | `data/raw/val.csv` | Tập kiểm định |
| `MODEL_PATH` | `models/spam_model.joblib` | Nơi lưu mô hình |
| `TEST_SIZE` | `0.2` | (Hiện không được sử dụng trong loader) |
| `RANDOM_STATE` | `42` | (Hiện không được sử dụng trong loader) |

---

## 11. Hạn chế & Hướng phát triển

### 11.1 Hạn chế hiện tại

- **Dữ liệu trùng lặp**: Các hàng trùng lặp tồn tại trong CSV nhưng trình tải hiện tại không loại bỏ chúng, có thể ảnh hưởng đến tính khách quan của đánh giá.
- **Nguồn gốc dữ liệu chưa rõ**: Không có trích dẫn hoặc URL chính thức cho bộ dữ liệu gốc trong mã nguồn.
- **`main.py` chưa hoàn thiện**: Tệp `main.py` hiện chỉ chứa comment `# Something in here`, chưa có điểm vào chính thức cho dự án.
- **`TEST_SIZE` và `RANDOM_STATE` không dùng**: Hai hằng số trong `config.py` được khai báo nhưng không được sử dụng trong `data_loader.py` (dữ liệu đã chia sẵn).
- **Matplotlib không dùng**: Được khai báo trong `requirements.txt` nhưng không có lệnh vẽ biểu đồ nào trong mã nguồn.
- **Logistic Regression chậm**: Với 100.000 vòng lặp và mỗi 10.000 vòng tính loss trên toàn bộ tập huấn luyện, quá trình huấn luyện Logistic Regression mất nhiều thời gian.
- **Không có cơ chế dừng sớm**: Logistic Regression không có early stopping; luôn chạy đủ 100.000 vòng.
- **Ngưỡng quyết định chỉ tối ưu F1**: `validate()` chỉ tối ưu F1-score, không xem xét các chỉ số khác như precision, recall hoặc chi phí false positive/false negative.
- **Chưa có kiểm tra dữ liệu đầu vào**: Hàm `predict()` không kiểm tra tính hợp lệ của đầu vào (ví dụ: `None`, chuỗi rỗng).
- **Chưa có xử lý mất cân bằng lớp**: Dữ liệu có sự chênh lệch giữa ham và spam nhưng không có cơ chế cân bằng lớp (class weighting, oversampling, undersampling).
- **Chưa có đánh giá chéo**: Không có cross-validation; chỉ dùng một tập kiểm định cố định.

### 11.2 Hướng phát triển

- **Loại bỏ trùng lặp**: Thêm bước loại bỏ hàng trùng lặp trong `data_loader.py` trước khi huấn luyện/đánh giá.
- **Bổ sung nguồn dữ liệu**: Ghi rõ trích dẫn hoặc URL chính thức của bộ dữ liệu gốc.
- **Hoàn thiện `main.py`**: Xây dựng giao diện dòng lệnh (CLI) cho huấn luyện, đánh giá và dự đoán.
- **Thêm early stopping**: Cho Logistic Regression dừng sớm khi loss không cải thiện.
- **Tối ưu hóa siêu tham số**: Thử nghiệm các giá trị `lr`, `gamma`, `sample_size`, `num_iterations` khác nhau.
- **Đánh giá đa chỉ số**: Mở rộng `validate()` để tối ưu theo precision, recall hoặc F-beta tùy theo mục tiêu.
- **Xử lý mất cân bằng lớp**: Thêm class weighting hoặc kỹ thuật resampling.
- **Cross-validation**: Thêm đánh giá chéo k-fold để có kết quả ổn định hơn.
- **Vẽ biểu đồ**: Sử dụng Matplotlib để trực quan hóa confusion matrix, đường cong loss, phân phối xác suất.
- **Cải thiện tiền xử lý**: Thêm stemming/lemmatization, xử lý từ viết tắt, chuẩn hóa tốt hơn.
- **Thử nghiệm mô hình khác**: SVM, Random Forest, Gradient Boosting, hoặc mô hình dựa trên embedding.
- **Đóng gói mô hình**: Cung cấp API hoặc giao diện web để dự đoán trực tuyến.
- **Kiểm thử đơn vị**: Viết unit test cho các hàm tiền xử lý, trích xuất đặc trưng và mô hình.
