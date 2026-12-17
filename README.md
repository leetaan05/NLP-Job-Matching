# NLP Job Matching

 xử lý ngôn ngữ tự nhiên (NLP) cho bài toán phân tích tin tuyển dụng và gợi ý việc làm dựa trên kỹ năng. Giao diện Streamlit nhận mô tả công việc hoặc nội dung hồ sơ dưới dạng văn bản.

| Thành phần | Kỹ thuật |
| --- | --- |
| Phân loại tin tuyển dụng | TF-IDF và Naive Bayes trong demo. Notebook RoBERTa phục vụ huấn luyện và so sánh. |
| Trích xuất thông tin | Qwen2.5 qua Ollama trích xuất kỹ năng, kinh nghiệm và các trường trong mô tả việc làm. |
| Gợi ý việc làm | Biểu diễn kỹ năng bằng TF-IDF, xếp hạng theo cosine similarity. |
| Lưu trữ và giải thích | SQLite lưu tin và kỹ năng. Các script LIME hỗ trợ giải thích bộ phân loại. |

## Chạy demo

Cài Python và Ollama. Từ thư mục gốc, cài thư viện và tải mô hình dùng cho chức năng trích xuất.

```bash
python -m pip install -r requirements.txt
ollama pull qwen2.5:3b
```

Khởi động Ollama tại localhost:11434. Đặt các file cục bộ từ bản BTLDA gốc vào các đường dẫn tương ứng.

| Chức năng | File cục bộ |
| --- | --- |
| Phân loại | `demo/module1/Naive_bayes/naive_bayes_model.pkl` và `demo/module1/Naive_bayes/tfidf_vectorizer.pkl` |
| Gợi ý | `demo/module3/tfidf_vectorizer_rec.pkl`, `demo/module3/job_vectors.pkl` và `demo/module3/valid_jobs.json` từ cùng một lần tạo |
| Duyệt database gốc | `source/database/job_matching.db` |

Dùng bản scikit-learn đã tạo các file pickle và chỉ nạp artifact từ nguồn tin cậy. Ứng dụng tự tạo `demo/jobs_new.db` cho dữ liệu nhập trong demo.

```bash
python -m streamlit run demo/app.py
```

## Mã nguồn và notebook

- [demo](demo) chứa giao diện và các module suy luận.
- [source](source) chứa notebook huấn luyện, script trích xuất, giải thích mô hình và xử lý SQLite.
- [data](data) chứa notebook phân tích dữ liệu. Để chạy notebook, chuẩn bị dữ liệu đầu vào theo từng notebook và cập nhật đường dẫn lưu trữ.

Dữ liệu tuyển dụng, khóa API, database và checkpoint huấn luyện được giữ cục bộ. Script giải thích RoBERTa đọc checkpoint tại `source/model_roberta/`.
