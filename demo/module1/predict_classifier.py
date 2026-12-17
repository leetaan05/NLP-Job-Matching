import os
import joblib
import re

# Lấy đường dẫn tuyệt đối của thư mục chứa file này
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, 'Naive_bayes', 'naive_bayes_model.pkl')
VECTORIZER_PATH = os.path.join(BASE_DIR, 'Naive_bayes', 'tfidf_vectorizer.pkl')

def clean_text(text):
    """Tiền xử lý text giống hệt như lúc training"""
    text = str(text).lower()
    text = re.sub(r'[^a-z0-9\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def predict_category(text):
    """Dự đoán ngành nghề từ một đoạn mô tả"""
    if not os.path.exists(MODEL_PATH) or not os.path.exists(VECTORIZER_PATH):
        return "Lỗi: Không tìm thấy file model hoặc vectorizer trong thư mục Naive_bayes."
    
    with open(VECTORIZER_PATH, 'rb') as f:
        vectorizer = joblib.load(f)
    with open(MODEL_PATH, 'rb') as f:
        model = joblib.load(f)
        
    cleaned_text = clean_text(text)
    vectorized_text = vectorizer.transform([cleaned_text])
    prediction = model.predict(vectorized_text)
    
    return prediction[0]

if __name__ == "__main__":
    # Test thử
    test_text = "We are looking for a Python Developer with Django experience."
    print("Dự đoán:", predict_category(test_text))
