import os
import joblib
import json
from sklearn.metrics.pairwise import cosine_similarity

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
VECTORIZER_PATH = os.path.join(BASE_DIR, 'tfidf_vectorizer_rec.pkl')
VECTORS_PATH = os.path.join(BASE_DIR, 'job_vectors.pkl')
DATA_PATH = os.path.join(BASE_DIR, 'valid_jobs.json') 

def recommend_jobs(user_skills_text, top_n=5):
    """Gợi ý việc làm dựa trên các kỹ năng đầu vào"""
    if not os.path.exists(VECTORIZER_PATH) or not os.path.exists(VECTORS_PATH):
        return [{"error": "Không tìm thấy file vectorizer hoặc job_vectors."}]
        
    with open(VECTORIZER_PATH, 'rb') as f:
        vectorizer = joblib.load(f)
    with open(VECTORS_PATH, 'rb') as f:
        job_vectors = joblib.load(f)
        
    # Biến đổi kỹ năng của người dùng thành vector
    user_vec = vectorizer.transform([user_skills_text])
    
    # Tính Cosine Similarity
    similarities = cosine_similarity(user_vec, job_vectors).flatten()
    
    # Lấy top N chỉ số có độ tương đồng cao nhất
    top_indices = similarities.argsort()[-top_n:][::-1]
    
    # Đọc dữ liệu jobs (trong thực tế có thể query thẳng từ SQLite DB)
    if not os.path.exists(DATA_PATH):
         return [{"error": f"Không tìm thấy dữ liệu: {DATA_PATH}"}]
         
    with open(DATA_PATH, 'r', encoding='utf-8') as f:
        jobs = json.load(f)
        
    recommended_jobs = []
    for idx in top_indices:
        job = jobs[idx]
        job['similarity_score'] = round(similarities[idx] * 100, 2)
        recommended_jobs.append(job)
        
    return recommended_jobs

if __name__ == "__main__":
    # Test thử
    test_skills = "python sql machine learning"
    results = recommend_jobs(test_skills, top_n=3)
    for r in results:
        print(f"- {r.get('job_title', 'Unknown')} (Score: {r.get('similarity_score')}%)")
