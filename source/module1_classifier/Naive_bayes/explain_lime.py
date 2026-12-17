import sys
sys.stdout.reconfigure(encoding='utf-8')
import os
import joblib
from lime.lime_text import LimeTextExplainer

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# Đường dẫn tới các file model đã train của Module 1
VECTORIZER_PATH = r"d:\DOANTTNT\BTLDA\demo\module1\Naive_bayes\tfidf_vectorizer.pkl"
MODEL_PATH = r"d:\DOANTTNT\BTLDA\demo\module1\Naive_bayes\naive_bayes_model.pkl"

def main():
    # 1. Load Model và Vectorizer
    print("Đang tải mô hình...")
    vectorizer = joblib.load(VECTORIZER_PATH)
    model = joblib.load(MODEL_PATH)
    class_names = model.classes_
    
    # 2. Định nghĩa hàm pipeline cho LIME
    # LIME yêu cầu một hàm nhận vào list các text và trả về xác suất của từng class
    def predict_proba(texts):
        # Chuyển đổi text sang dạng mảng TF-IDF
        vecs = vectorizer.transform(texts)
        # Lấy xác suất dự đoán từ mô hình Naive Bayes
        return model.predict_proba(vecs)
    
    # 3. Khởi tạo LIME Explainer
    explainer = LimeTextExplainer(class_names=class_names)
    
    # 4. Đoạn Job Description mẫu để test XAI
    sample_jd = """
    We are looking for a Software Engineer with strong skills in Python and SQL. 
    You will build Machine Learning models, manage databases, and deploy web applications. 
    Experience with Teamwork and good Communication skills are a plus.
    """
    
    print("\n[Văn bản đầu vào]:", sample_jd.strip())
    
    # Lấy dự đoán thực tế của mô hình trước
    vec = vectorizer.transform([sample_jd])
    pred_idx = model.predict(vec)[0]
    print(f"\n[Dự đoán của mô hình]: {pred_idx}")
    
    # 5. Sinh lời giải thích bằng LIME
    print("\nĐang chạy XAI (LIME) để giải thích quyết định...")
    exp = explainer.explain_instance(sample_jd, predict_proba, num_features=6, top_labels=1)
    
    # In ra terminal
    print("\n--- LÝ DO MÔ HÌNH PHÂN LOẠI VÀO NGÀNH ĐÓ ---")
    # Lấy index của class có xác suất cao nhất
    top_class_idx = exp.available_labels()[0]
    print(f"Nhãn được giải thích: {class_names[top_class_idx]}")
    for feature, weight in exp.as_list(label=top_class_idx):
        if weight > 0:
            print(f" + Từ khóa '{feature}' tăng xác suất (+{weight:.4f})")
        else:
            print(f" - Từ khóa '{feature}' giảm xác suất ({weight:.4f})")
            
    # Lưu ra file HTML để xem bằng trình duyệt
    output_html = os.path.join(BASE_DIR, "lime_explanation.html")
    exp.save_to_file(output_html)
    
    # LƯU THÊM DƯỚI DẠNG ẢNH PNG ĐỂ CHÈN VÀO WORD
    import matplotlib.pyplot as plt
    fig = exp.as_pyplot_figure(label=top_class_idx)
    output_png = os.path.join(BASE_DIR, "lime_explanation.png")
    fig.savefig(output_png, bbox_inches='tight', dpi=300)
    
    print(f"\n[Thành công] Đã xuất báo cáo trực quan XAI ra file HTML: {output_html}")
    print(f"[Thành công] Đã xuất ẢNH XAI ra file PNG: {output_png}")
    print("Bạn có thể copy thẳng file .png này dán vào báo cáo Word!")

if __name__ == "__main__":
    main()
