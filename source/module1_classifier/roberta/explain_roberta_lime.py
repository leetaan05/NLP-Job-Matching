import sys
sys.stdout.reconfigure(encoding='utf-8')
import os
from lime.lime_text import LimeTextExplainer
import numpy as np
import json

try:
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
except ImportError:
    print("LỖI: Bạn chưa cài đặt thư viện transformers và torch trên máy cá nhân.")
    print("Do RoBERTa rất nặng, nếu máy bạn không có GPU, hãy chạy script này trên Google Colab!")
    print("Lệnh cài đặt nếu bạn muốn chạy local: pip install torch transformers")
    sys.exit(1)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# Đường dẫn tới thư mục chứa RoBERTa đã fine-tune
MODEL_PATH = os.path.join(BASE_DIR, '..', '..', 'model_roberta')

def main():
    if not os.path.exists(MODEL_PATH):
        print(f"Lỗi: Không tìm thấy thư mục model tại: {MODEL_PATH}")
        sys.exit(1)

    print("Đang tải Tokenizer và mô hình RoBERTa (Sẽ mất chút thời gian)...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
    
    # Chuyển model sang chế độ evaluate
    model.eval()

    # Load file class_names (Lấy từ config.json của model)
    with open(os.path.join(MODEL_PATH, 'config.json'), 'r') as f:
        config = json.load(f)
    
    # Tạo dictionary id2label để map số sang tên ngành
    id2label = config.get("id2label", {})
    # Số lượng class
    num_classes = len(id2label)
    class_names = [id2label[str(i)] for i in range(num_classes)]
    
    print(f"Các nhãn ngành nghề: {class_names}")

    # 2. Định nghĩa hàm pipeline cho LIME
    # LIME yêu cầu trả về xác suất dạng mảng NumPy (N_samples, N_classes)
    def predict_proba(texts):
        # Hàm này sẽ chạy khi LIME gửi một đống câu bị xáo trộn vào
        inputs = tokenizer(texts, padding=True, truncation=True, max_length=128, return_tensors="pt")
        with torch.no_grad():
            outputs = model(**inputs)
            # Dùng softmax để chuyển đổi logits thành xác suất
            probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
        return probs.numpy()
    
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
    probs = predict_proba([sample_jd])[0]
    pred_idx = np.argmax(probs)
    print(f"\n[Dự đoán của RoBERTa]: {class_names[pred_idx]} (Xác suất: {probs[pred_idx]:.4f})")
    
    # 5. Sinh lời giải thích bằng LIME
    print("\nĐang chạy XAI (LIME) để RoBERTa tự giải thích...")
    exp = explainer.explain_instance(sample_jd, predict_proba, num_features=8, top_labels=1)
    
    # In ra terminal
    print("\n--- LÝ DO RoBERTa PHÂN LOẠI VÀO NGÀNH ĐÓ ---")
    top_class_idx = exp.available_labels()[0]
    print(f"Nhãn được giải thích: {class_names[top_class_idx]}")
    for feature, weight in exp.as_list(label=top_class_idx):
        if weight > 0:
            print(f" + Từ khóa/Cụm từ '{feature}' tăng xác suất (+{weight:.4f})")
        else:
            print(f" - Từ khóa/Cụm từ '{feature}' giảm xác suất ({weight:.4f})")
            
    # Lưu ra file HTML để xem bằng trình duyệt
    output_html = os.path.join(BASE_DIR, "roberta_lime_explanation.html")
    exp.save_to_file(output_html)
    
    # LƯU THÊM DƯỚI DẠNG ẢNH PNG ĐỂ CHÈN VÀO WORD
    import matplotlib.pyplot as plt
    fig = exp.as_pyplot_figure(label=top_class_idx)
    output_png = os.path.join(BASE_DIR, "roberta_lime_explanation.png")
    fig.savefig(output_png, bbox_inches='tight', dpi=300)
    
    print(f"\n[Thành công] Đã xuất báo cáo trực quan XAI ra file HTML: {output_html}")
    print(f"[Thành công] Đã xuất ẢNH XAI ra file PNG: {output_png}")
    print("Hãy mở file PNG này hoặc dán thẳng vào báo cáo Word!")

if __name__ == "__main__":
    main()
