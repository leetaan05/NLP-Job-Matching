import os
import json
import requests
import sys

if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8')

# Cấu hình Ollama API
MODEL_NAME = "qwen2.5:1.5b"
OLLAMA_API_URL = "http://localhost:11434/api/generate"

def explain_ner_extraction(job_title, job_skill_set, job_description):
    """
    Sử dụng kỹ thuật XAI: Chain-of-Thought (Tư duy từng bước) 
    bằng cách ép LLM phải xuất ra trường "rationale" (Lý luận) trước khi xuất kết quả.
    """
    prompt = f"""Hệ thống: Bạn là một chuyên gia Kỹ sư Dữ liệu (Data Engineer) có khả năng tự giải thích hành vi của mình (Explainable AI). 

LUẬT BẮT BUỘC:
1. Bạn PHẢI TRẢ LỜI 100% BẰNG TIẾNG VIỆT trong phần giải thích (rationale).
2. Bạn phải tư duy và đưa ra lý do (rationale) rõ ràng trước khi trích xuất bất kỳ trường dữ liệu nào.
3. location: CHỈ ghi tên Thành phố / Tiểu bang.
4. experience: CHỈ ghi số năm kinh nghiệm.
5. salary: Ghi thật ngắn gọn.

Văn bản đầu vào:
- Chức danh: {job_title}
- Yêu cầu kỹ năng: {job_skill_set}
- Mô tả công việc:
{job_description}
"""

    # ĐÂY CHÍNH LÀ NƠI THỰC HIỆN XAI DÀNH CHO LLM:
    # Bổ sung trường "rationale" vào JSON Schema để ép mô hình phải "Giải thích"
    schema = {
        "type": "object",
        "properties": {
            "rationale": {
                "type": "string",
                "description": "GIẢI THÍCH (XAI): Trình bày chi tiết lý do tại sao bạn lại trích xuất ra mức lương, kỹ năng, và kinh nghiệm đó từ văn bản gốc. Dẫn chứng câu văn cụ thể."
            },
            "position": {
                "type": "string",
                "description": "Tên chức danh công việc."
            },
            "skill_set": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Các kỹ năng cứng."
            },
            "salary": {
                "type": "string",
                "description": "Mức lương bóc tách được."
            },
            "experience": {
                "type": "string",
                "description": "Số năm kinh nghiệm."
            },
            "location": {
                "type": "string",
                "description": "Địa điểm."
            }
        },
        "required": ["rationale", "position", "skill_set", "salary", "experience", "location"]
    }

    payload = {
        "model": MODEL_NAME,
        "prompt": prompt,
        "format": schema,
        "stream": False,
        "options": {
            "temperature": 0.1 # Để câu trả lời logic và có tính giải thích cao
        }
    }

    try:
        print("Đang gửi yêu cầu suy luận XAI tới Qwen (Ollama)...")
        response = requests.post(OLLAMA_API_URL, json=payload, timeout=120)
        response.raise_for_status()
        
        extracted_data = json.loads(response.json().get("response", "{}"))
        
        print("\n" + "="*60)
        print("💡 [GIẢI THÍCH CỦA MÔ HÌNH (XAI RATIONALE)] 💡")
        print("="*60)
        print(extracted_data.get("rationale", "Không có giải thích"))
        print("\n" + "-"*60)
        print("📦 [KẾT QUẢ TRÍCH XUẤT JSON]")
        print("-"*60)
        
        # In ra JSON loại bỏ trường rationale để thấy kết quả thuần
        result_only = {k: v for k, v in extracted_data.items() if k != 'rationale'}
        print(json.dumps(result_only, ensure_ascii=False, indent=4))

    except requests.exceptions.RequestException:
        print("LỖI: Không kết nối được với Ollama. Hãy đảm bảo Ollama đang chạy!")
    except Exception as e:
        print(f"LỖI: {str(e)}")

if __name__ == "__main__":
    # Dữ liệu giả lập 1 Job Description
    test_title = "Data Scientist"
    test_skills = "Python, Machine Learning, AWS"
    test_description = '''
    We are hiring a Data Scientist to join our team in Seattle, WA.
    The ideal candidate should have at least 3 years of experience in building ML models.
    You will work heavily with Python, TensorFlow, and AWS cloud services.
    The base salary for this position is $120,000 - $150,000 per year depending on experience.
    '''
    
    explain_ner_extraction(test_title, test_skills, test_description)
