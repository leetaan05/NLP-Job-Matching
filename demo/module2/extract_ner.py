import requests
import json

OLLAMA_API_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "qwen2.5:3b" # Giống với model bạn cấu hình trong matcher.py

def extract_entities(text):
    """Trích xuất kỹ năng và kinh nghiệm từ text (CV hoặc Job Description)"""
    prompt = f"""Hệ thống: Bạn là một công cụ bóc tách dữ liệu.

Hãy bóc tách thông tin từ văn bản dưới đây:
{text}
"""
    schema = {
        "type": "object",
        "properties": {
            "skill_set": {
                "type": "array",
                "description": "Mảng danh sách chứa tất cả các từ khóa kỹ năng cứng, công nghệ hoặc công cụ.",
                "items": {"type": "string"}
            },
            "experience": {
                "type": "string",
                "description": "Số năm kinh nghiệm làm việc (Ví dụ: '4 years', 'Entry level')."
            }
        },
        "required": ["skill_set", "experience"]
    }
    payload = {
        "model": MODEL_NAME,
        "prompt": prompt,
        "format": schema,
        "stream": False,
        "options": {"temperature": 0.0}
    }
    
    try:
        response = requests.post(OLLAMA_API_URL, json=payload, timeout=30)
        response.raise_for_status()
        result_json = response.json()
        return json.loads(result_json.get("response", "{}"))
    except Exception as e:
        return {"error": str(e), "skill_set": [], "experience": ""}

def extract_entities_jd(text):
    """Trích xuất 5 trường thông tin từ Tin Tuyển Dụng (JD)"""
    prompt = f"""You are a precise Named Entity Recognition (NER) system. Extract structured data from job descriptions.

STRICT RULES:
- skill_set: Extract ONLY short technology/tool names (1-4 words max). Never copy full sentences.
- experience: Extract ONLY the years pattern like "2+ years", "5 years", "3-5 years". If not found, leave empty.
- salary: Extract the salary range as stated.
- location: Extract city/state only.

EXAMPLE (correct extraction):
Input: "Requirements: 3+ years experience with Python and FastAPI. Knowledge of PostgreSQL and Redis required. Strong communication skills. Salary: $90,000. Location: Austin, TX."
Output:
  position: "Backend Developer"
  skill_set: ["Python", "FastAPI", "PostgreSQL", "Redis", "Communication"]
  salary: "$90,000"
  experience: "3+ years"
  location: "Austin, TX"

WRONG (do NOT do this):
  skill_set: ["3+ years experience with Python and FastAPI", "Knowledge of PostgreSQL and Redis required"]

Now extract from this job description:
---
{text}
---"""
    schema = {
        "type": "object",
        "properties": {
            "position": {
                "type": "string",
                "description": "Job title only. Example: Senior Accountant, Backend Developer"
            },
            "skill_set": {
                "type": "array",
                "description": "Short technology keywords only. Example: Python, FastAPI, SQL, Docker. Do NOT copy full sentences.",
                "items": {"type": "string"}
            },
            "salary": {
                "type": "string",
                "description": "Salary range only. Example: $70,000 - $90,000. Leave empty string if not found."
            },
            "experience": {
                "type": "string",
                "description": "Years of experience ONLY. Must contain a number and 'year'. Example: 3+ years, 5 years. Leave empty string if not clearly stated. NEVER put location or salary here."
            },
            "location": {
                "type": "string",
                "description": "Work location only. Example: Chicago IL, Remote, New York. Leave empty string if not found."
            }
        },
        "required": ["position", "skill_set", "salary", "location"]
    }

    payload = {
        "model": MODEL_NAME,
        "prompt": prompt,
        "format": schema,
        "stream": False,
        "options": {
            "temperature": 0.0,
            "seed": 42
        }
    }

    try:
        response = requests.post(OLLAMA_API_URL, json=payload)
        response.raise_for_status()
        result_json = response.json()
        return json.loads(result_json.get("response", "{}"))
    except Exception as e:
        return {"error": str(e)}

if __name__ == "__main__":
    # Test thử
    test_cv = "I have 3 years of experience in Java, Spring Boot, and MySQL."
    # test_cv = "We are hiring a Python Backend Developer in New York. Salary is $100k - $120k. You must have 5 years of experience with Django, PostgreSQL, and AWS."
    print("Kết quả NER:", extract_entities(test_cv))
