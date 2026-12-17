import re
import numpy as np

# Taxonomy Dictionary chuẩn hóa kỹ năng
taxonomy_dict = {
    "lập trình python": "Python",
    "python": "Python",
    "ml": "Machine Learning",
    "machine learning": "Machine Learning",
    "ai": "Artificial Intelligence",
    "artificial intelligence": "Artificial Intelligence",
    "dl": "Deep Learning",
    "deep learning": "Deep Learning",
    "sql": "SQL",
    "mysql": "SQL",
    "postgresql": "SQL",
    "giao tiếp": "Communication",
    "communication skills": "Communication",
    "communication": "Communication",
    "làm việc nhóm": "Teamwork",
    "teamwork": "Teamwork",
    "giải quyết vấn đề": "Problem Solving",
    "problem solving": "Problem Solving"
}

def standardize_skills(skills_list):
    """Chuẩn hóa danh sách kỹ năng đầu vào (đưa về chuẩn tiếng Anh dạng Title Case)"""
    if not skills_list:
        return []
    standardized = []
    for skill in skills_list:
        # Chuyển về chữ thường để dễ so sánh
        s_lower = skill.lower().strip()
        # Ánh xạ theo từ điển nếu có, nếu không giữ nguyên nhưng chuẩn hóa format (Title Case)
        std_skill = taxonomy_dict.get(s_lower, skill.title())
        if std_skill not in standardized:
            standardized.append(std_skill)
    return standardized

def clean_salary(salary_str):
    """Trích xuất và làm sạch mức lương, format thành chuỗi hiển thị đẹp ($xx,xxx)."""
    if not salary_str or not isinstance(salary_str, str) or salary_str.strip() == "":
        return "Thỏa thuận (Negotiable)"
    
    # Xóa dấu phẩy để dễ tìm số
    s = salary_str.replace(',', '')
    numbers = re.findall(r'\d+\.?\d*', s)
    
    if not numbers:
        # Nếu không chứa số (vd: Negotiable, Competitive), giữ nguyên và viết hoa chữ đầu
        return salary_str.title() if len(salary_str) < 40 else "Thỏa thuận"
    
    numbers = [float(n) for n in numbers]
    # Quy chuẩn về lương năm (nếu số nhỏ hơn 1000 thì nhân 1000)
    numbers = [n * 1000 if n < 1000 else n for n in numbers]
    
    mean_salary = int(np.mean(numbers))
    # Format lại thành chuỗi tiền tệ (VD: $120,000)
    return f"${mean_salary:,.0f}"
