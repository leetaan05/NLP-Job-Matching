# To run this code you need to install the following dependencies:
# pip install pandas tqdm requests

import os
import json
import time
import threading
import requests
from concurrent.futures import ThreadPoolExecutor, as_completed
import pandas as pd
from tqdm import tqdm
import sys

if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')

# Configuration
INPUT_CSV = os.path.join("data", "all_job_post.csv")
OUTPUT_JSON = os.path.join("data", "processed_jobs.json")
# Using local Ollama model
MODEL_NAME = "qwen2.5:1.5b"
OLLAMA_API_URL = "http://localhost:11434/api/generate"
MAX_WORKERS = 5  # Ép GPU chạy 5 luồng cùng lúc để thử đẩy tốc độ lên mức tối đa
MAX_RETRIES = 3

# Thread safety lock for writing to output file
write_lock = threading.Lock()

def load_processed_jobs():
    """Loads already processed jobs from the JSON file to support resuming.
    Only successful jobs (with non-null extracted_data) are kept so failed ones are retried.
    """
    if os.path.exists(OUTPUT_JSON):
        try:
            with open(OUTPUT_JSON, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, list):
                    # Filter out failed jobs so they get re-processed on resume
                    successful_jobs = [job for job in data if isinstance(job, dict) and job.get("extracted_data") is not None]
                    return successful_jobs
        except Exception as e:
            print(f"Warning: Could not read existing {OUTPUT_JSON} ({e}). Starting fresh.")
    return []

def save_processed_jobs(jobs):
    """Saves the list of processed jobs to the JSON file safely."""
    with write_lock:
        # Save to a temporary file first, then rename to avoid corruption
        temp_file = OUTPUT_JSON + ".tmp"
        try:
            os.makedirs(os.path.dirname(OUTPUT_JSON), exist_ok=True)
            with open(temp_file, "w", encoding="utf-8") as f:
                json.dump(jobs, f, ensure_ascii=False, indent=4)
            os.replace(temp_file, OUTPUT_JSON)
        except Exception as e:
            print(f"Error saving to JSON file: {e}")
            if os.path.exists(temp_file):
                os.remove(temp_file)

def process_single_job(row):
    """Processes a single row from the CSV using the local Ollama API."""
    job_id = int(row.get("job_id")) if pd.notna(row.get("job_id")) else None
    category = str(row.get("category", ""))
    job_title = str(row.get("job_title", ""))
    job_description = str(row.get("job_description", ""))
    job_skill_set = str(row.get("job_skill_set", ""))

    prompt = f"""Hệ thống: Bạn là một công cụ bóc tách dữ liệu cực kỳ khắt khe. 

LUẬT BẮT BUỘC KHI TRẢ VỀ KẾT QUẢ (Nếu vi phạm sẽ bị phạt):
1. location: CHỈ ĐƯỢC PHÉP ghi tên Thành phố / Tiểu bang (Ví dụ: "New York, NY", "Remote", "Columbus, Ohio"). NẾU KHÔNG TÌM THẤY, ghi "Not specified". TUYỆT ĐỐI KHÔNG chép một câu văn dài vào đây.
2. experience: CHỈ ĐƯỢC PHÉP ghi số năm hoặc cụm từ cực ngắn (Ví dụ: "4 years", "Entry level"). TUYỆT ĐỐI KHÔNG copy đoạn mô tả công việc.
3. salary: Ghi thật ngắn gọn (Ví dụ: "$50K", "Negotiable").

Hãy bóc tách thông tin từ tin tuyển dụng dưới đây:

- Chức danh công việc: {job_title}
- Yêu cầu kỹ năng gợi ý: {job_skill_set}
- Chi tiết mô tả công việc:
{job_description}
"""

    schema = {
        "type": "object",
        "properties": {
            "position": {
                "type": "string",
                "description": "Tên vị trí hoặc chức danh công việc chính xác được tuyển dụng."
            },
            "skill_set": {
                "type": "array",
                "description": "Mảng danh sách chứa tất cả các từ khóa kỹ năng cứng, công nghệ hoặc công cụ yêu cầu trong bài đăng.",
                "items": {
                    "type": "string"
                }
            },
            "salary": {
                "type": "string",
                "description": "Mức lương bóc tách được. Rất ngắn gọn (ví dụ: '$85-105K', 'Thỏa thuận'). Tuyệt đối không chép lại cả câu."
            },
            "experience": {
                "type": "string",
                "description": "Số năm kinh nghiệm làm việc. Rất ngắn gọn dưới 10 từ (ví dụ: '4 years', 'Có kinh nghiệm'). Tuyệt đối không chép lại mô tả công việc."
            },
            "location": {
                "type": "string",
                "description": "Địa điểm làm việc. Rất ngắn gọn chỉ xuất tên thành phố/bang (ví dụ: 'DENVER, CO', 'Remote'). Tuyệt đối không chép lại đoạn văn."
            }
        },
        "required": ["position", "skill_set", "salary", "experience", "location"]
    }

    payload = {
        "model": MODEL_NAME,
        "prompt": prompt,
        "format": schema,
        "stream": False,
        "options": {
            "temperature": 0.0
        }
    }

    last_error_msg = ""
    attempt = 1
    while attempt <= MAX_RETRIES:
        try:
            response = requests.post(OLLAMA_API_URL, json=payload, timeout=180)
            response.raise_for_status()
            
            result_json = response.json()
            response_text = result_json.get("response", "")
            
            # Parse the extracted JSON response
            extracted_data = json.loads(response_text)
            
            return {
                "job_id": job_id,
                "category": category,
                "job_title": job_title,
                "extracted_data": extracted_data
            }
        except requests.exceptions.RequestException as e:
            last_error_msg = f"Ollama Connection Error: {str(e)}"
            print(f"\n[Lỗi kết nối Ollama] job_id {job_id} (Lần thử {attempt}/{MAX_RETRIES}): {last_error_msg}. Đang chạy Ollama chưa?")
            time.sleep(3.0)
        except json.JSONDecodeError as e:
            last_error_msg = f"JSONDecodeError: {str(e)}"
            print(f"\n[Lỗi dữ liệu JSON] job_id {job_id} (Lần thử {attempt}/{MAX_RETRIES}): {last_error_msg}.")
        except Exception as e:
            last_error_msg = f"Exception: {str(e)}"
            print(f"\n[Lỗi không xác định] job_id {job_id} (Lần thử {attempt}/{MAX_RETRIES}): {last_error_msg}.")
            
        attempt += 1
            
    return {
        "job_id": job_id,
        "category": category,
        "job_title": job_title,
        "extracted_data": None,
        "error": last_error_msg or "Failed to extract data after maximum retries"
    }

def main():
    # Check if Ollama is running
    try:
        requests.get("http://localhost:11434/", timeout=3)
    except requests.exceptions.RequestException:
        print("LỖI: Không thể kết nối tới Ollama. Hãy chắc chắn rằng ứng dụng Ollama đang chạy!")
        print("Mẹo: Mở phần mềm Ollama trên máy tính của bạn trước khi chạy script.")
        return

    # Check input file existence
    if not os.path.exists(INPUT_CSV):
        print(f"Error: Input file '{INPUT_CSV}' not found.")
        return

    # Load CSV data
    print(f"Reading data from {INPUT_CSV}...")
    df = pd.read_csv(INPUT_CSV)
    total_jobs = len(df)
    print(f"Loaded {total_jobs} job postings.")

    # Load already processed jobs for resume functionality
    processed_list = load_processed_jobs()
    processed_ids = {job["job_id"] for job in processed_list if "job_id" in job and job["job_id"] is not None}
    
    # Filter rows to only process those that are not yet successfully processed
    df_to_process = df[~df["job_id"].astype(int).isin(processed_ids)]
    remaining_jobs = len(df_to_process)
    
    if remaining_jobs == 0:
        print("All jobs have already been processed successfully!")
        return

    print(f"Already successfully processed: {len(processed_ids)} jobs. Remaining to process: {remaining_jobs} jobs.")
    
    # Convert df to dictionary records for processing
    records = df_to_process.to_dict(orient="records")

    print(f"Starting execution with Local Model={MODEL_NAME} via Ollama using {MAX_WORKERS} worker(s)...")
    
    # Save the cleaned successful list first to clear any old failed entries from JSON
    save_processed_jobs(processed_list)

    # Use ThreadPoolExecutor to run tasks concurrently
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        # Submit all tasks
        future_to_job = {
            executor.submit(process_single_job, row): row 
            for row in records
        }
        
        # Use tqdm progress bar to display completion progress
        for future in tqdm(as_completed(future_to_job), total=remaining_jobs, desc="Processing jobs"):
            row = future_to_job[future]
            try:
                result = future.result()
                # Append and save on every processed job
                processed_list.append(result)
                save_processed_jobs(processed_list)
            except Exception as exc:
                job_id = row.get("job_id")
                print(f"\nJob ID {job_id} generated an exception: {exc}")

    print(f"Processing completed! Output written to {OUTPUT_JSON}")

if __name__ == "__main__":
    main()
