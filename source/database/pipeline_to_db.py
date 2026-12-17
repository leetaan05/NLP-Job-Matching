import sqlite3
import json
import os

def insert_data_to_db():
    # Construct paths
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
    json_path = os.path.join(base_dir, 'data', 'processed_jobs.json')
    db_path = os.path.join(base_dir, 'data', 'job_matching.db')

    if not os.path.exists(json_path):
        print(f"File not found: {json_path}")
        return
    if not os.path.exists(db_path):
        print(f"Database not found at {db_path}. Please run init_db.py first.")
        return

    # Read data from processed_jobs.json
    with open(json_path, 'r', encoding='utf-8') as f:
        jobs = json.load(f)

    # Connect to SQLite database
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    total_jobs = 0
    total_skills = 0

    for job in jobs:
        job_id = job.get('job_id')
        job_title = job.get('job_title', '')
        category = job.get('category', '')
        
        extracted_data = job.get('extracted_data') or {}
        # Note: We keep English values as requested
        salary = extracted_data.get('salary', '')
        location = extracted_data.get('location', '')
        experience = extracted_data.get('experience', '')
        skill_set = extracted_data.get('skill_set') or []

        # 1. Insert into Jobs table
        try:
            cursor.execute('''
                INSERT OR IGNORE INTO Jobs (job_id, job_title, category, salary, location, experience)
                VALUES (?, ?, ?, ?, ?, ?)
            ''', (job_id, job_title, category, salary, location, experience))
            total_jobs += 1
        except Exception as e:
            print(f"Error inserting job {job_id}: {e}")

        # 2. Extract and insert unique skills, then map to Job_Skills
        for skill in skill_set:
            skill = skill.strip()
            if not skill:
                continue
            
            # Insert into Skills table (UNIQUE constraint prevents duplicates)
            try:
                cursor.execute('''
                    INSERT OR IGNORE INTO Skills (skill_name)
                    VALUES (?)
                ''', (skill,))
            except Exception as e:
                print(f"Error inserting skill {skill}: {e}")
            
            # Retrieve the mapped skill_id
            cursor.execute('SELECT skill_id FROM Skills WHERE skill_name = ?', (skill,))
            result = cursor.fetchone()
            if result:
                skill_id = result[0]
                
                # Insert relationship into Job_Skills
                try:
                    cursor.execute('''
                        INSERT OR IGNORE INTO Job_Skills (job_id, skill_id)
                        VALUES (?, ?)
                    ''', (job_id, skill_id))
                    total_skills += 1
                except Exception as e:
                    pass # Ignore if relation already exists

    # Commit changes and close connection
    conn.commit()
    conn.close()
    
    print(f"Pipeline finished. Processed {total_jobs} jobs and mapped {total_skills} skill relations.")

if __name__ == '__main__':
    insert_data_to_db()
