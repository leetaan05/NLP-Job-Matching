import sqlite3
import os

def init_db():
    # Construct paths
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
    db_dir = os.path.join(base_dir, 'data')
    os.makedirs(db_dir, exist_ok=True)
    db_path = os.path.join(db_dir, 'job_matching.db')

    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    # Create Jobs table
    cursor.execute('''
    CREATE TABLE IF NOT EXISTS Jobs (
        job_id INTEGER PRIMARY KEY,
        job_title TEXT NOT NULL,
        category TEXT,
        salary TEXT,
        location TEXT,
        experience TEXT
    )
    ''')

    # Create Skills table (UNIQUE constraint ensures no duplicates)
    cursor.execute('''
    CREATE TABLE IF NOT EXISTS Skills (
        skill_id INTEGER PRIMARY KEY AUTOINCREMENT,
        skill_name TEXT UNIQUE NOT NULL
    )
    ''')

    # Create Job_Skills mapping table (Many-to-Many)
    cursor.execute('''
    CREATE TABLE IF NOT EXISTS Job_Skills (
        job_id INTEGER,
        skill_id INTEGER,
        PRIMARY KEY (job_id, skill_id),
        FOREIGN KEY (job_id) REFERENCES Jobs (job_id) ON DELETE CASCADE,
        FOREIGN KEY (skill_id) REFERENCES Skills (skill_id) ON DELETE CASCADE
    )
    ''')

    conn.commit()
    conn.close()
    print(f"Database initialized successfully at {db_path}")

if __name__ == '__main__':
    init_db()
