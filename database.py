import sqlite3

conn = sqlite3.connect("customers.db")

cursor = conn.cursor()

cursor.execute("""
CREATE TABLE IF NOT EXISTS customers (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    annual_income REAL,
    spending_score REAL,
    cluster TEXT
)
""")

conn.commit()

print("Database created successfully")