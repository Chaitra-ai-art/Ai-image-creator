import sqlite3

DB_NAME = "database.db"


def get_connection():
    conn = sqlite3.connect(DB_NAME)
    conn.row_factory = sqlite3.Row
    return conn


def column_exists(conn, table_name, column_name):
    columns = conn.execute(f"PRAGMA table_info({table_name})").fetchall()
    return any(column["name"] == column_name for column in columns)


def init_db():
    conn = get_connection()

    conn.execute("""
    CREATE TABLE IF NOT EXISTS users (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        username TEXT UNIQUE NOT NULL,
        password TEXT NOT NULL
    )
    """)

    if not column_exists(conn, "users", "email"):
        conn.execute("ALTER TABLE users ADD COLUMN email TEXT")

    conn.execute("""
    CREATE TABLE IF NOT EXISTS history (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER NOT NULL
    )
    """)

    if not column_exists(conn, "history", "image_path"):
        conn.execute("ALTER TABLE history ADD COLUMN image_path TEXT")

    if not column_exists(conn, "history", "result_type"):
        conn.execute("ALTER TABLE history ADD COLUMN result_type TEXT")

    if not column_exists(conn, "history", "result_text"):
        conn.execute("ALTER TABLE history ADD COLUMN result_text TEXT")

    if not column_exists(conn, "history", "created_at"):
        conn.execute("ALTER TABLE history ADD COLUMN created_at TEXT")

    conn.commit()
    conn.close()


if __name__ == "__main__":
    init_db()
    print("Database fixed successfully.")