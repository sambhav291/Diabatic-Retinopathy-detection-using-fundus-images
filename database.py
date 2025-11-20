"""
SQLite Database Handler for Blindness Detection System
Replaces MySQL with SQLite for easier setup
"""
import sqlite3
import os

class Database:
    def __init__(self, db_path="blindness_detection.db"):
        """Initialize SQLite database connection"""
        self.db_path = db_path
        self.connection = None
        self.cursor = None
        self.connect()
        self.create_tables()
    
    def connect(self):
        """Create connection to SQLite database"""
        try:
            self.connection = sqlite3.connect(self.db_path)
            self.cursor = self.connection.cursor()
            print(f"✓ Connected to SQLite database: {self.db_path}")
        except sqlite3.Error as e:
            print(f"✗ Error connecting to database: {e}")
            raise
    
    def create_tables(self):
        """Create necessary tables if they don't exist"""
        try:
            # Create users table (equivalent to THEGREAT table)
            self.cursor.execute('''
                CREATE TABLE IF NOT EXISTS THEGREAT (
                    USERNAME TEXT PRIMARY KEY,
                    PASSWORD TEXT NOT NULL,
                    PREDICT TEXT
                )
            ''')
            self.connection.commit()
            print("✓ Database tables initialized")
        except sqlite3.Error as e:
            print(f"✗ Error creating tables: {e}")
            raise
    
    def execute(self, query, params=None):
        """Execute a query (for SELECT statements)"""
        try:
            if params:
                self.cursor.execute(query, params)
            else:
                self.cursor.execute(query)
            return self.cursor
        except sqlite3.Error as e:
            print(f"✗ Database error: {e}")
            print(f"Query: {query}")
            raise
    
    def fetchall(self):
        """Fetch all results from last query"""
        return self.cursor.fetchall()
    
    def commit(self):
        """Commit transaction"""
        self.connection.commit()
    
    def close(self):
        """Close database connection"""
        if self.connection:
            self.connection.close()
            print("✓ Database connection closed")
    
    def __enter__(self):
        """Context manager entry"""
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit"""
        self.close()


# Compatibility wrapper to work with existing blindness.py code
class SQLiteAdapter:
    """Adapter to make SQLite work with MySQL-style code"""
    
    def __init__(self, host="localhost", user="root", password="", database="blindness_db"):
        """Initialize SQLite adapter (ignores MySQL parameters)"""
        self.db = Database(f"{database}.db")
        self.cursor_obj = self.db.cursor
    
    def cursor(self):
        """Return cursor object"""
        return self.cursor_obj
    
    def commit(self):
        """Commit transaction"""
        self.db.commit()
    
    def close(self):
        """Close connection"""
        self.db.close()


# Export for compatibility
def connect(host="localhost", user="root", password="", database="blindness_db"):
    """
    SQLite connection wrapper that mimics MySQL connector interface
    Parameters (ignored for SQLite compatibility):
        host, user, password - kept for compatibility with MySQL code
        database - used as database filename
    """
    return SQLiteAdapter(host, user, password, database)
