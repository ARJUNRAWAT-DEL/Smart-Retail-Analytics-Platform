"""
Database setup script for Smart Retail Analytics Platform
"""

import subprocess
import sys
import os
from pathlib import Path
import psycopg2
from psycopg2.extensions import ISOLATION_LEVEL_AUTOCOMMIT

def check_postgresql():
    """Check if PostgreSQL is installed and running"""
    try:
        result = subprocess.run(['psql', '--version'], 
                              capture_output=True, text=True, timeout=10)
        if result.returncode == 0:
            print("✅ PostgreSQL is installed")
            return True
        else:
            print("❌ PostgreSQL not found")
            return False
    except Exception:
        print("❌ PostgreSQL not found or not in PATH")
        return False

def create_database():
    """Create the smart_retail_db database"""
    
    db_config = {
        'host': 'localhost',
        'port': 5432,
        'user': 'postgres',
        'password': 'arjun'  # Updated to your password
    }
    
    try:
        # Connect to PostgreSQL server (not to specific database)
        conn = psycopg2.connect(**db_config)
        conn.set_isolation_level(ISOLATION_LEVEL_AUTOCOMMIT)
        
        cursor = conn.cursor()
        
        # Check if database exists
        cursor.execute(
            "SELECT 1 FROM pg_catalog.pg_database WHERE datname = 'smart_retail_db'"
        )
        exists = cursor.fetchone()
        
        if not exists:
            # Create database
            cursor.execute('CREATE DATABASE smart_retail_db')
            print("✅ Database 'smart_retail_db' created successfully")
        else:
            print("✅ Database 'smart_retail_db' already exists")
        
        cursor.close()
        conn.close()
        return True
        
    except psycopg2.Error as e:
        print(f"❌ Database creation failed: {e}")
        print("💡 Make sure PostgreSQL is running and you have the correct credentials")
        return False

def create_schema():
    """Create database schema"""
    
    project_root = Path(__file__).parent.parent
    schema_file = project_root / "docs" / "database_schema.sql"
    
    if not schema_file.exists():
        print(f"⚠️ Schema file not found: {schema_file}")
        print("💡 Creating basic schema...")
        
        # Create basic schema
        basic_schema = """
        -- Basic schema for Smart Retail Analytics
        CREATE SCHEMA IF NOT EXISTS retail_analytics;
        SET search_path TO retail_analytics;
        
        -- Create basic tables
        CREATE TABLE IF NOT EXISTS customers (
            customer_id VARCHAR(20) PRIMARY KEY,
            first_name VARCHAR(100),
            last_name VARCHAR(100),
            email VARCHAR(255),
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        
        CREATE TABLE IF NOT EXISTS products (
            product_id VARCHAR(20) PRIMARY KEY,
            product_name VARCHAR(255),
            category VARCHAR(100),
            price DECIMAL(10,2),
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        
        CREATE TABLE IF NOT EXISTS sales_transactions (
            transaction_id VARCHAR(30),
            line_item_id VARCHAR(40) PRIMARY KEY,
            customer_id VARCHAR(20),
            product_id VARCHAR(20),
            transaction_date DATE,
            quantity INTEGER,
            unit_price DECIMAL(10,2),
            total_amount DECIMAL(10,2),
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        
        SELECT 'Basic schema created successfully!' as status;
        """
        
        try:
            conn = psycopg2.connect(
                host='localhost',
                port=5432,
                database='smart_retail_db',
                user='postgres',
                password='arjun'  # Updated to your password
            )
            
            cursor = conn.cursor()
            cursor.execute(basic_schema)
            conn.commit()
            
            cursor.close()
            conn.close()
            
            print("✅ Basic schema created successfully")
            return True
            
        except psycopg2.Error as e:
            print(f"❌ Schema creation failed: {e}")
            return False
    
    else:
        # Run the schema file
        try:
            cmd = [
                'psql',
                '-h', 'localhost',
                '-U', 'postgres',
                '-d', 'smart_retail_db',
                '-f', str(schema_file)
            ]
            
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
            
            if result.returncode == 0:
                print("✅ Database schema created successfully")
                return True
            else:
                print(f"❌ Schema creation failed: {result.stderr}")
                return False
                
        except Exception as e:
            print(f"❌ Schema creation failed: {e}")
            return False

def test_connection():
    """Test database connection"""
    
    try:
        conn = psycopg2.connect(
            host='localhost',
            port=5432,
            database='smart_retail_db',
            user='postgres',
            password='arjun'  # Updated to your password
        )
        
        cursor = conn.cursor()
        cursor.execute("SELECT current_database(), current_user;")
        result = cursor.fetchone()
        
        print(f"✅ Connected to database: {result[0]} as user: {result[1]}")
        
        cursor.close()
        conn.close()
        return True
        
    except psycopg2.Error as e:
        print(f"❌ Connection test failed: {e}")
        return False

def main():
    """Main setup function"""
    
    print("🚀 Smart Retail Analytics - Database Setup")
    print("=" * 50)
    
    # Step 1: Check PostgreSQL
    if not check_postgresql():
        print("\n💡 Please install PostgreSQL:")
        print("   - Windows: https://www.postgresql.org/download/windows/")
        print("   - macOS: brew install postgresql")
        print("   - Linux: sudo apt-get install postgresql")
        return False
    
    # Step 2: Create database
    if not create_database():
        return False
    
    # Step 3: Create schema
    if not create_schema():
        return False
    
    # Step 4: Test connection
    if not test_connection():
        return False
    
    print("\n" + "=" * 50)
    print("✅ Database setup completed successfully!")
    print("\n📝 Next steps:")
    print("1. Update your .env file with correct database credentials")
    print("2. Run the dashboard: streamlit run src/dashboard/streamlit_app.py")
    print("3. The dashboard should now connect to the database")
    
    return True

if __name__ == "__main__":
    try:
        # Install required package
        subprocess.check_call([sys.executable, "-m", "pip", "install", "psycopg2-binary", "python-dotenv"])
    except:
        print("⚠️ Could not install psycopg2-binary. Please install manually:")
        print("pip install psycopg2-binary python-dotenv")
    
    success = main()
    sys.exit(0 if success else 1)
