"""
Fix database connection issues for Smart Retail Analytics Platform
"""

import subprocess
import sys
import os

def install_missing_packages():
    """Install missing packages required for database connection"""
    
    print("🔧 Installing missing database packages...")
    
    packages = [
        "sqlalchemy",
        "psycopg2-binary", 
        "python-dotenv"
    ]
    
    for package in packages:
        try:
            __import__(package.replace("-", "_"))
            print(f"✅ {package} already installed")
        except ImportError:
            try:
                print(f"📦 Installing {package}...")
                subprocess.check_call([sys.executable, "-m", "pip", "install", package])
                print(f"✅ {package} installed successfully")
            except subprocess.CalledProcessError as e:
                print(f"❌ Failed to install {package}: {e}")
                return False
    
    return True

def test_database_connection():
    """Test the database connection"""
    
    print("\n🧪 Testing database connection...")
    
    try:
        import psycopg2
        
        # Test connection with your credentials
        conn = psycopg2.connect(
            host='localhost',
            port=5432,
            database='postgres',  # Connect to default database first
            user='postgres',
            password='arjun'
        )
        
        cursor = conn.cursor()
        cursor.execute("SELECT version();")
        version = cursor.fetchone()[0]
        print(f"✅ PostgreSQL connected: {version[:50]}...")
        
        # Check if smart_retail_db exists
        cursor.execute("SELECT 1 FROM pg_database WHERE datname = 'smart_retail_db';")
        db_exists = cursor.fetchone()
        
        if not db_exists:
            print("📊 Creating smart_retail_db database...")
            cursor.execute('CREATE DATABASE smart_retail_db')
            print("✅ Database created successfully")
        else:
            print("✅ smart_retail_db database exists")
        
        cursor.close()
        conn.close()
        return True
        
    except ImportError as e:
        print(f"❌ Missing package: {e}")
        return False
    except psycopg2.OperationalError as e:
        print(f"❌ Database connection failed: {e}")
        print("💡 Make sure PostgreSQL is running and password is correct")
        return False
    except Exception as e:
        print(f"❌ Unexpected error: {e}")
        return False

def create_env_file():
    """Create .env file with correct database credentials"""
    
    env_content = """# Smart Retail Analytics - Database Configuration
DB_HOST=localhost
DB_PORT=5432
DB_NAME=smart_retail_db
DB_USER=postgres
DB_PASSWORD=arjun
DB_SCHEMA=retail_analytics

# Application Settings
APP_ENV=development
DEBUG=true
LOG_LEVEL=INFO
"""
    
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env_path = os.path.join(project_root, '.env')
    
    try:
        with open(env_path, 'w') as f:
            f.write(env_content)
        print(f"✅ Created .env file at: {env_path}")
        return True
    except Exception as e:
        print(f"❌ Failed to create .env file: {e}")
        return False

def main():
    """Main fix function"""
    
    print("🚀 Fixing Database Connection Issues")
    print("=" * 50)
    
    # Step 1: Install missing packages
    if not install_missing_packages():
        print("❌ Failed to install required packages")
        return False
    
    # Step 2: Create .env file
    if not create_env_file():
        print("❌ Failed to create environment configuration")
        return False
    
    # Step 3: Test database connection
    if not test_database_connection():
        print("❌ Database connection test failed")
        print("\n🔧 Manual steps to fix:")
        print("1. Make sure PostgreSQL is running")
        print("2. Verify your password is 'arjun'")
        print("3. Try connecting manually: psql -U postgres")
        return False
    
    print("\n" + "=" * 50)
    print("🎉 Database connection fixed!")
    print("\n📝 Next steps:")
    print("1. Restart your Streamlit dashboard:")
    print("   streamlit run src/dashboard/streamlit_app.py")
    print("2. The dashboard should now show 'Database Connected' ✅")
    
    return True

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
