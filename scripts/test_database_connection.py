"""
Test database connection with your specific credentials
"""

import psycopg2
import sys

def test_connection():
    """Test connection with your credentials"""
    
    print("🧪 Testing PostgreSQL Connection")
    print("=" * 40)
    
    # Your specific configuration
    config = {
        'host': 'localhost',
        'port': 5432,
        'user': 'postgres',        # Your PostgreSQL username
        'password': 'arjun',       # Your PostgreSQL password
        'database': 'postgres'     # Connect to default postgres database first
    }
    
    try:
        print("📡 Testing connection to PostgreSQL server...")
        conn = psycopg2.connect(**config)
        cursor = conn.cursor()
        
        # Test basic connection
        cursor.execute("SELECT version();")
        version = cursor.fetchone()[0]
        print(f"✅ PostgreSQL Version: {version}")
        
        # Check if smart_retail_db exists
        cursor.execute("SELECT 1 FROM pg_database WHERE datname = 'smart_retail_db';")
        db_exists = cursor.fetchone()
        
        if db_exists:
            print("✅ smart_retail_db database exists")
            
            # Connect to smart_retail_db and check schema
            cursor.close()
            conn.close()
            
            config['database'] = 'smart_retail_db'
            conn = psycopg2.connect(**config)
            cursor = conn.cursor()
            
            # Check if retail_analytics schema exists
            cursor.execute("SELECT 1 FROM information_schema.schemata WHERE schema_name = 'retail_analytics';")
            schema_exists = cursor.fetchone()
            
            if schema_exists:
                print("✅ retail_analytics schema exists")
                
                # List tables in the schema
                cursor.execute("""
                    SELECT table_name 
                    FROM information_schema.tables 
                    WHERE table_schema = 'retail_analytics'
                    ORDER BY table_name;
                """)
                tables = cursor.fetchall()
                
                if tables:
                    print(f"✅ Found {len(tables)} tables in retail_analytics schema:")
                    for table in tables:
                        print(f"   - {table[0]}")
                else:
                    print("⚠️ No tables found in retail_analytics schema")
            else:
                print("❌ retail_analytics schema does not exist")
        else:
            print("❌ smart_retail_db database does not exist")
        
        cursor.close()
        conn.close()
        
        print("\n" + "=" * 40)
        print("🎯 Connection Summary:")
        print(f"   User: {config['user']}")
        print(f"   Database: {config.get('database', 'postgres')}")
        print(f"   Schema: retail_analytics {'✅' if 'schema_exists' in locals() and schema_exists else '❌'}")
        
        return True
        
    except psycopg2.OperationalError as e:
        if "authentication failed" in str(e).lower():
            print("❌ Authentication failed!")
            print("💡 Check your username and password:")
            print(f"   Username: {config['user']}")
            print(f"   Password: {config['password']}")
            print("   Make sure these match your PostgreSQL setup")
        elif "database" in str(e).lower() and "does not exist" in str(e).lower():
            print("❌ Database connection failed!")
            print("💡 PostgreSQL might not be running or configured correctly")
        else:
            print(f"❌ Connection failed: {e}")
        return False
        
    except Exception as e:
        print(f"❌ Unexpected error: {e}")
        return False

def explain_concepts():
    """Explain the difference between user and schema"""
    
    print("\n📚 Understanding PostgreSQL Concepts:")
    print("=" * 40)
    print("""
    🔐 **Database User (postgres)**:
       - This is your LOGIN username for PostgreSQL
       - Like your Windows/computer username
       - Used for authentication (login)
       
    🗂️ **Database Name (smart_retail_db)**:
       - The actual database we create for this project
       - Like a separate folder/container for our data
       
    📁 **Schema (retail_analytics)**:
       - A namespace INSIDE the database
       - Groups related tables together
       - Like subfolders inside a folder
       - Default PostgreSQL schema is 'public'
       
    **Example Structure:**
    PostgreSQL Server
    ├── User: postgres (login with password: arjun)
    └── Database: smart_retail_db
        ├── Schema: public (default)
        ├── Schema: retail_analytics (our project)
        │   ├── Table: customers
        │   ├── Table: products
        │   └── Table: sales_transactions
        └── Schema: other_project (if you had other projects)
    
    This separation keeps our project data organized and separate!
    """)

if __name__ == "__main__":
    success = test_connection()
    explain_concepts()
    
    if success:
        print("\n🎉 Your database configuration looks good!")
        print("Next steps:")
        print("1. Run: python scripts/quick_database_setup.py")
        print("2. Then: streamlit run src/dashboard/streamlit_app.py")
    else:
        print("\n🔧 Troubleshooting needed:")
        print("1. Make sure PostgreSQL is running")
        print("2. Verify your password is 'arjun'")
        print("3. Check if PostgreSQL service is started")
        
    sys.exit(0 if success else 1)
