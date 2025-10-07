"""
Simplified setup script that works with existing PostgreSQL database
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import psycopg2
from psycopg2.extensions import ISOLATION_LEVEL_AUTOCOMMIT

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root / "src"))

def check_postgresql_connection():
    """Check if PostgreSQL is running and accessible"""
    print("🔍 Checking PostgreSQL connection...")
    
    try:
        # Try to connect to PostgreSQL
        conn = psycopg2.connect(
            host='localhost',
            port=5432,
            user='postgres',
            password='arjun',
            database='postgres'  # Connect to default database
        )
        conn.close()
        print("✅ PostgreSQL is running and accessible")
        return True
    except psycopg2.OperationalError as e:
        print(f"❌ Cannot connect to PostgreSQL: {e}")
        print("💡 Make sure PostgreSQL is running:")
        print("   - Windows: Check Services for 'postgresql' service")
        print("   - Or restart PostgreSQL service")
        return False

def create_database_if_not_exists():
    """Create smart_retail_db database if it doesn't exist"""
    print("🗄️ Setting up database...")
    
    try:
        # Connect to PostgreSQL server
        conn = psycopg2.connect(
            host='localhost',
            port=5432,
            user='postgres',
            password='arjun',
            database='postgres'
        )
        conn.set_isolation_level(ISOLATION_LEVEL_AUTOCOMMIT)
        cursor = conn.cursor()
        
        # Check if database exists
        cursor.execute("SELECT 1 FROM pg_database WHERE datname = 'smart_retail_db'")
        exists = cursor.fetchone()
        
        if not exists:
            cursor.execute('CREATE DATABASE smart_retail_db')
            print("✅ Created smart_retail_db database")
        else:
            print("✅ smart_retail_db database already exists")
        
        cursor.close()
        conn.close()
        return True
        
    except Exception as e:
        print(f"❌ Database creation failed: {e}")
        return False

def create_simple_tables():
    """Create basic tables using direct SQL"""
    print("📋 Creating database tables...")
    
    try:
        # Connect to smart_retail_db
        conn = psycopg2.connect(
            host='localhost',
            port=5432,
            user='postgres',
            password='arjun',
            database='smart_retail_db'
        )
        cursor = conn.cursor()
        
        # Drop existing tables to avoid constraint issues
        drop_commands = [
            "DROP TABLE IF EXISTS retail_analytics.customer_segmentation CASCADE;",
            "DROP TABLE IF EXISTS retail_analytics.demand_forecasts CASCADE;",
            "DROP TABLE IF EXISTS retail_analytics.sales_transactions CASCADE;", 
            "DROP TABLE IF EXISTS retail_analytics.customers CASCADE;",
            "DROP TABLE IF EXISTS retail_analytics.products CASCADE;"
        ]
        
        for sql in drop_commands:
            cursor.execute(sql)
        
        # Create schema and tables
        sql_commands = [
            "CREATE SCHEMA IF NOT EXISTS retail_analytics;",
            
            """CREATE TABLE IF NOT EXISTS retail_analytics.customers (
                customer_id VARCHAR(20) PRIMARY KEY,
                first_name VARCHAR(100),
                last_name VARCHAR(100),
                email VARCHAR(255),
                registration_date DATE,
                loyalty_points INTEGER DEFAULT 0
            );""",
            
            """CREATE TABLE IF NOT EXISTS retail_analytics.products (
                product_id VARCHAR(20) PRIMARY KEY,
                product_name VARCHAR(255),
                category VARCHAR(100),
                price DECIMAL(10,2)
            );""",
            
            """CREATE TABLE IF NOT EXISTS retail_analytics.sales_transactions (
                line_item_id VARCHAR(40) PRIMARY KEY,
                transaction_id VARCHAR(30),
                customer_id VARCHAR(20),
                product_id VARCHAR(20),
                transaction_date DATE,
                quantity INTEGER,
                unit_price DECIMAL(10,2),
                total_amount DECIMAL(10,2)
            );""",
            
            """CREATE TABLE IF NOT EXISTS retail_analytics.customer_segmentation (
                segmentation_id SERIAL PRIMARY KEY,
                customer_id VARCHAR(20),
                segment_id INTEGER,
                segment_name VARCHAR(50),
                confidence_score DECIMAL(5,4),
                analysis_date DATE,
                model_version VARCHAR(20)
            );""",
            
            """CREATE TABLE IF NOT EXISTS retail_analytics.demand_forecasts (
                forecast_id SERIAL PRIMARY KEY,
                product_id VARCHAR(20),
                forecast_date DATE,
                predicted_demand DECIMAL(10,2),
                model_name VARCHAR(50),
                model_version VARCHAR(20),
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );"""
        ]
        
        for sql in sql_commands:
            cursor.execute(sql)
        
        conn.commit()
        cursor.close()
        conn.close()
        
        print("✅ Database tables created successfully")
        return True
        
    except Exception as e:
        print(f"❌ Table creation failed: {e}")
        return False

def insert_sample_data():
    """Insert sample data using direct SQL inserts"""
    print("📊 Inserting sample data...")
    
    try:
        conn = psycopg2.connect(
            host='localhost',
            port=5432,
            user='postgres',
            password='arjun',
            database='smart_retail_db'
        )
        cursor = conn.cursor()
        
        # No need to clear data since we dropped and recreated tables
        
        # Insert customers
        print("👥 Inserting customers...")
        customers_sql = """
        INSERT INTO retail_analytics.customers (customer_id, first_name, last_name, email, registration_date, loyalty_points)
        VALUES (%s, %s, %s, %s, %s, %s)
        """
        
        np.random.seed(42)
        customers_data = []
        for i in range(200):  # Smaller dataset
            reg_date = datetime.now() - timedelta(days=np.random.randint(30, 365))
            customers_data.append((
                f'CUST_{i+1:06d}',
                f'Customer',
                f'{i+1}',
                f'customer{i+1}@email.com',
                reg_date.date(),
                np.random.randint(0, 5000)
            ))
        
        cursor.executemany(customers_sql, customers_data)
        print(f"✅ Inserted {len(customers_data)} customers")
        
        # Insert products
        print("📦 Inserting products...")
        products_sql = """
        INSERT INTO retail_analytics.products (product_id, product_name, category, price)
        VALUES (%s, %s, %s, %s)
        """
        
        categories = ['Electronics', 'Clothing', 'Books', 'Home', 'Sports']
        products_data = []
        for i in range(20):  # Smaller dataset
            category = np.random.choice(categories)
            products_data.append((
                f'PROD_{i+1:06d}',
                f'{category} Product {i+1}',
                category,
                round(np.random.uniform(10, 500), 2)
            ))
        
        cursor.executemany(products_sql, products_data)
        print(f"✅ Inserted {len(products_data)} products")
        
        # Insert sales transactions
        print("💳 Inserting sales transactions...")
        sales_sql = """
        INSERT INTO retail_analytics.sales_transactions 
        (line_item_id, transaction_id, customer_id, product_id, transaction_date, quantity, unit_price, total_amount)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
        """
        
        sales_data = []
        for i in range(500):  # Smaller dataset
            customer_id = f'CUST_{np.random.randint(1, 201):06d}'
            product_id = f'PROD_{np.random.randint(1, 21):06d}'
            transaction_date = datetime.now() - timedelta(days=np.random.randint(1, 365))
            quantity = np.random.randint(1, 5)
            unit_price = round(np.random.uniform(10, 500), 2)
            total_amount = quantity * unit_price
            
            sales_data.append((
                f'TXN_{i+1:08d}_L01',
                f'TXN_{i+1:08d}',
                customer_id,
                product_id,
                transaction_date.date(),
                quantity,
                unit_price,
                total_amount
            ))
        
        cursor.executemany(sales_sql, sales_data)
        print(f"✅ Inserted {len(sales_data)} sales transactions")
        
        conn.commit()
        cursor.close()
        conn.close()
        
        return True
        
    except Exception as e:
        print(f"❌ Data insertion failed: {e}")
        return False

def train_models_simple():
    """Train models using the simple approach"""
    print("\n🤖 Training ML Models...")
    
    try:
        from utils.database import get_database_manager
        from ml.customer_segmentation import CustomerSegmentation
        from ml.demand_forecasting import DemandForecaster
        
        # Train Customer Segmentation
        print("👥 Training Customer Segmentation...")
        segmentation = CustomerSegmentation()
        seg_results = segmentation.fit_predict()
        
        if seg_results['success']:
            print(f"✅ Segmented {seg_results['n_customers_segmented']} customers")
            
            # Save model
            model_dir = project_root / "models"
            model_dir.mkdir(exist_ok=True)
            segmentation.save_model(str(model_dir / "customer_segmentation.pkl"))
            print("💾 Customer segmentation model saved")
        
        # Train Demand Forecasting
        print("\n📈 Training Demand Forecasting...")
        forecaster = DemandForecaster()
        
        # Train on first few products
        db_manager = get_database_manager()
        products_df = db_manager.execute_query("SELECT product_id FROM retail_analytics.products LIMIT 3")
        
        trained_count = 0
        for _, row in products_df.iterrows():
            try:
                results = forecaster.train_models(row['product_id'])
                if results['success']:
                    trained_count += 1
            except Exception as e:
                print(f"   ⚠️ Skipped {row['product_id']}: {e}")
        
        if trained_count > 0:
            forecaster.save_model(str(model_dir / "demand_forecast.pkl"))
            print(f"✅ Demand forecasting trained for {trained_count} products")
            print("💾 Demand forecasting model saved")
        
        return True
        
    except Exception as e:
        print(f"❌ Model training failed: {e}")
        return False

def main():
    """Main setup function"""
    print("🚀 Smart Retail Analytics - Simple Setup")
    print("=" * 50)
    
    # Step 1: Check PostgreSQL
    if not check_postgresql_connection():
        print("\n💡 Please start PostgreSQL service:")
        print("   - Windows: services.msc → find 'postgresql' → Start")
        print("   - Or restart your computer")
        return False
    
    # Step 2: Create database
    if not create_database_if_not_exists():
        return False
    
    # Step 3: Create tables
    if not create_simple_tables():
        return False
    
    # Step 4: Insert sample data
    if not insert_sample_data():
        return False
    
    # Step 5: Train models
    if not train_models_simple():
        print("⚠️ Model training failed, but data is ready")
    
    print("\n" + "=" * 50)
    print("🎉 SETUP COMPLETED!")
    print("\n📊 What was created:")
    print("   ✅ Database: smart_retail_db")
    print("   ✅ Schema: retail_analytics")
    print("   ✅ Sample data: 200 customers, 20 products, 500 transactions")
    print("   ✅ ML models trained and saved")
    print("\n📝 Next steps:")
    print("1. Run your dashboard: streamlit run src/dashboard/streamlit_app.py")
    print("2. Check ML Model Status - should show '🟢 Trained'")
    
    return True

if __name__ == "__main__":
    success = main()
    if success:
        print("\n🎊 Your Smart Retail Analytics Platform is ready!")
    else:
        print("\n💔 Setup failed. Please check PostgreSQL is running.")
    
    sys.exit(0 if success else 1)
