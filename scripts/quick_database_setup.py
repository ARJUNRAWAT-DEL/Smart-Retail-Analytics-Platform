"""
Quick database setup script for existing PostgreSQL with password 'arjun'
"""

import psycopg2
from psycopg2.extensions import ISOLATION_LEVEL_AUTOCOMMIT
import sys

def setup_smart_retail_database():
    """Set up the smart retail database and schema"""
    
    print("🚀 Setting up Smart Retail Database...")
    print("=" * 50)
    
    # Database configuration
    db_config = {
        'host': 'localhost',
        'port': 5432,
        'user': 'postgres',
        'password': 'arjun'
    }
    
    try:
        # Step 1: Connect to PostgreSQL and create database if needed
        print("📡 Connecting to PostgreSQL...")
        conn = psycopg2.connect(**db_config)
        conn.set_isolation_level(ISOLATION_LEVEL_AUTOCOMMIT)
        cursor = conn.cursor()
        
        # Check if database exists
        cursor.execute("SELECT 1 FROM pg_catalog.pg_database WHERE datname = 'smart_retail_db'")
        exists = cursor.fetchone()
        
        if not exists:
            print("📊 Creating smart_retail_db database...")
            cursor.execute('CREATE DATABASE smart_retail_db')
            print("✅ Database created successfully!")
        else:
            print("✅ Database smart_retail_db already exists")
        
        cursor.close()
        conn.close()
        
        # Step 2: Connect to the smart_retail_db and create schema
        print("🏗️ Setting up database schema...")
        
        db_config['database'] = 'smart_retail_db'
        conn = psycopg2.connect(**db_config)
        cursor = conn.cursor()
        
        # Create schema and tables
        schema_sql = """
        -- Create retail_analytics schema
        CREATE SCHEMA IF NOT EXISTS retail_analytics;
        SET search_path TO retail_analytics;
        
        -- Create customers table
        CREATE TABLE IF NOT EXISTS customers (
            customer_id VARCHAR(20) PRIMARY KEY,
            first_name VARCHAR(100) NOT NULL,
            last_name VARCHAR(100) NOT NULL,
            email VARCHAR(255) UNIQUE,
            phone VARCHAR(20),
            date_of_birth DATE,
            gender VARCHAR(10),
            address TEXT,
            city VARCHAR(100),
            state VARCHAR(100),
            zip_code VARCHAR(20),
            country VARCHAR(100),
            registration_date DATE NOT NULL,
            customer_segment VARCHAR(20),
            preferred_contact VARCHAR(20),
            loyalty_points INTEGER DEFAULT 0,
            is_active BOOLEAN DEFAULT TRUE,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        
        -- Create products table
        CREATE TABLE IF NOT EXISTS products (
            product_id VARCHAR(20) PRIMARY KEY,
            product_name VARCHAR(255) NOT NULL,
            category VARCHAR(100) NOT NULL,
            subcategory VARCHAR(100),
            brand VARCHAR(100),
            description TEXT,
            price DECIMAL(10,2) NOT NULL,
            cost DECIMAL(10,2),
            weight DECIMAL(8,2),
            dimensions VARCHAR(50),
            stock_quantity INTEGER DEFAULT 0,
            reorder_level INTEGER DEFAULT 0,
            supplier_id VARCHAR(20),
            is_active BOOLEAN DEFAULT TRUE,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        
        -- Create sales transactions table
        CREATE TABLE IF NOT EXISTS sales_transactions (
            transaction_id VARCHAR(30) NOT NULL,
            line_item_id VARCHAR(40) PRIMARY KEY,
            customer_id VARCHAR(20),
            product_id VARCHAR(20) NOT NULL,
            store_id VARCHAR(20),
            employee_id VARCHAR(20),
            transaction_date DATE NOT NULL,
            transaction_time TIME,
            quantity INTEGER NOT NULL CHECK (quantity > 0),
            unit_price DECIMAL(10,2) NOT NULL,
            total_amount DECIMAL(10,2) NOT NULL,
            discount_amount DECIMAL(10,2) DEFAULT 0,
            tax_amount DECIMAL(10,2) DEFAULT 0,
            payment_method VARCHAR(50),
            channel VARCHAR(50),
            promotion_id VARCHAR(20),
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        
        -- Create customer segmentation results table
        CREATE TABLE IF NOT EXISTS customer_segmentation (
            segmentation_id SERIAL PRIMARY KEY,
            customer_id VARCHAR(20) NOT NULL,
            model_version VARCHAR(20) NOT NULL,
            segment_id INTEGER NOT NULL,
            segment_name VARCHAR(50),
            segment_characteristics JSONB,
            confidence_score DECIMAL(5,4),
            analysis_date DATE NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        
        -- Create demand forecasts table
        CREATE TABLE IF NOT EXISTS demand_forecasts (
            forecast_id SERIAL PRIMARY KEY,
            product_id VARCHAR(20) NOT NULL,
            store_id VARCHAR(20),
            forecast_date DATE NOT NULL,
            forecast_horizon_days INTEGER NOT NULL,
            predicted_demand DECIMAL(10,2),
            confidence_interval_lower DECIMAL(10,2),
            confidence_interval_upper DECIMAL(10,2),
            model_name VARCHAR(50) NOT NULL,
            model_version VARCHAR(20) NOT NULL,
            accuracy_score DECIMAL(5,4),
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        
        -- Create indexes for performance
        CREATE INDEX IF NOT EXISTS idx_sales_transaction_date ON sales_transactions(transaction_date);
        CREATE INDEX IF NOT EXISTS idx_sales_customer_id ON sales_transactions(customer_id);
        CREATE INDEX IF NOT EXISTS idx_sales_product_id ON sales_transactions(product_id);
        CREATE INDEX IF NOT EXISTS idx_customers_segment ON customers(customer_segment);
        CREATE INDEX IF NOT EXISTS idx_products_category ON products(category);
        
        SELECT 'Database schema created successfully!' as status;
        """
        
        cursor.execute(schema_sql)
        conn.commit()
        
        print("✅ Database schema created successfully!")
        
        # Step 3: Test the setup
        cursor.execute("SELECT current_database(), current_user, current_schema();")
        result = cursor.fetchone()
        
        print(f"📊 Connected to database: {result[0]}")
        print(f"👤 User: {result[1]}")
        print(f"🗂️ Schema: {result[2]}")
        
        # Check tables
        cursor.execute("""
            SELECT table_name 
            FROM information_schema.tables 
            WHERE table_schema = 'retail_analytics'
            ORDER BY table_name;
        """)
        
        tables = cursor.fetchall()
        print(f"📋 Tables created: {len(tables)}")
        for table in tables:
            print(f"   - {table[0]}")
        
        cursor.close()
        conn.close()
        
        print("\n" + "=" * 50)
        print("🎉 Database setup completed successfully!")
        print("\n📝 Next steps:")
        print("1. Run: streamlit run src/dashboard/streamlit_app.py")
        print("2. The dashboard should now connect to your database!")
        
        return True
        
    except psycopg2.Error as e:
        print(f"❌ Database setup failed: {e}")
        print("\n🔧 Troubleshooting:")
        print("1. Make sure PostgreSQL is running")
        print("2. Verify the password 'arjun' is correct")
        print("3. Check if you have create database permissions")
        return False
    
    except Exception as e:
        print(f"❌ Unexpected error: {e}")
        return False

if __name__ == "__main__":
    success = setup_smart_retail_database()
    sys.exit(0 if success else 1)
