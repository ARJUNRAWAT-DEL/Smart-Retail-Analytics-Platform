"""
Complete setup script: Generate sample data and train ML models
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root / "src"))

from utils.database import get_database_manager
from utils.logger import get_logger
from ml.customer_segmentation import CustomerSegmentation
from ml.demand_forecasting import DemandForecaster

logger = get_logger(__name__)

def create_database_schema():
    """Create database schema if it doesn't exist"""
    print("🏗️ Creating database schema...")
    
    db_manager = get_database_manager()
    
    schema_sql = """
    -- Create retail_analytics schema
    CREATE SCHEMA IF NOT EXISTS retail_analytics;
    
    -- Create customers table
    CREATE TABLE IF NOT EXISTS retail_analytics.customers (
        customer_id VARCHAR(20) PRIMARY KEY,
        first_name VARCHAR(100) NOT NULL,
        last_name VARCHAR(100) NOT NULL,
        email VARCHAR(255),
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
    CREATE TABLE IF NOT EXISTS retail_analytics.products (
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
    CREATE TABLE IF NOT EXISTS retail_analytics.sales_transactions (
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
    CREATE TABLE IF NOT EXISTS retail_analytics.customer_segmentation (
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
    CREATE TABLE IF NOT EXISTS retail_analytics.demand_forecasts (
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
    CREATE INDEX IF NOT EXISTS idx_sales_transaction_date ON retail_analytics.sales_transactions(transaction_date);
    CREATE INDEX IF NOT EXISTS idx_sales_customer_id ON retail_analytics.sales_transactions(customer_id);
    CREATE INDEX IF NOT EXISTS idx_sales_product_id ON retail_analytics.sales_transactions(product_id);
    CREATE INDEX IF NOT EXISTS idx_customers_segment ON retail_analytics.customers(customer_segment);
    CREATE INDEX IF NOT EXISTS idx_products_category ON retail_analytics.products(category);
    """
    
    try:
        # Execute schema creation
        with db_manager.get_connection() as conn:
            conn.execute(schema_sql)
            conn.commit()
        print("✅ Database schema created successfully")
        return True
    except Exception as e:
        print(f"❌ Schema creation failed: {e}")
        print("💡 Make sure PostgreSQL is running and you have CREATE permissions")
        return False

def clear_existing_data():
    """Clear existing sample data"""
    print("🗑️ Clearing existing data...")
    
    db_manager = get_database_manager()
    
    try:
        # Clear in correct order due to foreign keys
        clear_queries = [
            "DELETE FROM retail_analytics.customer_segmentation",
            "DELETE FROM retail_analytics.demand_forecasts", 
            "DELETE FROM retail_analytics.sales_transactions",
            "DELETE FROM retail_analytics.customers",
            "DELETE FROM retail_analytics.products"
        ]
        
        with db_manager.get_connection() as conn:
            for query in clear_queries:
                try:
                    conn.execute(query)
                except Exception as e:
                    print(f"⚠️ Clear warning for {query}: {e}")
            conn.commit()
        
        print("✅ Existing data cleared")
        return True
    except Exception as e:
        print(f"⚠️ Clear data warning: {e}")
        return True  # Continue even if clear fails

def generate_sample_data():
    """Generate comprehensive sample data using direct SQL inserts"""
    print("📊 Generating sample data...")
    
    db_manager = get_database_manager()
    
    # Generate customers
    print("👥 Creating customers...")
    np.random.seed(42)
    n_customers = 500  # Reduced for faster processing
    
    customers_data = []
    for i in range(n_customers):
        reg_date = datetime.now() - timedelta(days=np.random.randint(30, 1095))
        customers_data.append({
            'customer_id': f'CUST_{i+1:06d}',
            'first_name': 'Customer',
            'last_name': f'{i+1}',
            'email': f'customer{i+1}@email.com',
            'phone': f'555-{i+1000:04d}',
            'date_of_birth': datetime.now() - timedelta(days=np.random.randint(6570, 25550)),
            'gender': np.random.choice(['Male', 'Female', 'Other']),
            'address': f'{i+1} Main Street',
            'city': np.random.choice(['New York', 'Los Angeles', 'Chicago', 'Houston', 'Phoenix']),
            'state': np.random.choice(['NY', 'CA', 'IL', 'TX', 'AZ']),
            'zip_code': f'{10000 + i:05d}',
            'country': 'USA',
            'registration_date': reg_date.date(),
            'customer_segment': np.random.choice(['New', 'Regular', 'VIP', 'At-Risk']),
            'preferred_contact': np.random.choice(['Email', 'Phone', 'SMS']),
            'loyalty_points': np.random.randint(0, 5000),
            'is_active': np.random.choice([True, False], p=[0.9, 0.1])
        })
    
    # Generate products
    print("📦 Creating products...")
    n_products = 50  # Reduced for faster processing
    categories = ['Electronics', 'Clothing', 'Books', 'Home', 'Sports']
    
    products_data = []
    for i in range(n_products):
        category = np.random.choice(categories)
        base_price = np.random.uniform(10, 500)
        products_data.append({
            'product_id': f'PROD_{i+1:06d}',
            'product_name': f'{category} Product {i+1}',
            'category': category,
            'subcategory': f'{category} Sub {np.random.randint(1, 5)}',
            'brand': f'Brand {chr(65 + i % 10)}',
            'description': f'Quality {category.lower()} product',
            'price': round(base_price, 2),
            'cost': round(base_price * 0.6, 2),
            'weight': round(np.random.uniform(0.1, 5.0), 2),
            'dimensions': f'{np.random.randint(10, 50)}x{np.random.randint(10, 50)}',
            'stock_quantity': np.random.randint(10, 1000),
            'reorder_level': np.random.randint(10, 100),
            'supplier_id': f'SUP_{np.random.randint(1, 10):03d}',
            'is_active': True
        })
    
    # Generate sales transactions
    print("💳 Creating sales transactions...")
    n_transactions = 2000  # Reduced for faster processing
    
    sales_data = []
    transaction_counter = 1
    
    for i in range(n_transactions):
        customer_id = f'CUST_{np.random.randint(1, n_customers+1):06d}'
        product_id = f'PROD_{np.random.randint(1, n_products+1):06d}'
        
        transaction_id = f'TXN_{transaction_counter:08d}'
        transaction_date = datetime.now() - timedelta(days=np.random.randint(1, 365))
        
        quantity = np.random.randint(1, 5)
        unit_price = round(np.random.uniform(10, 500), 2)
        total_amount = quantity * unit_price
        
        sales_data.append({
            'transaction_id': transaction_id,
            'line_item_id': f'{transaction_id}_L01',
            'customer_id': customer_id,
            'product_id': product_id,
            'store_id': f'STORE_{np.random.randint(1, 5):03d}',
            'employee_id': f'EMP_{np.random.randint(1, 20):03d}',
            'transaction_date': transaction_date.date(),
            'transaction_time': f'{np.random.randint(9, 21):02d}:{np.random.randint(0, 59):02d}:00',
            'quantity': quantity,
            'unit_price': unit_price,
            'total_amount': total_amount,
            'discount_amount': round(total_amount * 0.1, 2),
            'tax_amount': round(total_amount * 0.08, 2),
            'payment_method': np.random.choice(['Credit Card', 'Cash', 'Debit Card']),
            'channel': np.random.choice(['In-Store', 'Online']),
            'promotion_id': None
        })
        
        transaction_counter += 1
    
    # Insert data using chunked approach
    print("📥 Inserting data into database...")
    
    try:
        with db_manager.get_connection() as conn:
            # Insert customers in chunks
            customers_df = pd.DataFrame(customers_data)
            chunk_size = 100
            
            for i in range(0, len(customers_df), chunk_size):
                chunk = customers_df[i:i+chunk_size]
                chunk.to_sql('customers', conn, schema='retail_analytics', 
                           if_exists='append', index=False, method='multi')
            print(f"✅ Inserted {len(customers_df)} customers")
            
            # Insert products in chunks
            products_df = pd.DataFrame(products_data)
            for i in range(0, len(products_df), chunk_size):
                chunk = products_df[i:i+chunk_size]
                chunk.to_sql('products', conn, schema='retail_analytics',
                           if_exists='append', index=False, method='multi')
            print(f"✅ Inserted {len(products_df)} products")
            
            # Insert sales in chunks
            sales_df = pd.DataFrame(sales_data)
            for i in range(0, len(sales_df), chunk_size):
                chunk = sales_df[i:i+chunk_size]
                chunk.to_sql('sales_transactions', conn, schema='retail_analytics',
                           if_exists='append', index=False, method='multi')
            print(f"✅ Inserted {len(sales_df)} sales transactions")
        
        return True
        
    except Exception as e:
        print(f"❌ Failed to insert data: {e}")
        print(f"💡 Error details: {type(e).__name__}")
        return False

def train_models():
    """Train both ML models"""
    print("\n🤖 Training ML Models...")
    
    # Train Customer Segmentation
    print("👥 Training Customer Segmentation Model...")
    try:
        segmentation = CustomerSegmentation()
        results = segmentation.fit_predict()
        
        if results['success']:
            print(f"✅ Customer Segmentation: {results['n_customers_segmented']} customers segmented")
            print(f"   🎯 Segments: {results['training_results']['n_clusters']}")
            print(f"   📊 Silhouette Score: {results['training_results']['silhouette_score']:.3f}")
            
            # Ensure model directory exists
            model_dir = project_root / "models"
            model_dir.mkdir(exist_ok=True)
            
            # Save model
            model_path = model_dir / "customer_segmentation.pkl"
            segmentation.save_model(str(model_path))
            print(f"   💾 Model saved: {model_path}")
        else:
            print(f"❌ Customer Segmentation failed: {results.get('error')}")
            return False
            
    except Exception as e:
        print(f"❌ Customer Segmentation error: {e}")
        return False
    
    # Train Demand Forecasting
    print("\n📈 Training Demand Forecasting Model...")
    try:
        forecaster = DemandForecaster()
        
        # Get sample products
        db_manager = get_database_manager()
        products_query = "SELECT product_id FROM retail_analytics.products LIMIT 3"
        products_df = db_manager.execute_query(products_query)
        
        if products_df.empty:
            print("❌ No products found for training")
            return False
        
        trained_count = 0
        for _, row in products_df.iterrows():
            product_id = row['product_id']
            
            try:
                results = forecaster.train_models(product_id)
                
                if results['success']:
                    trained_count += 1
                    print(f"   ✅ Trained for product: {product_id}")
                
            except Exception as e:
                print(f"   ⚠️ Skipped {product_id}: {e}")
                continue
        
        if trained_count > 0:
            # Save the forecaster model
            model_dir = project_root / "models"
            model_dir.mkdir(exist_ok=True)
            
            model_path = model_dir / "demand_forecast.pkl"
            forecaster.save_model(str(model_path))
            print(f"✅ Demand Forecasting: Trained for {trained_count} products")
            print(f"   💾 Model saved: {model_path}")
        else:
            print("❌ No demand forecasting models trained")
            return False
            
    except Exception as e:
        print(f"❌ Demand Forecasting error: {e}")
        return False
    
    return True

def main():
    """Main setup function"""
    print("🚀 Smart Retail Analytics - Complete Setup")
    print("=" * 60)
    print(f"⏰ Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    try:
        # Step 1: Create database schema
        if not create_database_schema():
            print("❌ Failed to create database schema")
            return False
        
        # Step 2: Clear existing data
        clear_existing_data()
        
        # Step 3: Generate sample data
        if not generate_sample_data():
            print("❌ Failed to generate sample data")
            return False
        
        # Step 4: Train models
        if not train_models():
            print("❌ Failed to train models")
            return False
        
        print("\n" + "=" * 60)
        print("🎉 SETUP COMPLETED SUCCESSFULLY!")
        print("\n📊 Summary:")
        print("   ✅ Database schema created")
        print("   ✅ Sample data generated (customers, products, sales)")
        print("   ✅ Customer Segmentation model trained & saved")
        print("   ✅ Demand Forecasting model trained & saved")
        print("\n📝 Next steps:")
        print("1. Refresh your Streamlit dashboard")
        print("2. Navigate to 'ML Model Status' page")
        print("3. Both models should now show '🟢 Trained' status")
        print("4. Model artifacts should show '✅' status")
        
        return True
        
    except Exception as e:
        print(f"❌ Setup failed: {e}")
        print(f"💡 Error type: {type(e).__name__}")
        return False

if __name__ == "__main__":
    success = main()
    if success:
        print("\n🎊 Ready to use your Smart Retail Analytics Platform!")
    else:
        print("\n💔 Setup incomplete. Check errors above.")
    
    sys.exit(0 if success else 1)
