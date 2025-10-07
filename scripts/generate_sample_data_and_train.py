"""
Generate sample data and train ML models for the dashboard
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

def generate_and_insert_sample_data():
    """Generate sample data and insert into database"""
    
    print("🔄 Generating sample data...")
    
    try:
        from src.utils.database import get_database_manager
        
        db_manager = get_database_manager()
        
        # Generate sample customers
        np.random.seed(42)
        n_customers = 500
        
        customers_data = []
        for i in range(n_customers):
            customers_data.append({
                'customer_id': f'CUST_{i+1:06d}',
                'first_name': f'Customer',
                'last_name': f'{i+1}',
                'email': f'customer{i+1}@email.com',
                'phone': f'555-0{i+100:03d}',
                'registration_date': datetime.now() - timedelta(days=np.random.randint(30, 730)),
                'customer_segment': np.random.choice(['VIP', 'Regular', 'Occasional', 'New'], p=[0.1, 0.4, 0.3, 0.2]),
                'loyalty_points': np.random.randint(0, 5000),
                'is_active': True
            })
        
        customers_df = pd.DataFrame(customers_data)
        print(f"📊 Generated {len(customers_df)} customers")
        
        # Generate sample products
        n_products = 50
        products_data = []
        categories = ['Electronics', 'Clothing', 'Home', 'Sports', 'Books']
        
        for i in range(n_products):
            category = np.random.choice(categories)
            products_data.append({
                'product_id': f'PROD_{i+1:06d}',
                'product_name': f'{category} Product {i+1}',
                'category': category,
                'price': round(np.random.uniform(10, 500), 2),
                'cost': round(np.random.uniform(5, 300), 2),
                'stock_quantity': np.random.randint(0, 1000),
                'is_active': True
            })
        
        products_df = pd.DataFrame(products_data)
        print(f"📦 Generated {len(products_df)} products")
        
        # Generate sample sales transactions
        n_transactions = 2000
        sales_data = []
        
        for i in range(n_transactions):
            customer_id = np.random.choice(customers_df['customer_id'])
            product_id = np.random.choice(products_df['product_id'])
            quantity = np.random.randint(1, 5)
            unit_price = products_df[products_df['product_id'] == product_id]['price'].iloc[0]
            total_amount = quantity * unit_price
            
            sales_data.append({
                'transaction_id': f'TXN_{i+1:08d}',
                'line_item_id': f'TXN_{i+1:08d}_L01',
                'customer_id': customer_id,
                'product_id': product_id,
                'transaction_date': datetime.now() - timedelta(days=np.random.randint(1, 365)),
                'quantity': quantity,
                'unit_price': unit_price,
                'total_amount': total_amount,
                'payment_method': np.random.choice(['Credit Card', 'Cash', 'Debit Card'])
            })
        
        sales_df = pd.DataFrame(sales_data)
        print(f"💳 Generated {len(sales_df)} sales transactions")
        
        # Insert data into database
        print("📥 Inserting data into database...")
        
        # Clear existing data first
        try:
            db_manager.execute_query("TRUNCATE TABLE retail_analytics.sales_transactions CASCADE")
            db_manager.execute_query("TRUNCATE TABLE retail_analytics.customers CASCADE") 
            db_manager.execute_query("TRUNCATE TABLE retail_analytics.products CASCADE")
            print("🗑️ Cleared existing data")
        except Exception as e:
            print(f"⚠️ Could not clear existing data: {e}")
        
        # Insert new data
        try:
            # Insert customers
            customers_df.to_sql('customers', db_manager.engine, schema='retail_analytics', 
                              if_exists='append', index=False, method='multi')
            
            # Insert products  
            products_df.to_sql('products', db_manager.engine, schema='retail_analytics',
                             if_exists='append', index=False, method='multi')
            
            # Insert sales
            sales_df.to_sql('sales_transactions', db_manager.engine, schema='retail_analytics',
                           if_exists='append', index=False, method='multi')
            
            print("✅ Sample data inserted successfully!")
            return True
            
        except Exception as e:
            print(f"❌ Failed to insert data: {e}")
            return False
        
    except Exception as e:
        print(f"❌ Failed to generate sample data: {e}")
        return False

def train_customer_segmentation():
    """Train customer segmentation model"""
    
    print("\n🤖 Training Customer Segmentation Model...")
    
    try:
        from src.ml.customer_segmentation import CustomerSegmentation
        
        segmentation = CustomerSegmentation()
        results = segmentation.fit_predict()
        
        print(f"✅ Customer segmentation completed!")
        print(f"   👥 Customers segmented: {results['n_customers_segmented']}")
        print(f"   🎯 Segments created: {results['training_results']['n_clusters']}")
        
        return True
        
    except Exception as e:
        print(f"❌ Customer segmentation failed: {e}")
        return False

def train_demand_forecasting():
    """Train demand forecasting model"""
    
    print("\n📈 Training Demand Forecasting Model...")
    
    try:
        from src.ml.demand_forecasting import DemandForecaster
        from src.utils.database import get_database_manager
        
        db_manager = get_database_manager()
        
        # Get a sample product
        products_query = "SELECT product_id FROM retail_analytics.products LIMIT 1"
        products_df = db_manager.execute_query(products_query)
        
        if products_df.empty:
            print("❌ No products found for training")
            return False
        
        sample_product = products_df.iloc[0]['product_id']
        
        forecaster = DemandForecaster()
        results = forecaster.train_models(sample_product)
        
        if results['success']:
            print(f"✅ Demand forecasting completed!")
            print(f"   📦 Product: {sample_product}")
            print(f"   🤖 Models trained: {len(results['models_trained'])}")
            return True
        else:
            print(f"❌ Demand forecasting failed: {results.get('training_errors', 'Unknown error')}")
            return False
        
    except Exception as e:
        print(f"❌ Demand forecasting failed: {e}")
        return False

def main():
    """Main function to setup everything"""
    
    print("🚀 ML Models Setup Script")
    print("=" * 50)
    
    # Step 1: Generate and insert sample data
    if not generate_and_insert_sample_data():
        print("❌ Failed to setup sample data")
        return False
    
    # Step 2: Train customer segmentation
    if not train_customer_segmentation():
        print("⚠️ Customer segmentation training failed")
    
    # Step 3: Train demand forecasting
    if not train_demand_forecasting():
        print("⚠️ Demand forecasting training failed")
    
    print("\n" + "=" * 50)
    print("🎉 Setup completed!")
    print("\n📝 Next steps:")
    print("1. Refresh your Streamlit dashboard")
    print("2. Navigate to 'ML Model Status' page")
    print("3. Models should now show as trained")
    
    return True

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
