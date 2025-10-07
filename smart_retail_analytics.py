"""
Smart Retail Analytics - Comprehensive Analysis Suite
Author: Arjun
Description: Complete retail analytics with data generation, anomaly detection, and churn prediction
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from faker import Faker
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Machine Learning imports
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

class SmartRetailAnalytics:
    def __init__(self):
        self.fake = Faker()
        self.data = None
        self.scaler = StandardScaler()
        
    def generate_retail_data(self, n_customers=1000, n_transactions=5000):
        """Generate comprehensive retail dataset"""
        print("🔄 Generating retail data...")
        
        # Generate customers
        customers = []
        for i in range(n_customers):
            customers.append({
                'customer_id': f'CUST_{i+1:04d}',
                'name': self.fake.name(),
                'email': self.fake.email(),
                'age': np.random.randint(18, 80),
                'gender': np.random.choice(['Male', 'Female']),
                'city': self.fake.city(),
                'registration_date': self.fake.date_between(start_date='-2y', end_date='today')
            })
        
        customer_df = pd.DataFrame(customers)
        
        # Generate transactions
        transactions = []
        product_categories = ['Electronics', 'Clothing', 'Books', 'Home', 'Sports', 'Beauty']
        
        for i in range(n_transactions):
            customer = np.random.choice(customers)
            transactions.append({
                'transaction_id': f'TXN_{i+1:06d}',
                'customer_id': customer['customer_id'],
                'timestamp': self.fake.date_time_between(start_date='-1y', end_date='now'),
                'product_category': np.random.choice(product_categories),
                'product_name': self.fake.word().capitalize() + ' ' + self.fake.word().capitalize(),
                'quantity': np.random.randint(1, 5),
                'unit_price': np.random.uniform(10, 500),
                'discount': np.random.uniform(0, 0.3),
                'payment_method': np.random.choice(['Credit Card', 'Debit Card', 'Cash', 'Online'])
            })
        
        transaction_df = pd.DataFrame(transactions)
        transaction_df['transaction_value'] = transaction_df['quantity'] * transaction_df['unit_price'] * (1 - transaction_df['discount'])
        
        # Merge data
        self.data = transaction_df.merge(customer_df, on='customer_id', how='left')
        
        # Add derived features
        self.data['account_age_days'] = (pd.Timestamp.now() - pd.to_datetime(self.data['registration_date'])).dt.days
        
        print(f"✅ Generated {len(self.data)} transactions for {n_customers} customers")
        return self.data
    
    def create_customer_features(self):
        """Create customer-level features for analysis"""
        if self.data is None:
            print("❌ No data available. Generate data first.")
            return None
        
        print("🔄 Creating customer features...")
        
        # Customer aggregations
        customer_agg = self.data.groupby('customer_id').agg({
            'transaction_value': ['sum', 'mean', 'count'],
            'quantity': ['sum', 'mean'],
            'timestamp': ['min', 'max'],
            'age': 'first',
            'account_age_days': 'first'
        }).round(2)
        
        # Flatten column names
        customer_agg.columns = ['_'.join(col).strip() for col in customer_agg.columns.values]
        customer_agg = customer_agg.reset_index()
        
        # Rename columns for clarity
        column_mapping = {
            'transaction_value_sum': 'customer_lifetime_value',
            'transaction_value_mean': 'avg_transaction_value',
            'transaction_value_count': 'total_transactions',
            'quantity_sum': 'total_quantity',
            'quantity_mean': 'avg_quantity_per_transaction',
            'timestamp_min': 'first_purchase_date',
            'timestamp_max': 'last_purchase_date',
            'age_first': 'age',
            'account_age_days_first': 'account_age_days'
        }
        
        customer_agg = customer_agg.rename(columns=column_mapping)
        
        # Calculate additional features
        customer_agg['days_since_last_purchase'] = (pd.Timestamp.now() - pd.to_datetime(customer_agg['last_purchase_date'])).dt.days
        customer_agg['days_to_first_purchase'] = (pd.to_datetime(customer_agg['first_purchase_date']) - pd.Timestamp.now() + timedelta(days=365)).dt.days
        customer_agg['purchase_frequency'] = customer_agg['total_transactions'] / (customer_agg['account_age_days'] + 1)
        
        print(f"✅ Created features for {len(customer_agg)} customers")
        return customer_agg
    
    def detect_transaction_anomalies(self):
        """Detect anomalous transactions using Isolation Forest"""
        if self.data is None:
            print("❌ No data available. Generate data first.")
            return None
        
        print("🔄 Detecting transaction anomalies...")
        
        try:
            # Prepare features for anomaly detection
            features = ['transaction_value', 'quantity', 'unit_price']
            
            # Check if required columns exist
            missing_cols = [col for col in features if col not in self.data.columns]
            if missing_cols:
                print(f"❌ Missing columns for anomaly detection: {missing_cols}")
                return None
            
            X = self.data[features].copy()
            
            # Handle missing values
            X = X.fillna(X.mean())
            
            # Scale features
            X_scaled = self.scaler.fit_transform(X)
            
            # Apply Isolation Forest
            iso_forest = IsolationForest(contamination=0.1, random_state=42)
            anomalies = iso_forest.fit_predict(X_scaled)
            
            # Add anomaly labels to data
            self.data['is_anomaly'] = anomalies
            self.data['anomaly_label'] = self.data['is_anomaly'].map({1: 'Normal', -1: 'Anomaly'})
            
            anomaly_count = (anomalies == -1).sum()
            print(f"✅ Detected {anomaly_count} anomalous transactions ({anomaly_count/len(self.data)*100:.2f}%)")
            
            return self.data[self.data['is_anomaly'] == -1]
            
        except Exception as e:
            print(f"❌ Anomaly detection failed: {e}")
            return None
    
    def predict_customer_churn(self):
        """Predict customer churn probability"""
        customer_features = self.create_customer_features()
        if customer_features is None:
            return None
        
        print("🔄 Predicting customer churn...")
        
        try:
            # Create churn label (customers who haven't purchased in 90+ days)
            customer_features['is_churned'] = (customer_features['days_since_last_purchase'] > 90).astype(int)
            
            # Select features for prediction
            feature_columns = [
                'avg_transaction_value', 'total_transactions', 'customer_lifetime_value',
                'avg_quantity_per_transaction', 'days_since_last_purchase', 
                'purchase_frequency', 'age', 'account_age_days'
            ]
            
            # Ensure all features exist
            for col in feature_columns:
                if col not in customer_features.columns:
                    print(f"⚠️ Missing feature: {col}, filling with default values")
                    customer_features[col] = 0
            
            X = customer_features[feature_columns].fillna(0)
            y = customer_features['is_churned']
            
            # Split data
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
            
            # Train model
            rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
            rf_model.fit(X_train, y_train)
            
            # Predictions
            y_pred = rf_model.predict(X_test)
            churn_prob = rf_model.predict_proba(X_test)[:, 1]
            
            # Add predictions to customer data
            customer_features.loc[X_test.index, 'churn_probability'] = churn_prob
            customer_features.loc[X_test.index, 'predicted_churn'] = y_pred
            
            # Print results
            print("✅ Churn Prediction Results:")
            print(classification_report(y_test, y_pred))
            
            # Feature importance
            feature_importance = pd.DataFrame({
                'feature': feature_columns,
                'importance': rf_model.feature_importances_
            }).sort_values('importance', ascending=False)
            
            print("\n📊 Feature Importance:")
            print(feature_importance)
            
            return customer_features
            
        except Exception as e:
            print(f"❌ Churn prediction failed: {e}")
            return None
    
    def generate_insights(self):
        """Generate business insights from the analysis"""
        if self.data is None:
            print("❌ No data available. Generate data first.")
            return
        
        print("\n" + "="*50)
        print("📊 SMART RETAIL ANALYTICS INSIGHTS")
        print("="*50)
        
        # Basic statistics
        total_revenue = self.data['transaction_value'].sum()
        avg_transaction = self.data['transaction_value'].mean()
        total_customers = self.data['customer_id'].nunique()
        
        print(f"💰 Total Revenue: ${total_revenue:,.2f}")
        print(f"📈 Average Transaction: ${avg_transaction:.2f}")
        print(f"👥 Total Customers: {total_customers:,}")
        
        # Top categories
        category_revenue = self.data.groupby('product_category')['transaction_value'].sum().sort_values(ascending=False)
        print(f"\n🏆 Top Product Categories:")
        for category, revenue in category_revenue.head(3).items():
            print(f"   {category}: ${revenue:,.2f}")
        
        # Anomaly insights
        if 'is_anomaly' in self.data.columns:
            anomaly_count = (self.data['is_anomaly'] == -1).sum()
            print(f"\n⚠️  Anomalous Transactions: {anomaly_count} ({anomaly_count/len(self.data)*100:.2f}%)")
        
        print("\n" + "="*50)
    
    def run_complete_analysis(self):
        """Run the complete analytics pipeline"""
        print("🚀 Starting Smart Retail Analytics Pipeline")
        print("-" * 50)
        
        # Step 1: Generate data
        self.generate_retail_data()
        
        # Step 2: Detect anomalies
        anomalies = self.detect_transaction_anomalies()
        
        # Step 3: Predict churn
        churn_data = self.predict_customer_churn()
        
        # Step 4: Generate insights
        self.generate_insights()
        
        return {
            'transaction_data': self.data,
            'anomalies': anomalies,
            'customer_analysis': churn_data
        }

# Main execution
if __name__ == "__main__":
    # Initialize analytics
    analytics = SmartRetailAnalytics()
    
    # Run complete analysis
    results = analytics.run_complete_analysis()
    
    print("\n✅ Analysis complete! Check the results above.")
