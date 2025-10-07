"""Sample Data Generator for Smart Retail Analytics"""

import pandas as pd
import numpy as np
from faker import Faker
from datetime import datetime
import random
from typing import Dict, Optional
import logging

logger = logging.getLogger(__name__)


class SampleDataGenerator:
    """Generate synthetic retail data"""
    
    def __init__(self, seed: int = 42):
        self.fake = Faker()
        Faker.seed(seed)
        random.seed(seed)
        np.random.seed(seed)
        
    def generate_customer_data(self, n=100):
        """Generate sample customer data"""
        customers = []
        for i in range(n):
            customers.append({
                'customer_id': f"CUST_{i+1:06d}",
                'first_name': self.fake.first_name(),
                'last_name': self.fake.last_name(),
                'email': self.fake.email(),
                'phone': self.fake.phone_number()[:15],
                'age': self.fake.random_int(min=18, max=80),
                'city': self.fake.city(),
                'state': self.fake.state(),
                'created_at': datetime.now()
            })
        return pd.DataFrame(customers)
    
    def generate_product_data(self, n=50):
        """Generate sample product data"""
        products = []
        categories = ['Electronics', 'Clothing', 'Food', 'Home', 'Sports']
        for i in range(n):
            products.append({
                'product_id': f"PROD_{i+1:06d}",
                'product_name': f"Product {i+1}",
                'category': self.fake.random_element(elements=categories),
                'unit_price': round(self.fake.random.uniform(10, 500), 2),
                'created_at': datetime.now()
            })
        return pd.DataFrame(products)
    
    def generate_sales_data(self, n=500, customers_df=None, products_df=None):
        """Generate sample sales data"""
        sales = []
        customer_ids = customers_df['customer_id'].tolist() if customers_df is not None else [f"CUST_{i+1:06d}" for i in range(10)]
        product_ids = products_df['product_id'].tolist() if products_df is not None else [f"PROD_{i+1:06d}" for i in range(10)]
        
        for i in range(n):
            quantity = self.fake.random_int(min=1, max=5)
            unit_price = round(self.fake.random.uniform(10, 100), 2)
            sales.append({
                'transaction_id': f"TXN_{i+1:08d}",
                'customer_id': self.fake.random_element(elements=customer_ids),
                'product_id': self.fake.random_element(elements=product_ids),
                'quantity': quantity,
                'unit_price': unit_price,
                'total_amount': round(quantity * unit_price, 2),
                'transaction_date': self.fake.date_time_between(start_date='-1y', end_date='now'),
                'created_at': datetime.now()
            })
        return pd.DataFrame(sales)


def get_sample_customers(n=100):
    """Get sample customer data for fallback"""
    generator = SampleDataGenerator()
    return generator.generate_customer_data(n)


def get_sample_products(n=50):
    """Get sample product data for fallback"""
    generator = SampleDataGenerator()
    return generator.generate_product_data(n)


def get_sample_sales(n=500):
    """Get sample sales data for fallback"""
    generator = SampleDataGenerator()
    customers = get_sample_customers(100)
    products = get_sample_products(50)
    return generator.generate_sales_data(n, customers, products)
