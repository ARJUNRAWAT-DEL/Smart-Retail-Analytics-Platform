"""
Data cleaning and validation utilities for Smart Retail Analytics Platform
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Any, Optional, Tuple
import re
from datetime import datetime, timedelta

from ..utils.logger import get_logger, LoggerMixin, log_execution
from ..utils.config_loader import get_config
from ..utils.database import get_database_manager

logger = get_logger(__name__)


class DataCleaner(LoggerMixin):
    """Comprehensive data cleaning utilities"""
    
    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize data cleaner
        
        Args:
            config: Configuration dictionary
        """
        self.config = config or get_config('etl', {})
        self.quality_thresholds = self.config.get('quality_thresholds', {})
        self.db_manager = get_database_manager()
        
        # Regex patterns for validation
        self.email_pattern = re.compile(r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$')
        self.phone_pattern = re.compile(r'^[\+]?[1-9]?[\d\s\-\(\)]{7,15}$')
        
        self.logger.info("Data cleaner initialized")
    
    @log_execution
    def clean_sales_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Clean sales transaction data
        
        Args:
            df: Sales DataFrame
            
        Returns:
            Cleaned DataFrame
        """
        original_count = len(df)
        self.logger.info(f"Cleaning sales data: {original_count} records")
        
        # Make a copy to avoid modifying original
        df_clean = df.copy()
        
        # 1. Remove duplicates
        df_clean = df_clean.drop_duplicates()
        
        # 2. Clean transaction dates
        if 'transaction_date' in df_clean.columns:
            df_clean['transaction_date'] = pd.to_datetime(df_clean['transaction_date'], errors='coerce')
            # Remove future dates
            df_clean = df_clean[df_clean['transaction_date'] <= datetime.now()]
            # Remove very old dates (more than 5 years)
            cutoff_date = datetime.now() - timedelta(days=365*5)
            df_clean = df_clean[df_clean['transaction_date'] >= cutoff_date]
        
        # 3. Clean numeric fields
        numeric_fields = ['quantity', 'unit_price', 'total_amount', 'discount_amount', 'tax_amount']
        for field in numeric_fields:
            if field in df_clean.columns:
                df_clean[field] = pd.to_numeric(df_clean[field], errors='coerce')
                # Remove negative quantities and prices
                if field in ['quantity', 'unit_price', 'total_amount']:
                    df_clean = df_clean[df_clean[field] > 0]
        
        # 4. Validate business logic
        if all(col in df_clean.columns for col in ['quantity', 'unit_price', 'total_amount']):
            # Check if total_amount = quantity * unit_price (within 1% tolerance)
            calculated_total = df_clean['quantity'] * df_clean['unit_price']
            tolerance = 0.01
            valid_totals = abs(df_clean['total_amount'] - calculated_total) <= (calculated_total * tolerance)
            df_clean = df_clean[valid_totals]
        
        # 5. Clean IDs
        id_fields = ['transaction_id', 'customer_id', 'product_id', 'store_id', 'employee_id']
        for field in id_fields:
            if field in df_clean.columns:
                df_clean[field] = df_clean[field].astype(str).str.strip()
                df_clean = df_clean[df_clean[field] != '']
        
        # 6. Validate payment methods
        if 'payment_method' in df_clean.columns:
            valid_methods = ['Credit Card', 'Debit Card', 'Cash', 'Digital Wallet', 'Check', 'Gift Card']
            df_clean['payment_method'] = df_clean['payment_method'].str.title()
            df_clean = df_clean[df_clean['payment_method'].isin(valid_methods)]
        
        # 7. Clean channel information
        if 'channel' in df_clean.columns:
            valid_channels = ['Online', 'In-Store', 'Mobile App', 'Phone', 'Catalog']
            df_clean['channel'] = df_clean['channel'].str.title()
            df_clean = df_clean[df_clean['channel'].isin(valid_channels)]
        
        cleaned_count = len(df_clean)
        self.logger.info(f"Sales data cleaned: {original_count} → {cleaned_count} records ({cleaned_count/original_count:.1%} retained)")
        
        return df_clean
    
    @log_execution
    def clean_customer_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Clean customer data
        
        Args:
            df: Customer DataFrame
            
        Returns:
            Cleaned DataFrame
        """
        original_count = len(df)
        self.logger.info(f"Cleaning customer data: {original_count} records")
        
        df_clean = df.copy()
        
        # 1. Remove duplicates by customer_id
        df_clean = df_clean.drop_duplicates(subset=['customer_id'])
        
        # 2. Clean names
        name_fields = ['first_name', 'last_name']
        for field in name_fields:
            if field in df_clean.columns:
                df_clean[field] = df_clean[field].str.strip().str.title()
                # Remove records with empty names
                df_clean = df_clean[df_clean[field].notna() & (df_clean[field] != '')]
        
        # 3. Clean and validate email addresses
        if 'email' in df_clean.columns:
            df_clean['email'] = df_clean['email'].str.lower().str.strip()
            # Validate email format
            valid_emails = df_clean['email'].str.match(self.email_pattern, na=False)
            df_clean = df_clean[valid_emails]
            # Remove duplicate emails
            df_clean = df_clean.drop_duplicates(subset=['email'])
        
        # 4. Clean phone numbers
        if 'phone' in df_clean.columns:
            # Remove non-numeric characters except + - ( ) space
            df_clean['phone'] = df_clean['phone'].str.replace(r'[^\d+\-\(\)\s]', '', regex=True)
            df_clean['phone'] = df_clean['phone'].str.strip()
            # Validate phone format
            valid_phones = df_clean['phone'].str.match(self.phone_pattern, na=False)
            df_clean.loc[~valid_phones, 'phone'] = None
        
        # 5. Clean dates
        if 'date_of_birth' in df_clean.columns:
            df_clean['date_of_birth'] = pd.to_datetime(df_clean['date_of_birth'], errors='coerce')
            # Remove unrealistic birth dates
            min_date = datetime.now() - timedelta(days=365*120)  # 120 years old max
            max_date = datetime.now() - timedelta(days=365*13)   # 13 years old min
            df_clean = df_clean[
                (df_clean['date_of_birth'].isna()) |
                ((df_clean['date_of_birth'] >= min_date) & (df_clean['date_of_birth'] <= max_date))
            ]
        
        if 'registration_date' in df_clean.columns:
            df_clean['registration_date'] = pd.to_datetime(df_clean['registration_date'], errors='coerce')
            # Registration date should not be in the future
            df_clean = df_clean[
                (df_clean['registration_date'].isna()) |
                (df_clean['registration_date'] <= datetime.now())
            ]
        
        # 6. Clean gender
        if 'gender' in df_clean.columns:
            gender_mapping = {
                'M': 'Male', 'Male': 'Male', 'MALE': 'Male', 'm': 'Male',
                'F': 'Female', 'Female': 'Female', 'FEMALE': 'Female', 'f': 'Female',
                'O': 'Other', 'Other': 'Other', 'OTHER': 'Other', 'o': 'Other'
            }
            df_clean['gender'] = df_clean['gender'].map(gender_mapping)
        
        # 7. Clean address fields
        address_fields = ['address', 'city', 'state', 'country']
        for field in address_fields:
            if field in df_clean.columns:
                df_clean[field] = df_clean[field].str.strip().str.title()
        
        # 8. Clean zip codes
        if 'zip_code' in df_clean.columns:
            df_clean['zip_code'] = df_clean['zip_code'].str.replace(r'[^\d\-]', '', regex=True)
        
        # 9. Validate customer segment
        if 'customer_segment' in df_clean.columns:
            valid_segments = ['VIP', 'Regular', 'Occasional', 'New', 'At-Risk']
            df_clean['customer_segment'] = df_clean['customer_segment'].str.title()
            df_clean.loc[~df_clean['customer_segment'].isin(valid_segments), 'customer_segment'] = 'Regular'
        
        # 10. Clean loyalty points
        if 'loyalty_points' in df_clean.columns:
            df_clean['loyalty_points'] = pd.to_numeric(df_clean['loyalty_points'], errors='coerce').fillna(0)
            df_clean['loyalty_points'] = df_clean['loyalty_points'].clip(lower=0)
        
        cleaned_count = len(df_clean)
        self.logger.info(f"Customer data cleaned: {original_count} → {cleaned_count} records ({cleaned_count/original_count:.1%} retained)")
        
        return df_clean
    
    @log_execution
    def clean_product_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Clean product data
        
        Args:
            df: Product DataFrame
            
        Returns:
            Cleaned DataFrame
        """
        original_count = len(df)
        self.logger.info(f"Cleaning product data: {original_count} records")
        
        df_clean = df.copy()
        
        # 1. Remove duplicates by product_id
        df_clean = df_clean.drop_duplicates(subset=['product_id'])
        
        # 2. Clean product names
        if 'product_name' in df_clean.columns:
            df_clean['product_name'] = df_clean['product_name'].str.strip()
            df_clean = df_clean[df_clean['product_name'].notna() & (df_clean['product_name'] != '')]
        
        # 3. Clean categories
        category_fields = ['category', 'subcategory', 'brand']
        for field in category_fields:
            if field in df_clean.columns:
                df_clean[field] = df_clean[field].str.strip().str.title()
        
        # 4. Clean and validate prices
        price_fields = ['price', 'cost']
        for field in price_fields:
            if field in df_clean.columns:
                df_clean[field] = pd.to_numeric(df_clean[field], errors='coerce')
                # Remove negative or zero prices
                df_clean = df_clean[df_clean[field] > 0]
        
        # 5. Validate cost vs price relationship
        if all(col in df_clean.columns for col in ['cost', 'price']):
            # Cost should be less than price (reasonable margin)
            df_clean = df_clean[df_clean['cost'] < df_clean['price']]
        
        # 6. Clean inventory fields
        inventory_fields = ['stock_quantity', 'reorder_level']
        for field in inventory_fields:
            if field in df_clean.columns:
                df_clean[field] = pd.to_numeric(df_clean[field], errors='coerce').fillna(0)
                df_clean[field] = df_clean[field].clip(lower=0)
        
        # 7. Clean dimensions and weight
        if 'weight' in df_clean.columns:
            df_clean['weight'] = pd.to_numeric(df_clean['weight'], errors='coerce')
            df_clean['weight'] = df_clean['weight'].clip(lower=0)
        
        if 'dimensions' in df_clean.columns:
            # Standardize dimension format (LxWxH)
            df_clean['dimensions'] = df_clean['dimensions'].str.replace(r'[^\dx.]', 'x', regex=True)
        
        # 8. Clean supplier IDs
        if 'supplier_id' in df_clean.columns:
            df_clean['supplier_id'] = df_clean['supplier_id'].astype(str).str.strip()
        
        # 9. Set default active status
        if 'is_active' in df_clean.columns:
            df_clean['is_active'] = df_clean['is_active'].fillna(True)
        
        cleaned_count = len(df_clean)
        self.logger.info(f"Product data cleaned: {original_count} → {cleaned_count} records ({cleaned_count/original_count:.1%} retained)")
        
        return df_clean
    
    @log_execution
    def detect_outliers(self, df: pd.DataFrame, columns: List[str], method: str = 'iqr') -> pd.DataFrame:
        """
        Detect outliers in numeric columns
        
        Args:
            df: Input DataFrame
            columns: Columns to check for outliers
            method: Outlier detection method ('iqr', 'zscore')
            
        Returns:
            DataFrame with outlier indicators
        """
        df_result = df.copy()
        
        for col in columns:
            if col not in df.columns or not pd.api.types.is_numeric_dtype(df[col]):
                continue
                
            if method == 'iqr':
                Q1 = df[col].quantile(0.25)
                Q3 = df[col].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                outliers = (df[col] < lower_bound) | (df[col] > upper_bound)
                
            elif method == 'zscore':
                z_scores = np.abs((df[col] - df[col].mean()) / df[col].std())
                outliers = z_scores > 3
            
            df_result[f'{col}_outlier'] = outliers
            
            outlier_count = outliers.sum()
            self.logger.info(f"Detected {outlier_count} outliers in {col} using {method} method")
        
        return df_result
    
    @log_execution
    def validate_data_quality(self, df: pd.DataFrame, table_name: str) -> Dict[str, Any]:
        """
        Validate data quality and generate report
        
        Args:
            df: DataFrame to validate
            table_name: Name of the table/dataset
            
        Returns:
            Data quality report
        """
        report = {
            'table_name': table_name,
            'total_records': len(df),
            'total_columns': len(df.columns),
            'validation_timestamp': datetime.now().isoformat()
        }
        
        # Missing data analysis
        missing_data = df.isnull().sum()
        missing_percentage = (missing_data / len(df) * 100).round(2)
        report['missing_data'] = {
            'columns_with_missing': missing_data[missing_data > 0].to_dict(),
            'missing_percentages': missing_percentage[missing_percentage > 0].to_dict()
        }
        
        # Duplicate analysis
        duplicate_count = df.duplicated().sum()
        report['duplicates'] = {
            'count': int(duplicate_count),
            'percentage': round(duplicate_count / len(df) * 100, 2)
        }
        
        # Data type analysis
        dtypes_info = {}
        for col in df.columns:
            dtype = str(df[col].dtype)
            unique_count = df[col].nunique()
            dtypes_info[col] = {
                'dtype': dtype,
                'unique_values': int(unique_count),
                'uniqueness_ratio': round(unique_count / len(df), 3)
            }
        report['data_types'] = dtypes_info
        
        # Quality score calculation
        missing_score = 1 - (missing_data.sum() / (len(df) * len(df.columns)))
        duplicate_score = 1 - (duplicate_count / len(df))
        
        overall_quality = (missing_score + duplicate_score) / 2
        report['quality_scores'] = {
            'missing_data_score': round(missing_score, 3),
            'duplicate_score': round(duplicate_score, 3),
            'overall_quality': round(overall_quality, 3)
        }
        
        # Quality thresholds check
        thresholds = self.quality_thresholds
        report['threshold_violations'] = []
        
        if missing_score < (1 - thresholds.get('missing_data_threshold', 0.1)):
            report['threshold_violations'].append('High missing data percentage')
        
        if duplicate_score < (1 - thresholds.get('duplicate_threshold', 0.05)):
            report['threshold_violations'].append('High duplicate percentage')
        
        self.logger.info(f"Data quality validation completed for {table_name}: {overall_quality:.1%} quality score")
        
        return report
    
    def apply_business_rules(self, df: pd.DataFrame, rules: Dict[str, Any]) -> pd.DataFrame:
        """
        Apply business rules to clean data
        
        Args:
            df: Input DataFrame
            rules: Business rules dictionary
            
        Returns:
            DataFrame with business rules applied
        """
        df_clean = df.copy()
        
        for rule_name, rule_config in rules.items():
            try:
                if rule_config['type'] == 'range_check':
                    column = rule_config['column']
                    min_val = rule_config.get('min_value')
                    max_val = rule_config.get('max_value')
                    
                    if min_val is not None:
                        df_clean = df_clean[df_clean[column] >= min_val]
                    if max_val is not None:
                        df_clean = df_clean[df_clean[column] <= max_val]
                
                elif rule_config['type'] == 'categorical_check':
                    column = rule_config['column']
                    valid_values = rule_config['valid_values']
                    df_clean = df_clean[df_clean[column].isin(valid_values)]
                
                elif rule_config['type'] == 'relationship_check':
                    # Custom business logic checks
                    condition = rule_config['condition']
                    df_clean = df_clean.query(condition)
                
                self.logger.info(f"Applied business rule: {rule_name}")
                
            except Exception as e:
                self.logger.error(f"Failed to apply business rule {rule_name}: {e}")
        
        return df_clean


if __name__ == "__main__":
    # Test data cleaning
    cleaner = DataCleaner()
    
    # Generate sample data
    from ..utils.sample_data_generator import SampleDataGenerator
    generator = SampleDataGenerator()
    
    # Test customer cleaning
    customers_df = generator.generate_customers_data(100)
    cleaned_customers = cleaner.clean_customer_data(customers_df)
    quality_report = cleaner.validate_data_quality(cleaned_customers, 'customers')
    
    print("Data cleaning test completed successfully!")
    print(f"Quality score: {quality_report['quality_scores']['overall_quality']}")
