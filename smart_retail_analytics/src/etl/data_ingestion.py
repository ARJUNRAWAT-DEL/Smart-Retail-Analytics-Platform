"""
Data ingestion module for Smart Retail Analytics Platform
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Any, Union
import json
import os
from datetime import datetime

from ..utils.logger import get_logger, LoggerMixin, log_execution
from ..utils.config_loader import get_config, get_data_paths
from ..utils.database import get_database_manager, DataValidator

logger = get_logger(__name__)


class DataIngestion(LoggerMixin):
    """Handle data ingestion from various sources"""
    
    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize data ingestion
        
        Args:
            config: Configuration dictionary
        """
        self.config = config or get_config('data_sources', {})
        self.data_paths = get_data_paths()
        self.db_manager = get_database_manager()
        
        # Create directories
        self._create_directories()
        
        # Validation rules
        self.validation_rules = get_config('data_sources.validation', {})
        
        self.logger.info("Data ingestion initialized")
    
    def _create_directories(self):
        """Create necessary directories"""
        for path in self.data_paths.values():
            Path(path).mkdir(parents=True, exist_ok=True)
    
    @log_execution
    def ingest_csv_file(self, file_path: str, table_name: str, 
                       schema: str = 'retail_analytics') -> pd.DataFrame:
        """
        Ingest data from CSV file
        
        Args:
            file_path: Path to CSV file
            table_name: Target table name
            schema: Database schema
            
        Returns:
            Loaded DataFrame
        """
        try:
            # Load CSV
            df = pd.read_csv(file_path)
            self.logger.info(f"Loaded {len(df)} records from {file_path}")
            
            # Basic validation
            if df.empty:
                raise ValueError(f"CSV file {file_path} is empty")
            
            # Store raw data
            raw_file_path = Path(self.data_paths['raw']) / f"{table_name}_raw_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
            df.to_csv(raw_file_path, index=False)
            
            # Validate and insert to database
            self._validate_and_insert(df, table_name, schema)
            
            return df
            
        except Exception as e:
            self.logger.error(f"Failed to ingest CSV file {file_path}: {e}")
            raise
    
    @log_execution
    def ingest_sales_data(self, file_path: str) -> pd.DataFrame:
        """
        Ingest sales transaction data
        
        Args:
            file_path: Path to sales data file
            
        Returns:
            Sales DataFrame
        """
        df = pd.read_csv(file_path)
        
        # Validate required columns
        required_cols = self.validation_rules.get('sales_required_columns', [])
        if required_cols and not DataValidator.validate_dataframe_for_insert(df, required_cols):
            raise ValueError("Sales data validation failed")
        
        # Data type conversions
        if 'transaction_date' in df.columns:
            df['transaction_date'] = pd.to_datetime(df['transaction_date'])
        
        if 'quantity' in df.columns:
            df['quantity'] = pd.to_numeric(df['quantity'], errors='coerce')
        
        if 'price' in df.columns:
            df['price'] = pd.to_numeric(df['price'], errors='coerce')
        
        # Calculate derived fields
        if 'quantity' in df.columns and 'unit_price' in df.columns:
            df['total_amount'] = df['quantity'] * df['unit_price']
        
        # Insert to database
        self.db_manager.insert_dataframe(df, 'sales_transactions', schema='retail_analytics')
        
        self.logger.info(f"Ingested {len(df)} sales records")
        return df
    
    @log_execution
    def ingest_customer_data(self, file_path: str) -> pd.DataFrame:
        """
        Ingest customer data
        
        Args:
            file_path: Path to customer data file
            
        Returns:
            Customer DataFrame
        """
        df = pd.read_csv(file_path)
        
        # Validate required columns
        required_cols = self.validation_rules.get('customer_required_columns', [])
        if required_cols and not DataValidator.validate_dataframe_for_insert(df, required_cols):
            raise ValueError("Customer data validation failed")
        
        # Data cleaning and validation
        df = self._clean_customer_data(df)
        
        # Insert to database
        self.db_manager.insert_dataframe(df, 'customers', schema='retail_analytics', if_exists='replace')
        
        self.logger.info(f"Ingested {len(df)} customer records")
        return df
    
    @log_execution
    def ingest_product_data(self, file_path: str) -> pd.DataFrame:
        """
        Ingest product data
        
        Args:
            file_path: Path to product data file
            
        Returns:
            Product DataFrame
        """
        df = pd.read_csv(file_path)
        
        # Validate required columns
        required_cols = self.validation_rules.get('inventory_required_columns', [])
        if required_cols and not DataValidator.validate_dataframe_for_insert(df, required_cols):
            raise ValueError("Product data validation failed")
        
        # Data cleaning
        df = self._clean_product_data(df)
        
        # Insert to database
        self.db_manager.insert_dataframe(df, 'products', schema='retail_analytics', if_exists='replace')
        
        self.logger.info(f"Ingested {len(df)} product records")
        return df
    
    @log_execution
    def ingest_inventory_data(self, file_path: str) -> pd.DataFrame:
        """
        Ingest inventory movement data
        
        Args:
            file_path: Path to inventory data file
            
        Returns:
            Inventory DataFrame
        """
        df = pd.read_csv(file_path)
        
        # Data type conversions
        if 'movement_date' in df.columns:
            df['movement_date'] = pd.to_datetime(df['movement_date'])
        
        if 'quantity' in df.columns:
            df['quantity'] = pd.to_numeric(df['quantity'], errors='coerce')
        
        # Insert to database
        self.db_manager.insert_dataframe(df, 'inventory_movements', schema='retail_analytics')
        
        self.logger.info(f"Ingested {len(df)} inventory records")
        return df
    
    @log_execution
    def ingest_foot_traffic_data(self, file_path: str) -> pd.DataFrame:
        """
        Ingest foot traffic data
        
        Args:
            file_path: Path to foot traffic data file
            
        Returns:
            Traffic DataFrame
        """
        df = pd.read_csv(file_path)
        
        # Data type conversions
        if 'date' in df.columns:
            df['date'] = pd.to_datetime(df['date'])
        
        # Validate conversion rates
        if 'conversion_rate' in df.columns:
            df['conversion_rate'] = df['conversion_rate'].clip(0, 1)
        
        # Insert to database
        self.db_manager.insert_dataframe(df, 'foot_traffic', schema='retail_analytics')
        
        self.logger.info(f"Ingested {len(df)} foot traffic records")
        return df
    
    def _clean_customer_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Clean and validate customer data"""
        # Remove duplicates
        df = df.drop_duplicates(subset=['customer_id'])
        
        # Clean email addresses
        if 'email' in df.columns:
            df['email'] = df['email'].str.lower().str.strip()
            # Basic email validation
            email_pattern = r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$'
            df = df[df['email'].str.match(email_pattern, na=False)]
        
        # Clean phone numbers
        if 'phone' in df.columns:
            df['phone'] = df['phone'].str.replace(r'[^\d+\-\(\)\s]', '', regex=True)
        
        # Validate dates
        if 'date_of_birth' in df.columns:
            df['date_of_birth'] = pd.to_datetime(df['date_of_birth'], errors='coerce')
        
        if 'registration_date' in df.columns:
            df['registration_date'] = pd.to_datetime(df['registration_date'], errors='coerce')
        
        return df
    
    def _clean_product_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Clean and validate product data"""
        # Remove duplicates
        df = df.drop_duplicates(subset=['product_id'])
        
        # Clean prices
        if 'price' in df.columns:
            df['price'] = pd.to_numeric(df['price'], errors='coerce')
            df = df[df['price'] > 0]  # Remove negative or zero prices
        
        if 'cost' in df.columns:
            df['cost'] = pd.to_numeric(df['cost'], errors='coerce')
        
        # Clean stock quantities
        if 'stock_quantity' in df.columns:
            df['stock_quantity'] = pd.to_numeric(df['stock_quantity'], errors='coerce').fillna(0)
        
        return df
    
    def _validate_and_insert(self, df: pd.DataFrame, table_name: str, schema: str):
        """Validate data and insert to database"""
        try:
            # Check if table exists
            if self.db_manager.table_exists(table_name, schema):
                self.logger.info(f"Table {schema}.{table_name} exists, appending data")
                if_exists = 'append'
            else:
                self.logger.info(f"Creating new table {schema}.{table_name}")
                if_exists = 'replace'
            
            # Insert data
            self.db_manager.insert_dataframe(
                df, table_name, schema=schema, if_exists=if_exists
            )
            
        except Exception as e:
            self.logger.error(f"Failed to insert data to {schema}.{table_name}: {e}")
            raise
    
    @log_execution
    def ingest_json_data(self, file_path: str, table_name: str) -> pd.DataFrame:
        """
        Ingest data from JSON file
        
        Args:
            file_path: Path to JSON file
            table_name: Target table name
            
        Returns:
            DataFrame from JSON
        """
        try:
            with open(file_path, 'r') as f:
                data = json.load(f)
            
            # Convert to DataFrame
            if isinstance(data, list):
                df = pd.DataFrame(data)
            elif isinstance(data, dict):
                df = pd.json_normalize(data)
            else:
                raise ValueError("Unsupported JSON structure")
            
            self.logger.info(f"Loaded {len(df)} records from JSON file")
            
            # Insert to database
            self._validate_and_insert(df, table_name, 'retail_analytics')
            
            return df
            
        except Exception as e:
            self.logger.error(f"Failed to ingest JSON file {file_path}: {e}")
            raise
    
    @log_execution
    def bulk_ingest_directory(self, directory_path: str, file_pattern: str = "*.csv") -> Dict[str, int]:
        """
        Bulk ingest all files from a directory
        
        Args:
            directory_path: Path to directory
            file_pattern: File pattern to match
            
        Returns:
            Dictionary with file processing results
        """
        results = {}
        directory = Path(directory_path)
        
        if not directory.exists():
            raise ValueError(f"Directory {directory_path} does not exist")
        
        files = list(directory.glob(file_pattern))
        self.logger.info(f"Found {len(files)} files to process")
        
        for file_path in files:
            try:
                # Determine table name from filename
                table_name = file_path.stem.replace('_data', '').replace('-', '_')
                
                # Ingest based on file type
                if file_path.suffix.lower() == '.csv':
                    df = self.ingest_csv_file(str(file_path), table_name)
                elif file_path.suffix.lower() == '.json':
                    df = self.ingest_json_data(str(file_path), table_name)
                else:
                    self.logger.warning(f"Unsupported file type: {file_path}")
                    continue
                
                results[str(file_path)] = len(df)
                
            except Exception as e:
                self.logger.error(f"Failed to process {file_path}: {e}")
                results[str(file_path)] = 0
        
        return results
    
    def get_ingestion_stats(self) -> Dict[str, Any]:
        """
        Get ingestion statistics
        
        Returns:
            Statistics dictionary
        """
        stats = {}
        
        try:
            # Get table row counts
            tables = ['customers', 'products', 'sales_transactions', 
                     'inventory_movements', 'foot_traffic']
            
            for table in tables:
                try:
                    count = self.db_manager.get_row_count(table, 'retail_analytics')
                    stats[table] = count
                except Exception:
                    stats[table] = 0
            
            # Get file counts in raw data directory
            raw_path = Path(self.data_paths['raw'])
            if raw_path.exists():
                stats['raw_files'] = len(list(raw_path.glob('*.csv')))
            else:
                stats['raw_files'] = 0
            
            return stats
            
        except Exception as e:
            self.logger.error(f"Failed to get ingestion stats: {e}")
            return {}


class StreamDataIngestion(LoggerMixin):
    """Handle real-time/streaming data ingestion"""
    
    def __init__(self, batch_size: int = 1000):
        """
        Initialize stream data ingestion
        
        Args:
            batch_size: Batch size for processing
        """
        self.batch_size = batch_size
        self.db_manager = get_database_manager()
        self.buffer = []
        
        self.logger.info(f"Stream ingestion initialized with batch size {batch_size}")
    
    def add_record(self, record: Dict[str, Any], table_name: str):
        """
        Add a record to the buffer
        
        Args:
            record: Data record
            table_name: Target table
        """
        record['_table'] = table_name
        record['_timestamp'] = datetime.now()
        self.buffer.append(record)
        
        # Process batch if buffer is full
        if len(self.buffer) >= self.batch_size:
            self.flush_buffer()
    
    def flush_buffer(self):
        """Flush buffer to database"""
        if not self.buffer:
            return
        
        try:
            # Group records by table
            tables = {}
            for record in self.buffer:
                table_name = record.pop('_table')
                record.pop('_timestamp')
                
                if table_name not in tables:
                    tables[table_name] = []
                tables[table_name].append(record)
            
            # Insert each table's data
            for table_name, records in tables.items():
                df = pd.DataFrame(records)
                self.db_manager.insert_dataframe(
                    df, table_name, schema='retail_analytics'
                )
                self.logger.info(f"Flushed {len(records)} records to {table_name}")
            
            # Clear buffer
            self.buffer = []
            
        except Exception as e:
            self.logger.error(f"Failed to flush buffer: {e}")
            raise


if __name__ == "__main__":
    # Test data ingestion
    ingestion = DataIngestion()
    
    # Generate sample data if not exists
    from ..utils.sample_data_generator import SampleDataGenerator
    
    generator = SampleDataGenerator()
    dataset = generator.generate_complete_dataset(customers=100, products=50, transactions=500)
    generator.save_dataset_to_csv(dataset)
    
    # Test ingestion
    stats = ingestion.get_ingestion_stats()
    print("Ingestion completed successfully!")
    print("Statistics:", stats)
