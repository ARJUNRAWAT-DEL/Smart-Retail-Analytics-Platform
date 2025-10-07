"""
Main ETL Pipeline Orchestrator for Smart Retail Analytics Platform
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional
import os
from pathlib import Path
import time

from .data_ingestion import DataIngestion, StreamDataIngestion
from .data_cleaning import DataCleaner
from ..utils.logger import get_logger, LoggerMixin, log_execution
from ..utils.config_loader import get_config, get_data_paths
from ..utils.database import get_database_manager
from ..utils.sample_data_generator import SampleDataGenerator

logger = get_logger(__name__)


class ETLProcessor(LoggerMixin):
    """Main ETL Pipeline Orchestrator"""
    
    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize ETL processor
        
        Args:
            config: ETL configuration
        """
        self.config = config or get_config('etl', {})
        self.data_paths = get_data_paths()
        self.db_manager = get_database_manager()
        
        # Initialize components
        self.data_ingestion = DataIngestion()
        self.data_cleaner = DataCleaner()
        self.stream_ingestion = StreamDataIngestion()
        
        # ETL configuration
        self.batch_size = self.config.get('batch_size', 10000)
        self.max_retries = self.config.get('max_retries', 3)
        self.retry_delay = self.config.get('retry_delay', 5)
        
        # Pipeline state
        self.last_run_time = None
        self.pipeline_stats = {}
        
        self.logger.info("ETL processor initialized")
    
    @log_execution
    def setup_pipeline(self) -> bool:
        """
        Setup pipeline prerequisites
        
        Returns:
            True if setup successful
        """
        try:
            # Create necessary directories
            for path in self.data_paths.values():
                Path(path).mkdir(parents=True, exist_ok=True)
            
            # Test database connection
            self.db_manager._test_connection()
            
            # Initialize pipeline stats
            self.pipeline_stats = {
                'setup_time': datetime.now(),
                'runs_completed': 0,
                'total_records_processed': 0,
                'last_error': None
            }
            
            self.logger.info("ETL pipeline setup completed")
            return True
            
        except Exception as e:
            self.logger.error(f"ETL pipeline setup failed: {e}")
            return False
    
    @log_execution
    def extract_data_sources(self) -> Dict[str, pd.DataFrame]:
        """
        Extract data from all configured sources
        
        Returns:
            Dictionary of extracted DataFrames
        """
        extracted_data = {}
        
        # Check for raw data files
        raw_path = Path(self.data_paths['raw'])
        
        if not raw_path.exists():
            self.logger.warning(f"Raw data path does not exist: {raw_path}")
            return extracted_data
        
        # Define data file mappings
        data_files = {
            'customers': 'customers_data.csv',
            'products': 'products_data.csv',
            'sales': 'sales_data.csv',
            'inventory': 'inventory_data.csv',
            'foot_traffic': 'foot_traffic_data.csv'
        }
        
        # Extract each data source
        for table_name, filename in data_files.items():
            file_path = raw_path / filename
            
            try:
                if file_path.exists():
                    df = pd.read_csv(file_path)
                    extracted_data[table_name] = df
                    self.logger.info(f"Extracted {len(df)} records from {filename}")
                else:
                    self.logger.warning(f"Data file not found: {filename}")
                    
            except Exception as e:
                self.logger.error(f"Failed to extract {filename}: {e}")
        
        return extracted_data
    
    @log_execution
    def transform_data(self, raw_data: Dict[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
        """
        Transform and clean extracted data
        
        Args:
            raw_data: Dictionary of raw DataFrames
            
        Returns:
            Dictionary of cleaned DataFrames
        """
        transformed_data = {}
        
        for table_name, df in raw_data.items():
            try:
                self.logger.info(f"Transforming {table_name} data...")
                
                # Apply appropriate cleaning based on table type
                if table_name == 'customers':
                    cleaned_df = self.data_cleaner.clean_customer_data(df)
                elif table_name == 'products':
                    cleaned_df = self.data_cleaner.clean_product_data(df)
                elif table_name == 'sales':
                    cleaned_df = self.data_cleaner.clean_sales_data(df)
                else:
                    # Generic cleaning for other tables
                    cleaned_df = df.copy()
                    # Remove duplicates
                    cleaned_df = cleaned_df.drop_duplicates()
                    # Handle missing values
                    cleaned_df = cleaned_df.fillna(0)
                
                # Validate data quality
                quality_report = self.data_cleaner.validate_data_quality(cleaned_df, table_name)
                
                # Store transformed data
                transformed_data[table_name] = cleaned_df
                
                # Log transformation results
                original_count = len(df)
                cleaned_count = len(cleaned_df)
                retention_rate = cleaned_count / original_count if original_count > 0 else 0
                
                self.logger.info(
                    f"Transformed {table_name}: {original_count} → {cleaned_count} records "
                    f"({retention_rate:.1%} retained, quality: {quality_report['quality_scores']['overall_quality']:.1%})"
                )
                
            except Exception as e:
                self.logger.error(f"Failed to transform {table_name}: {e}")
                # Keep original data if transformation fails
                transformed_data[table_name] = df
        
        return transformed_data
    
    @log_execution
    def load_to_database(self, transformed_data: Dict[str, pd.DataFrame]) -> Dict[str, int]:
        """
        Load transformed data to database
        
        Args:
            transformed_data: Dictionary of cleaned DataFrames
            
        Returns:
            Dictionary with load results (records loaded per table)
        """
        load_results = {}
        
        for table_name, df in transformed_data.items():
            try:
                if df.empty:
                    self.logger.warning(f"Skipping empty DataFrame for {table_name}")
                    load_results[table_name] = 0
                    continue
                
                # Load in batches for large datasets
                if len(df) > self.batch_size:
                    total_loaded = 0
                    for i in range(0, len(df), self.batch_size):
                        batch_df = df.iloc[i:i + self.batch_size]
                        
                        # Retry mechanism for batch loading
                        for attempt in range(self.max_retries):
                            try:
                                self.db_manager.insert_dataframe(
                                    batch_df, table_name, 
                                    schema='retail_analytics', 
                                    if_exists='append'
                                )
                                total_loaded += len(batch_df)
                                break
                                
                            except Exception as e:
                                if attempt < self.max_retries - 1:
                                    self.logger.warning(f"Batch load attempt {attempt + 1} failed for {table_name}, retrying...")
                                    time.sleep(self.retry_delay)
                                else:
                                    raise e
                    
                    load_results[table_name] = total_loaded
                    
                else:
                    # Load small datasets directly
                    self.db_manager.insert_dataframe(
                        df, table_name, 
                        schema='retail_analytics', 
                        if_exists='append'
                    )
                    load_results[table_name] = len(df)
                
                self.logger.info(f"Loaded {load_results[table_name]} records to {table_name}")
                
            except Exception as e:
                self.logger.error(f"Failed to load {table_name}: {e}")
                load_results[table_name] = 0
        
        return load_results
    
    @log_execution
    def run_incremental_etl(self, since_date: Optional[str] = None) -> Dict[str, Any]:
        """
        Run incremental ETL for new/updated data
        
        Args:
            since_date: Process data since this date (YYYY-MM-DD)
            
        Returns:
            ETL run results
        """
        if not since_date:
            # Default to last run time or yesterday
            if self.last_run_time:
                since_date = self.last_run_time.strftime('%Y-%m-%d')
            else:
                since_date = (datetime.now() - timedelta(days=1)).strftime('%Y-%m-%d')
        
        self.logger.info(f"Running incremental ETL since {since_date}")
        
        # Query for incremental data
        incremental_queries = {
            'sales': f"""
                SELECT * FROM retail_analytics.sales_transactions 
                WHERE transaction_date >= '{since_date}'
            """,
            'inventory': f"""
                SELECT * FROM retail_analytics.inventory_movements 
                WHERE movement_date >= '{since_date}'
            """,
            'foot_traffic': f"""
                SELECT * FROM retail_analytics.foot_traffic 
                WHERE date >= '{since_date}'
            """
        }
        
        results = {
            'since_date': since_date,
            'processed_tables': [],
            'total_records': 0,
            'errors': []
        }
        
        for table_name, query in incremental_queries.items():
            try:
                # Extract incremental data
                df = self.db_manager.execute_query(query)
                
                if df.empty:
                    self.logger.info(f"No incremental data for {table_name}")
                    continue
                
                # Transform data
                if table_name == 'sales':
                    cleaned_df = self.data_cleaner.clean_sales_data(df)
                else:
                    cleaned_df = df.copy()
                
                # Update database (this could be more sophisticated with CDC)
                # For now, we'll just log the incremental processing
                results['processed_tables'].append(table_name)
                results['total_records'] += len(cleaned_df)
                
                self.logger.info(f"Processed {len(cleaned_df)} incremental records for {table_name}")
                
            except Exception as e:
                error_msg = f"Incremental ETL failed for {table_name}: {str(e)}"
                results['errors'].append(error_msg)
                self.logger.error(error_msg)
        
        return results
    
    @log_execution
    def run_full_pipeline(self, force_regenerate_data: bool = False) -> Dict[str, Any]:
        """
        Run complete ETL pipeline
        
        Args:
            force_regenerate_data: Whether to regenerate sample data
            
        Returns:
            Pipeline execution results
        """
        pipeline_start_time = datetime.now()
        self.logger.info("Starting full ETL pipeline execution")
        
        # Setup pipeline
        if not self.setup_pipeline():
            return {'success': False, 'error': 'Pipeline setup failed'}
        
        try:
            # Generate sample data if needed
            raw_path = Path(self.data_paths['raw'])
            data_files_exist = any(raw_path.glob('*.csv')) if raw_path.exists() else False
            
            if not data_files_exist or force_regenerate_data:
                self.logger.info("Generating sample data...")
                generator = SampleDataGenerator()
                dataset = generator.generate_complete_dataset(
                    customers=1000, 
                    products=200, 
                    transactions=5000
                )
                generator.save_dataset_to_csv(dataset, str(raw_path))
            
            # Extract data
            raw_data = self.extract_data_sources()
            
            if not raw_data:
                return {'success': False, 'error': 'No data sources found for extraction'}
            
            # Transform data
            transformed_data = self.transform_data(raw_data)
            
            # Load to database
            load_results = self.load_to_database(transformed_data)
            
            # Calculate pipeline statistics
            total_processed = sum(load_results.values())
            execution_time = (datetime.now() - pipeline_start_time).total_seconds()
            
            # Update pipeline stats
            self.pipeline_stats['runs_completed'] += 1
            self.pipeline_stats['total_records_processed'] += total_processed
            self.pipeline_stats['last_error'] = None
            self.last_run_time = pipeline_start_time
            
            # Prepare results
            results = {
                'success': True,
                'execution_time_seconds': execution_time,
                'start_time': pipeline_start_time.isoformat(),
                'tables_processed': len(load_results),
                'total_records_processed': total_processed,
                'records_per_table': load_results,
                'pipeline_stats': self.pipeline_stats
            }
            
            self.logger.info(
                f"ETL pipeline completed successfully: {total_processed} records processed "
                f"in {execution_time:.2f} seconds"
            )
            
            return results
            
        except Exception as e:
            error_msg = f"ETL pipeline failed: {str(e)}"
            self.pipeline_stats['last_error'] = error_msg
            self.logger.error(error_msg)
            
            return {
                'success': False,
                'error': error_msg,
                'execution_time_seconds': (datetime.now() - pipeline_start_time).total_seconds()
            }
    
    @log_execution
    def run_data_quality_checks(self) -> Dict[str, Any]:
        """
        Run comprehensive data quality checks on database tables
        
        Returns:
            Data quality report
        """
        quality_report = {
            'check_time': datetime.now().isoformat(),
            'tables_checked': [],
            'overall_quality_score': 0.0,
            'quality_issues': [],
            'recommendations': []
        }
        
        # Tables to check
        tables_to_check = ['customers', 'products', 'sales_transactions', 'inventory_movements']
        
        total_quality_score = 0
        tables_checked = 0
        
        for table_name in tables_to_check:
            try:
                # Load table data
                query = f"SELECT * FROM retail_analytics.{table_name} LIMIT 10000"
                df = self.db_manager.execute_query(query)
                
                if df.empty:
                    continue
                
                # Run quality checks
                table_quality = self.data_cleaner.validate_data_quality(df, table_name)
                quality_report['tables_checked'].append({
                    'table_name': table_name,
                    'record_count': len(df),
                    'quality_score': table_quality['quality_scores']['overall_quality']
                })
                
                total_quality_score += table_quality['quality_scores']['overall_quality']
                tables_checked += 1
                
                # Identify quality issues
                if table_quality['quality_scores']['overall_quality'] < 0.8:
                    quality_report['quality_issues'].append({
                        'table': table_name,
                        'issues': table_quality.get('threshold_violations', [])
                    })
                
            except Exception as e:
                self.logger.error(f"Quality check failed for {table_name}: {e}")
        
        # Calculate overall quality score
        if tables_checked > 0:
            quality_report['overall_quality_score'] = total_quality_score / tables_checked
        
        # Generate recommendations
        if quality_report['overall_quality_score'] < 0.8:
            quality_report['recommendations'].extend([
                "Review data ingestion processes for quality issues",
                "Implement additional data validation rules",
                "Consider data profiling for source systems"
            ])
        
        self.logger.info(f"Data quality check completed: {quality_report['overall_quality_score']:.1%} overall quality")
        
        return quality_report
    
    def get_pipeline_status(self) -> Dict[str, Any]:
        """
        Get current pipeline status and statistics
        
        Returns:
            Pipeline status information
        """
        # Get table row counts
        table_counts = {}
        tables = ['customers', 'products', 'sales_transactions', 'inventory_movements', 'foot_traffic']
        
        for table in tables:
            try:
                count = self.db_manager.get_row_count(table, 'retail_analytics')
                table_counts[table] = count
            except Exception:
                table_counts[table] = 0
        
        status = {
            'pipeline_stats': self.pipeline_stats,
            'last_run_time': self.last_run_time.isoformat() if self.last_run_time else None,
            'table_counts': table_counts,
            'data_paths': self.data_paths,
            'configuration': {
                'batch_size': self.batch_size,
                'max_retries': self.max_retries,
                'retry_delay': self.retry_delay
            }
        }
        
        return status


class ETLScheduler(LoggerMixin):
    """ETL Pipeline Scheduler for automated execution"""
    
    def __init__(self, etl_processor: ETLProcessor):
        """
        Initialize ETL scheduler
        
        Args:
            etl_processor: ETL processor instance
        """
        self.etl_processor = etl_processor
        self.scheduled_jobs = []
        
        self.logger.info("ETL scheduler initialized")
    
    def schedule_daily_etl(self, hour: int = 2, minute: int = 0):
        """
        Schedule daily ETL execution
        
        Args:
            hour: Hour to run (0-23)
            minute: Minute to run (0-59)
        """
        # This is a placeholder for actual scheduling implementation
        # In a production environment, you'd use tools like:
        # - Apache Airflow
        # - Celery Beat
        # - Cron jobs
        # - Cloud scheduler services
        
        schedule_config = {
            'type': 'daily',
            'hour': hour,
            'minute': minute,
            'job_function': 'run_full_pipeline'
        }
        
        self.scheduled_jobs.append(schedule_config)
        self.logger.info(f"Scheduled daily ETL at {hour:02d}:{minute:02d}")
    
    def schedule_incremental_etl(self, interval_hours: int = 4):
        """
        Schedule incremental ETL execution
        
        Args:
            interval_hours: Interval in hours
        """
        schedule_config = {
            'type': 'incremental',
            'interval_hours': interval_hours,
            'job_function': 'run_incremental_etl'
        }
        
        self.scheduled_jobs.append(schedule_config)
        self.logger.info(f"Scheduled incremental ETL every {interval_hours} hours")


if __name__ == "__main__":
    # Test ETL pipeline
    etl = ETLProcessor()
    
    # Run full pipeline
    results = etl.run_full_pipeline(force_regenerate_data=True)
    
    if results['success']:
        print("ETL Pipeline executed successfully!")
        print(f"Processing time: {results['execution_time_seconds']:.2f} seconds")
        print(f"Records processed: {results['total_records_processed']}")
        print("Records per table:", results['records_per_table'])
        
        # Run quality checks
        quality_report = etl.run_data_quality_checks()
        print(f"\nData quality score: {quality_report['overall_quality_score']:.1%}")
        
        # Show pipeline status
        status = etl.get_pipeline_status()
        print("\nTable counts:", status['table_counts'])
        
    else:
        print(f"ETL Pipeline failed: {results.get('error', 'Unknown error')}")
