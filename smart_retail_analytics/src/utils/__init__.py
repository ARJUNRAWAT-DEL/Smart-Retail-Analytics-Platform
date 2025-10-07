"""
Utilities Package for Smart Retail Analytics Platform
Core utilities for configuration, logging, database, and data generation
"""

from .logger import get_logger, setup_logging, log_performance
from .config_loader import get_config, get_database_config, get_ml_config
from .database import DatabaseManager, get_database_manager, execute_query, insert_dataframe
from .sample_data_generator import SampleDataGenerator, get_sample_customers, get_sample_products, get_sample_sales

__all__ = [
    'get_logger',
    'setup_logging',
    'log_performance',
    'get_config',
    'get_database_config',
    'get_ml_config',
    'DatabaseManager',
    'get_database_manager',
    'execute_query',
    'insert_dataframe',
    'SampleDataGenerator',
    'get_sample_customers',
    'get_sample_products',
    'get_sample_sales'
]

__version__ = '1.2.0'
