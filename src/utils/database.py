"""
Database connection utilities for Smart Retail Analytics Platform
"""

import psycopg2
import pandas as pd
from contextlib import contextmanager
from typing import Dict, Any, Optional, List, Union
import time
import os

# Try to import SQLAlchemy, handle if missing
try:
    from sqlalchemy import create_engine, text
    from sqlalchemy.orm import sessionmaker
    from sqlalchemy.pool import QueuePool
    SQLALCHEMY_AVAILABLE = True
except ImportError:
    SQLALCHEMY_AVAILABLE = False
    print("⚠️ SQLAlchemy not available. Using basic psycopg2 connection.")

# Simple logger for this module
import logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DatabaseManager:
    """Database connection and operations manager"""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Initialize database manager
        
        Args:
            config: Database configuration dictionary
        """
        self.config = config or self._get_default_config()
        self.engine = None
        self.SessionLocal = None
        
        if SQLALCHEMY_AVAILABLE:
            self._initialize_engine()
        else:
            logger.info("Using basic PostgreSQL connection (SQLAlchemy not available)")
    
    def _get_default_config(self) -> Dict[str, Any]:
        """Get default database configuration from environment or defaults"""
        
        # Try to load from .env file
        try:
            from dotenv import load_dotenv
            load_dotenv()
        except ImportError:
            pass
        
        return {
            'host': os.getenv('DB_HOST', 'localhost'),
            'port': int(os.getenv('DB_PORT', 5432)),
            'database': os.getenv('DB_NAME', 'smart_retail_db'),
            'user': os.getenv('DB_USER', 'postgres'),
            'password': os.getenv('DB_PASSWORD', 'arjun'),
            'options': f"-c search_path={os.getenv('DB_SCHEMA', 'retail_analytics')}"
        }
    
    def _initialize_engine(self):
        """Initialize SQLAlchemy engine with connection pooling"""
        try:
            connection_string = self._build_connection_string()
            
            self.engine = create_engine(
                connection_string,
                poolclass=QueuePool,
                pool_size=5,
                max_overflow=10,
                pool_timeout=30,
                pool_recycle=3600,
                echo=False
            )
            
            self.SessionLocal = sessionmaker(
                autocommit=False,
                autoflush=False,
                bind=self.engine
            )
            
            # Test connection
            self._test_connection()
            logger.info("Database engine initialized successfully")
            
        except Exception as e:
            logger.error(f"Failed to initialize database engine: {e}")
            logger.info("Database will work in offline mode with sample data")
            self.engine = None
            self.SessionLocal = None
    
    def _build_connection_string(self) -> str:
        """Build PostgreSQL connection string"""
        return (
            f"postgresql://{self.config['user']}:{self.config['password']}"
            f"@{self.config['host']}:{self.config['port']}/{self.config['database']}"
        )
    
    def _test_connection(self):
        """Test database connection"""
        if SQLALCHEMY_AVAILABLE and self.engine:
            with self.engine.connect() as conn:
                result = conn.execute(text("SELECT 1"))
                result.fetchone()
        else:
            # Use direct psycopg2 connection
            conn = psycopg2.connect(**self._get_psycopg2_config())
            cursor = conn.cursor()
            cursor.execute("SELECT 1")
            cursor.fetchone()
            cursor.close()
            conn.close()
    
    def _get_psycopg2_config(self) -> Dict[str, Any]:
        """Get configuration for direct psycopg2 connection"""
        config = self.config.copy()
        if 'options' in config:
            del config['options']  # psycopg2 doesn't use this format
        return config
    
    @contextmanager
    def get_connection(self):
        """
        Context manager for database connections
        
        Yields:
            Database connection
        """
        if SQLALCHEMY_AVAILABLE and self.engine:
            # Use SQLAlchemy connection
            connection = None
            try:
                connection = self.engine.connect()
                yield connection
            except Exception as e:
                logger.error(f"Database connection error: {e}")
                # SQLAlchemy connections auto-rollback on exception
                # No need to manually rollback
                raise
            finally:
                if connection:
                    connection.close()
        else:
            # Use direct psycopg2 connection
            connection = None
            try:
                connection = psycopg2.connect(**self._get_psycopg2_config())
                yield connection
            except Exception as e:
                logger.error(f"Database connection error: {e}")
                if connection:
                    connection.rollback()
                raise
            finally:
                if connection:
                    connection.close()
    
    def execute_query(self, query: str, params: Optional[Dict] = None) -> pd.DataFrame:
        """
        Execute SQL query and return results as DataFrame
        
        Args:
            query: SQL query string
            params: Query parameters
            
        Returns:
            Query results as pandas DataFrame
        """
        try:
            start_time = time.time()
            
            if SQLALCHEMY_AVAILABLE and self.engine:
                # Use SQLAlchemy - execute directly and convert to DataFrame
                with self.engine.connect() as conn:
                    if params:
                        result = conn.execute(text(query), params)
                    else:
                        result = conn.execute(text(query))
                    
                    # Manually create DataFrame from result
                    rows = result.fetchall()
                    if rows:
                        df = pd.DataFrame(rows, columns=result.keys())
                        # Infer data types to fix object dtype issues
                        df = df.infer_objects()
                        # Convert numeric-looking columns to numeric
                        for col in df.columns:
                            if col in ['total_amount', 'unit_price', 'quantity', 'daily_revenue', 
                                      'avg_transaction_value', 'total_revenue', 'avg_price',
                                      'monetary_value', 'frequency_count', 'recency_days']:
                                df[col] = pd.to_numeric(df[col], errors='ignore')
                    else:
                        df = pd.DataFrame()
            else:
                # Use direct psycopg2
                with self.get_connection() as conn:
                    df = pd.read_sql(query, conn, params=params)
            
            execution_time = time.time() - start_time
            logger.info(f"Query executed in {execution_time:.4f}s, returned {len(df)} rows")
            
            return df
            
        except Exception as e:
            logger.error(f"Query execution failed: {e}")
            raise
    
    def get_row_count(self, table_name: str, schema: Optional[str] = None) -> int:
        """
        Get row count for table
        
        Args:
            table_name: Table name
            schema: Database schema
            
        Returns:
            Number of rows
        """
        schema_prefix = f"{schema}." if schema else ""
        query = f"SELECT COUNT(*) FROM {schema_prefix}{table_name};"
        
        result = self.execute_query(query)
        return result.iloc[0, 0]
    
    def close(self):
        """Close database connections"""
        if SQLALCHEMY_AVAILABLE and self.engine:
            self.engine.dispose()
            logger.info("Database connections closed")


# Global database manager instance
_db_manager = None


def get_database_manager() -> DatabaseManager:
    """Get global database manager instance"""
    global _db_manager
    if _db_manager is None:
        _db_manager = DatabaseManager()
    return _db_manager


def test_database_connection() -> bool:
    """Test if database connection is working"""
    try:
        db = get_database_manager()
        
        # Test with direct psycopg2 connection
        config = db._get_psycopg2_config()
        conn = psycopg2.connect(**config)
        cursor = conn.cursor()
        cursor.execute("SELECT 1")
        cursor.fetchone()
        cursor.close()
        conn.close()
        
        return True
    except Exception as e:
        logger.error(f"Database connection test failed: {e}")
        return False


if __name__ == "__main__":
    # Test database connection
    try:
        if test_database_connection():
            print("✅ Database connection successful!")
        else:
            print("❌ Database connection failed")
    except Exception as e:
        print(f"❌ Database error: {e}")
