"""
Database connection utilities for Smart Retail Analytics Platform
"""

import psycopg2
import pandas as pd
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import QueuePool
from contextlib import contextmanager
from typing import Dict, Any, Optional, List, Union
import time

from .config_loader import get_database_config
from .logger import get_logger, LoggerMixin

logger = get_logger(__name__)


class DatabaseManager(LoggerMixin):
    """Database connection and operations manager"""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Initialize database manager
        
        Args:
            config: Database configuration dictionary
        """
        self.config = config or get_database_config()
        self.engine = None
        self.SessionLocal = None
        self._initialize_engine()
    
    def _initialize_engine(self):
        """Initialize SQLAlchemy engine with connection pooling"""
        try:
            connection_string = self._build_connection_string()
            
            self.engine = create_engine(
                connection_string,
                poolclass=QueuePool,
                pool_size=10,
                max_overflow=20,
                pool_timeout=30,
                pool_recycle=3600,  # Recycle connections every hour
                echo=False
            )
            
            self.SessionLocal = sessionmaker(
                autocommit=False,
                autoflush=False,
                bind=self.engine
            )
            
            # Test connection
            self._test_connection()
            self.logger.info("Database engine initialized successfully")
            
        except Exception as e:
            self.logger.error(f"Failed to initialize database engine: {e}")
            raise
    
    def _build_connection_string(self) -> str:
        """Build PostgreSQL connection string"""
        return (
            f"postgresql://{self.config['user']}:{self.config['password']}"
            f"@{self.config['host']}:{self.config['port']}/{self.config['database']}"
        )
    
    def _test_connection(self):
        """Test database connection"""
        with self.engine.connect() as conn:
            result = conn.execute(text("SELECT 1"))
            result.fetchone()
    
    @contextmanager
    def get_connection(self):
        """
        Context manager for database connections
        
        Yields:
            Database connection
        """
        connection = None
        try:
            connection = self.engine.connect()
            yield connection
        except Exception as e:
            self.logger.error(f"Database connection error: {e}")
            # SQLAlchemy connections auto-rollback on exception
            # No need to manually rollback
            raise
        finally:
            if connection:
                connection.close()
    
    @contextmanager
    def get_session(self):
        """
        Context manager for database sessions
        
        Yields:
            Database session
        """
        session = self.SessionLocal()
        try:
            yield session
            session.commit()
        except Exception as e:
            self.logger.error(f"Database session error: {e}")
            session.rollback()
            raise
        finally:
            session.close()
    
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
            
            # Use engine directly for pandas read_sql
            df = pd.read_sql(query, self.engine, params=params)
            
            execution_time = time.time() - start_time
            self.logger.info(f"Query executed in {execution_time:.4f}s, returned {len(df)} rows")
            
            return df
            
        except Exception as e:
            self.logger.error(f"Query execution failed: {e}")
            raise
    
    def execute_non_query(self, query: str, params: Optional[Dict] = None) -> int:
        """
        Execute non-query SQL (INSERT, UPDATE, DELETE)
        
        Args:
            query: SQL query string
            params: Query parameters
            
        Returns:
            Number of affected rows
        """
        try:
            with self.get_connection() as conn:
                with conn.begin():  # Start a transaction
                    result = conn.execute(text(query), params or {})
                    affected_rows = result.rowcount
            
            self.logger.info(f"Non-query executed, {affected_rows} rows affected")
            return affected_rows
            
        except Exception as e:
            self.logger.error(f"Non-query execution failed: {e}")
            raise
    
    def insert_dataframe(self, df: pd.DataFrame, table_name: str, 
                        schema: Optional[str] = None, if_exists: str = 'append') -> int:
        """
        Insert DataFrame into database table
        
        Args:
            df: DataFrame to insert
            table_name: Target table name
            schema: Database schema
            if_exists: What to do if table exists ('append', 'replace', 'fail')
            
        Returns:
            Number of inserted rows
        """
        try:
            start_time = time.time()
            
            rows_inserted = df.to_sql(
                name=table_name,
                con=self.engine,
                schema=schema,
                if_exists=if_exists,
                index=False,
                method='multi'
            )
            
            execution_time = time.time() - start_time
            self.logger.info(f"Inserted {len(df)} rows into {table_name} in {execution_time:.4f}s")
            
            return len(df)
            
        except Exception as e:
            self.logger.error(f"DataFrame insertion failed: {e}")
            raise
    
    def create_table_from_dataframe(self, df: pd.DataFrame, table_name: str, 
                                  schema: Optional[str] = None) -> bool:
        """
        Create table from DataFrame structure
        
        Args:
            df: DataFrame to use as template
            table_name: Table name to create
            schema: Database schema
            
        Returns:
            True if successful
        """
        try:
            df.head(0).to_sql(
                name=table_name,
                con=self.engine,
                schema=schema,
                if_exists='replace',
                index=False
            )
            
            self.logger.info(f"Table {table_name} created successfully")
            return True
            
        except Exception as e:
            self.logger.error(f"Table creation failed: {e}")
            raise
    
    def table_exists(self, table_name: str, schema: Optional[str] = None) -> bool:
        """
        Check if table exists
        
        Args:
            table_name: Table name to check
            schema: Database schema
            
        Returns:
            True if table exists
        """
        try:
            query = """
                SELECT EXISTS (
                    SELECT FROM information_schema.tables 
                    WHERE table_schema = %s AND table_name = %s
                );
            """
            
            schema_name = schema or self.config.get('schema', 'retail_analytics')
            
            with self.get_connection() as conn:
                result = conn.execute(text(query), (schema_name, table_name))
                return result.fetchone()[0]
                
        except Exception as e:
            self.logger.error(f"Error checking table existence: {e}")
            return False
    
    def get_table_info(self, table_name: str, schema: Optional[str] = None) -> pd.DataFrame:
        """
        Get table column information
        
        Args:
            table_name: Table name
            schema: Database schema
            
        Returns:
            DataFrame with column information
        """
        query = """
            SELECT column_name, data_type, is_nullable, column_default
            FROM information_schema.columns
            WHERE table_schema = %s AND table_name = %s
            ORDER BY ordinal_position;
        """
        
        schema_name = schema or self.config.get('schema', 'retail_analytics')
        
        return self.execute_query(query, {'schema': schema_name, 'table': table_name})
    
    def backup_table(self, table_name: str, backup_suffix: str = None) -> str:
        """
        Create backup of table
        
        Args:
            table_name: Table to backup
            backup_suffix: Suffix for backup table name
            
        Returns:
            Backup table name
        """
        if backup_suffix is None:
            backup_suffix = f"backup_{int(time.time())}"
        
        backup_table_name = f"{table_name}_{backup_suffix}"
        
        query = f"CREATE TABLE {backup_table_name} AS SELECT * FROM {table_name};"
        
        self.execute_non_query(query)
        self.logger.info(f"Table {table_name} backed up to {backup_table_name}")
        
        return backup_table_name
    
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
        if self.engine:
            self.engine.dispose()
            self.logger.info("Database connections closed")


class DataValidator(LoggerMixin):
    """Data validation utilities for database operations"""
    
    @staticmethod
    def validate_dataframe_for_insert(df: pd.DataFrame, required_columns: List[str]) -> bool:
        """
        Validate DataFrame before database insert
        
        Args:
            df: DataFrame to validate
            required_columns: List of required column names
            
        Returns:
            True if valid
        """
        logger = get_logger(__name__)
        
        # Check if DataFrame is empty
        if df.empty:
            logger.error("DataFrame is empty")
            return False
        
        # Check required columns
        missing_columns = set(required_columns) - set(df.columns)
        if missing_columns:
            logger.error(f"Missing required columns: {missing_columns}")
            return False
        
        # Check for null values in required columns
        null_counts = df[required_columns].isnull().sum()
        if null_counts.any():
            logger.warning(f"Null values found in required columns: {null_counts[null_counts > 0].to_dict()}")
        
        logger.info("DataFrame validation passed")
        return True


# Global database manager instance
_db_manager = None


def get_database_manager() -> Optional[DatabaseManager]:
    """Get global database manager instance, returns None if initialization fails"""
    global _db_manager
    if _db_manager is None:
        try:
            _db_manager = DatabaseManager()
        except Exception as e:
            logger.warning(f"Failed to initialize database manager: {e}")
            logger.info("Application will run with sample data")
            return None
    return _db_manager


def execute_query(query: str, params: Optional[Dict] = None) -> pd.DataFrame:
    """Convenience function to execute query"""
    return get_database_manager().execute_query(query, params)


def insert_dataframe(df: pd.DataFrame, table_name: str, **kwargs) -> int:
    """Convenience function to insert DataFrame"""
    return get_database_manager().insert_dataframe(df, table_name, **kwargs)


if __name__ == "__main__":
    # Test database connection
    try:
        db = get_database_manager()
        test_df = execute_query("SELECT current_timestamp as test_time;")
        print("Database connection successful!")
        print(f"Test query result: {test_df.iloc[0, 0]}")
    except Exception as e:
        print(f"Database connection failed: {e}")
