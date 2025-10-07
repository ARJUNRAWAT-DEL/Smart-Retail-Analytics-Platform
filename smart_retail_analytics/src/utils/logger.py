"""
Centralized logging utility for Smart Retail Analytics Platform
"""

import logging
import logging.handlers
import os
from pathlib import Path
from typing import Optional
import sys


class SmartRetailLogger:
    """Centralized logger for the Smart Retail Analytics Platform"""
    
    _loggers = {}
    
    @classmethod
    def get_logger(
        cls, 
        name: str = "smart_retail", 
        log_level: str = "INFO",
        log_file: Optional[str] = None
    ) -> logging.Logger:
        """
        Get or create a logger instance
        
        Args:
            name: Logger name
            log_level: Logging level
            log_file: Path to log file
            
        Returns:
            Configured logger instance
        """
        
        if name in cls._loggers:
            return cls._loggers[name]
        
        # Create logger
        logger = logging.getLogger(name)
        logger.setLevel(getattr(logging, log_level.upper()))
        
        # Avoid duplicate handlers
        if logger.handlers:
            return logger
        
        # Create formatter
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(funcName)s:%(lineno)d - %(message)s'
        )
        
        # Console handler
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)
        
        # File handler (if specified)
        if log_file:
            # Create logs directory if it doesn't exist
            log_path = Path(log_file)
            log_path.parent.mkdir(parents=True, exist_ok=True)
            
            file_handler = logging.handlers.RotatingFileHandler(
                log_file,
                maxBytes=10*1024*1024,  # 10MB
                backupCount=5
            )
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)
        
        cls._loggers[name] = logger
        return logger


def get_logger(name: str = "smart_retail") -> logging.Logger:
    """
    Convenience function to get a logger
    
    Args:
        name: Logger name
        
    Returns:
        Logger instance
    """
    log_level = os.getenv("LOG_LEVEL", "INFO")
    log_file = os.getenv("LOG_FILE_PATH", "logs/smart_retail.log")
    
    return SmartRetailLogger.get_logger(
        name=name,
        log_level=log_level,
        log_file=log_file
    )


# Module-level logger
logger = get_logger(__name__)


class LoggerMixin:
    """Mixin class to add logging capability to any class"""
    
    @property
    def logger(self) -> logging.Logger:
        """Get logger for this class"""
        return get_logger(self.__class__.__name__)


# Example usage functions
def log_function_entry(func_name: str, **kwargs):
    """Log function entry with parameters"""
    logger = get_logger()
    params = ", ".join([f"{k}={v}" for k, v in kwargs.items()])
    logger.info(f"Entering {func_name}({params})")


def log_function_exit(func_name: str, result=None):
    """Log function exit with result"""
    logger = get_logger()
    if result is not None:
        logger.info(f"Exiting {func_name} with result: {type(result).__name__}")
    else:
        logger.info(f"Exiting {func_name}")


def log_error(error: Exception, context: str = ""):
    """Log error with context"""
    logger = get_logger()
    if context:
        logger.error(f"Error in {context}: {str(error)}", exc_info=True)
    else:
        logger.error(f"Error: {str(error)}", exc_info=True)


def log_performance(func_name: str, duration: float):
    """Log performance metrics"""
    logger = get_logger()
    logger.info(f"Performance - {func_name}: {duration:.4f} seconds")


def log_ml_metrics(model_name: str, metrics: dict):
    """Log ML model performance metrics"""
    logger = get_logger()
    metrics_str = ", ".join([f"{k}: {v:.4f}" for k, v in metrics.items()])
    logger.info(f"ML Metrics - {model_name}: {metrics_str}")


# Decorator for automatic function logging
def log_execution(func):
    """Decorator to automatically log function execution"""
    import functools
    import time
    
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        logger = get_logger()
        start_time = time.time()
        
        try:
            logger.info(f"Starting {func.__name__}")
            result = func(*args, **kwargs)
            duration = time.time() - start_time
            logger.info(f"Completed {func.__name__} in {duration:.4f}s")
            return result
        except Exception as e:
            duration = time.time() - start_time
            logger.error(f"Failed {func.__name__} after {duration:.4f}s: {str(e)}")
            raise
    
    return wrapper


if __name__ == "__main__":
    # Test the logger
    test_logger = get_logger("test")
    test_logger.info("Logger test successful!")
def setup_logging(log_level: str = "INFO", log_dir: str = "logs"):
    """
    Setup global logging configuration

    Args:
        log_level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        log_dir: Directory for log files
    """
    # Create log directory
    Path(log_dir).mkdir(exist_ok=True)

    # Set global logging level
    numeric_level = getattr(logging, log_level.upper(), logging.INFO)
    logging.getLogger().setLevel(numeric_level)

    # Configure root logger
    root_logger = get_logger('smart_retail', log_dir)
    root_logger.info(f"Logging initialized with level: {log_level}")


def log_performance(logger_name: str = None):
    """
    Decorator to log function performance

    Args:
        logger_name: Name of logger to use
    """
    import time
    from functools import wraps

    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            start_time = time.time()
            logger = get_logger(logger_name or func.__module__)

            try:
                result = func(*args, **kwargs)
                duration = time.time() - start_time
                logger.log_performance(f"{func.__name__}", duration)
                return result
            except Exception as e:
                duration = time.time() - start_time
                logger.error(f"Function {func.__name__} failed after {duration:.2f}s: {str(e)}")
                raise

        return wrapper
    return decorator

