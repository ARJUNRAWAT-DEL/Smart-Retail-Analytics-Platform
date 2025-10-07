"""
Data Quality package for Smart Retail Analytics Platform
Provides data validation, profiling, and quality monitoring capabilities
"""

from .validation_engine import DataValidationEngine, ValidationRule
from .data_profiler import DataProfiler, profile_dataframe
from .quality_monitor import DataQualityMonitor, QualityMetric

__all__ = [
    'DataValidationEngine',
    'ValidationRule',
    'DataProfiler',
    'profile_dataframe',
    'DataQualityMonitor',
    'QualityMetric'
]

__version__ = '1.2.0'
