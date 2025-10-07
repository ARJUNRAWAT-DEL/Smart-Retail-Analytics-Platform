"""
Data Validation Engine for Smart Retail Analytics Platform
Comprehensive data validation using Great Expectations and custom rules
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Any, Tuple
from datetime import datetime, timedelta
import json
from pathlib import Path
import warnings

# Great Expectations integration (optional)
try:
    import great_expectations as ge
    from great_expectations.dataset import PandasDataset
    GE_AVAILABLE = True
except ImportError:
    GE_AVAILABLE = False
    warnings.warn("Great Expectations not available. Install with: pip install great-expectations")

from ..utils.logger import get_logger, log_performance
from ..utils.config_loader import get_config

logger = get_logger(__name__)


class ValidationRule:
    """Base class for data validation rules"""

    def __init__(self, name: str, description: str, severity: str = 'error'):
        """
        Initialize validation rule

        Args:
            name: Rule name
            description: Rule description
            severity: Rule severity ('error', 'warning', 'info')
        """
        self.name = name
        self.description = description
        self.severity = severity
        self.results = []

    def validate(self, data: pd.DataFrame) -> Dict[str, Any]:
        """
        Validate data against this rule

        Args:
            data: DataFrame to validate

        Returns:
            Validation result dictionary
        """
        raise NotImplementedError("Subclasses must implement validate method")

    def get_summary(self) -> Dict[str, Any]:
        """Get validation summary"""
        return {
            'rule_name': self.name,
            'description': self.description,
            'severity': self.severity,
            'total_checks': len(self.results),
            'passed': sum(1 for r in self.results if r['passed']),
            'failed': sum(1 for r in self.results if not r['passed'])
        }


class CompletenessRule(ValidationRule):
    """Rule to check data completeness (null values)"""

    def __init__(self, columns: List[str], max_null_percentage: float = 0.05):
        super().__init__(
            name="completeness_check",
            description=f"Check null percentage is below {max_null_percentage*100}%",
            severity="error"
        )
        self.columns = columns
        self.max_null_percentage = max_null_percentage

    def validate(self, data: pd.DataFrame) -> Dict[str, Any]:
        """Validate completeness for specified columns"""
        results = []

        for column in self.columns:
            if column in data.columns:
                null_count = data[column].isnull().sum()
                total_count = len(data)
                null_percentage = null_count / total_count if total_count > 0 else 0

                passed = null_percentage <= self.max_null_percentage

                result = {
                    'column': column,
                    'null_count': int(null_count),
                    'total_count': int(total_count),
                    'null_percentage': float(null_percentage),
                    'threshold': self.max_null_percentage,
                    'passed': passed,
                    'message': f"Column {column}: {null_percentage:.2%} null values"
                }

                results.append(result)
                self.results.append(result)

        return {
            'rule_name': self.name,
            'results': results,
            'overall_passed': all(r['passed'] for r in results)
        }


class UniquenessRule(ValidationRule):
    """Rule to check data uniqueness"""

    def __init__(self, columns: List[str], allow_duplicates: bool = False):
        super().__init__(
            name="uniqueness_check",
            description=f"Check uniqueness for columns: {', '.join(columns)}",
            severity="error"
        )
        self.columns = columns
        self.allow_duplicates = allow_duplicates

    def validate(self, data: pd.DataFrame) -> Dict[str, Any]:
        """Validate uniqueness for specified columns"""
        results = []

        for column in self.columns:
            if column in data.columns:
                total_count = len(data)
                unique_count = data[column].nunique()
                duplicate_count = total_count - unique_count

                passed = self.allow_duplicates or duplicate_count == 0

                result = {
                    'column': column,
                    'total_count': int(total_count),
                    'unique_count': int(unique_count),
                    'duplicate_count': int(duplicate_count),
                    'passed': passed,
                    'message': f"Column {column}: {duplicate_count} duplicate values"
                }

                results.append(result)
                self.results.append(result)

        return {
            'rule_name': self.name,
            'results': results,
            'overall_passed': all(r['passed'] for r in results)
        }


class RangeRule(ValidationRule):
    """Rule to check numeric ranges"""

    def __init__(self, column_ranges: Dict[str, Dict[str, float]]):
        super().__init__(
            name="range_check",
            description="Check numeric values are within expected ranges",
            severity="warning"
        )
        self.column_ranges = column_ranges

    def validate(self, data: pd.DataFrame) -> Dict[str, Any]:
        """Validate ranges for specified columns"""
        results = []

        for column, range_config in self.column_ranges.items():
            if column in data.columns:
                min_val = range_config.get('min')
                max_val = range_config.get('max')

                # Count values outside range
                out_of_range = 0
                if min_val is not None:
                    out_of_range += (data[column] < min_val).sum()
                if max_val is not None:
                    out_of_range += (data[column] > max_val).sum()

                total_count = len(data[column].dropna())
                percentage_out_of_range = out_of_range / total_count if total_count > 0 else 0

                passed = out_of_range == 0

                result = {
                    'column': column,
                    'min_threshold': min_val,
                    'max_threshold': max_val,
                    'out_of_range_count': int(out_of_range),
                    'total_count': int(total_count),
                    'percentage_out_of_range': float(percentage_out_of_range),
                    'passed': passed,
                    'message': f"Column {column}: {out_of_range} values out of range [{min_val}, {max_val}]"
                }

                results.append(result)
                self.results.append(result)

        return {
            'rule_name': self.name,
            'results': results,
            'overall_passed': all(r['passed'] for r in results)
        }


class FormatRule(ValidationRule):
    """Rule to check data formats using regex patterns"""

    def __init__(self, column_patterns: Dict[str, str]):
        super().__init__(
            name="format_check",
            description="Check data formats match expected patterns",
            severity="error"
        )
        self.column_patterns = column_patterns

    def validate(self, data: pd.DataFrame) -> Dict[str, Any]:
        """Validate formats for specified columns"""
        import re
        results = []

        for column, pattern in self.column_patterns.items():
            if column in data.columns:
                # Convert to string and check pattern
                string_values = data[column].astype(str)
                valid_format = string_values.str.match(pattern, na=False)

                invalid_count = (~valid_format).sum()
                total_count = len(data[column].dropna())

                passed = invalid_count == 0

                result = {
                    'column': column,
                    'pattern': pattern,
                    'invalid_count': int(invalid_count),
                    'total_count': int(total_count),
                    'passed': passed,
                    'message': f"Column {column}: {invalid_count} values don't match pattern {pattern}"
                }

                results.append(result)
                self.results.append(result)

        return {
            'rule_name': self.name,
            'results': results,
            'overall_passed': all(r['passed'] for r in results)
        }


class ConsistencyRule(ValidationRule):
    """Rule to check cross-column consistency"""

    def __init__(self, consistency_checks: List[Dict[str, Any]]):
        super().__init__(
            name="consistency_check",
            description="Check cross-column data consistency",
            severity="error"
        )
        self.consistency_checks = consistency_checks

    def validate(self, data: pd.DataFrame) -> Dict[str, Any]:
        """Validate consistency across columns"""
        results = []

        for check in self.consistency_checks:
            check_type = check.get('type')

            if check_type == 'date_order':
                start_col = check.get('start_date')
                end_col = check.get('end_date')

                if start_col in data.columns and end_col in data.columns:
                    start_dates = pd.to_datetime(data[start_col])
                    end_dates = pd.to_datetime(data[end_col])

                    invalid_order = (start_dates > end_dates).sum()
                    total_count = len(data.dropna(subset=[start_col, end_col]))

                    passed = invalid_order == 0

                    result = {
                        'check_type': check_type,
                        'start_column': start_col,
                        'end_column': end_col,
                        'invalid_count': int(invalid_order),
                        'total_count': int(total_count),
                        'passed': passed,
                        'message': f"Date order check: {invalid_order} records where {start_col} > {end_col}"
                    }

                    results.append(result)
                    self.results.append(result)

            elif check_type == 'sum_equals':
                sum_columns = check.get('sum_columns', [])
                total_column = check.get('total_column')
                tolerance = check.get('tolerance', 0.01)

                if all(col in data.columns for col in sum_columns + [total_column]):
                    calculated_sum = data[sum_columns].sum(axis=1)
                    actual_total = data[total_column]

                    difference = abs(calculated_sum - actual_total)
                    invalid_sums = (difference > tolerance).sum()
                    total_count = len(data.dropna(subset=sum_columns + [total_column]))

                    passed = invalid_sums == 0

                    result = {
                        'check_type': check_type,
                        'sum_columns': sum_columns,
                        'total_column': total_column,
                        'tolerance': tolerance,
                        'invalid_count': int(invalid_sums),
                        'total_count': int(total_count),
                        'passed': passed,
                        'message': f"Sum consistency: {invalid_sums} records where sum doesn't match total"
                    }

                    results.append(result)
                    self.results.append(result)

        return {
            'rule_name': self.name,
            'results': results,
            'overall_passed': all(r['passed'] for r in results)
        }


class DataValidationEngine:
    """
    Comprehensive data validation engine

    Features:
    - Built-in validation rules
    - Custom rule support
    - Great Expectations integration
    - Detailed reporting
    - Historical tracking
    """

    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize validation engine

        Args:
            config_path: Path to validation configuration file
        """
        self.config = get_config()
        self.validation_rules = []
        self.validation_history = []
        self.config_path = config_path

        # Load validation rules from config
        if config_path:
            self._load_validation_config(config_path)

    def _load_validation_config(self, config_path: str):
        """Load validation rules from configuration file"""
        try:
            with open(config_path, 'r') as f:
                config = json.load(f)

            # Parse validation rules from config
            for rule_config in config.get('validation_rules', []):
                rule = self._create_rule_from_config(rule_config)
                if rule:
                    self.add_rule(rule)

            logger.info(f"Loaded {len(self.validation_rules)} validation rules from {config_path}")

        except Exception as e:
            logger.error(f"Failed to load validation config: {e}")

    def _create_rule_from_config(self, rule_config: Dict[str, Any]) -> Optional[ValidationRule]:
        """Create validation rule from configuration"""
        rule_type = rule_config.get('type')

        if rule_type == 'completeness':
            return CompletenessRule(
                columns=rule_config.get('columns', []),
                max_null_percentage=rule_config.get('max_null_percentage', 0.05)
            )
        elif rule_type == 'uniqueness':
            return UniquenessRule(
                columns=rule_config.get('columns', []),
                allow_duplicates=rule_config.get('allow_duplicates', False)
            )
        elif rule_type == 'range':
            return RangeRule(
                column_ranges=rule_config.get('column_ranges', {})
            )
        elif rule_type == 'format':
            return FormatRule(
                column_patterns=rule_config.get('column_patterns', {})
            )
        elif rule_type == 'consistency':
            return ConsistencyRule(
                consistency_checks=rule_config.get('consistency_checks', [])
            )

        return None

    def add_rule(self, rule: ValidationRule):
        """Add validation rule"""
        self.validation_rules.append(rule)
        logger.info(f"Added validation rule: {rule.name}")

    def create_default_rules(self, table_type: str) -> None:
        """Create default validation rules for common table types"""
        if table_type == 'sales':
            # Sales table validation rules
            self.add_rule(CompletenessRule(
                columns=['transaction_id', 'customer_id', 'product_id', 'transaction_date'],
                max_null_percentage=0.0
            ))

            self.add_rule(UniquenessRule(
                columns=['transaction_id'],
                allow_duplicates=False
            ))

            self.add_rule(RangeRule({
                'quantity': {'min': 0, 'max': 1000},
                'unit_price': {'min': 0, 'max': 10000},
                'discount_rate': {'min': 0, 'max': 1}
            }))

            self.add_rule(FormatRule({
                'transaction_id': r'^TXN_\d{8}$',
                'customer_id': r'^CUST_\d{6}$',
                'product_id': r'^PROD_\d{6}$'
            }))

        elif table_type == 'customers':
            # Customer table validation rules
            self.add_rule(CompletenessRule(
                columns=['customer_id', 'first_name', 'last_name', 'email'],
                max_null_percentage=0.0
            ))

            self.add_rule(UniquenessRule(
                columns=['customer_id', 'email'],
                allow_duplicates=False
            ))

            self.add_rule(FormatRule({
                'email': r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$',
                'phone': r'^\d{3}-\d{3}-\d{4}$'
            }))

        elif table_type == 'products':
            # Product table validation rules
            self.add_rule(CompletenessRule(
                columns=['product_id', 'product_name', 'category', 'unit_price'],
                max_null_percentage=0.0
            ))

            self.add_rule(UniquenessRule(
                columns=['product_id'],
                allow_duplicates=False
            ))

            self.add_rule(RangeRule({
                'unit_price': {'min': 0, 'max': 10000},
                'unit_cost': {'min': 0, 'max': 8000},
                'weight': {'min': 0, 'max': 100}
            }))

        logger.info(f"Created default validation rules for {table_type} table")

    @log_performance()
    def validate_dataset(self, data: pd.DataFrame, dataset_name: str = "dataset") -> Dict[str, Any]:
        """
        Validate dataset against all rules

        Args:
            data: DataFrame to validate
            dataset_name: Name of the dataset

        Returns:
            Comprehensive validation report
        """
        logger.info(f"Starting validation for dataset: {dataset_name}")

        validation_start = datetime.now()
        validation_results = []

        # Run all validation rules
        for rule in self.validation_rules:
            try:
                result = rule.validate(data)
                result['execution_time'] = datetime.now()
                validation_results.append(result)

                if not result['overall_passed']:
                    logger.warning(f"Validation rule {rule.name} failed for {dataset_name}")

            except Exception as e:
                logger.error(f"Validation rule {rule.name} encountered error: {e}")
                validation_results.append({
                    'rule_name': rule.name,
                    'error': str(e),
                    'overall_passed': False
                })

        # Calculate overall statistics
        total_rules = len(validation_results)
        passed_rules = sum(1 for r in validation_results if r.get('overall_passed', False))
        failed_rules = total_rules - passed_rules

        # Create comprehensive report
        report = {
            'dataset_name': dataset_name,
            'validation_timestamp': validation_start,
            'dataset_shape': data.shape,
            'total_rules': total_rules,
            'passed_rules': passed_rules,
            'failed_rules': failed_rules,
            'overall_passed': failed_rules == 0,
            'validation_results': validation_results,
            'rule_summaries': [rule.get_summary() for rule in self.validation_rules],
            'data_summary': self._generate_data_summary(data)
        }

        # Store in validation history
        self.validation_history.append(report)

        logger.info(f"Validation completed for {dataset_name}: {passed_rules}/{total_rules} rules passed")

        return report

    def _generate_data_summary(self, data: pd.DataFrame) -> Dict[str, Any]:
        """Generate basic data summary statistics"""
        numeric_columns = data.select_dtypes(include=[np.number]).columns.tolist()
        categorical_columns = data.select_dtypes(include=['object']).columns.tolist()
        datetime_columns = data.select_dtypes(include=['datetime64']).columns.tolist()

        summary = {
            'total_rows': len(data),
            'total_columns': len(data.columns),
            'numeric_columns': len(numeric_columns),
            'categorical_columns': len(categorical_columns),
            'datetime_columns': len(datetime_columns),
            'total_null_values': data.isnull().sum().sum(),
            'null_percentage': (data.isnull().sum().sum() / (len(data) * len(data.columns))) * 100,
            'memory_usage_mb': data.memory_usage(deep=True).sum() / 1024 / 1024
        }

        # Add column-specific statistics
        column_stats = {}
        for column in data.columns:
            col_stats = {
                'dtype': str(data[column].dtype),
                'null_count': int(data[column].isnull().sum()),
                'null_percentage': float(data[column].isnull().mean() * 100)
            }

            if column in numeric_columns:
                col_stats.update({
                    'min': float(data[column].min()),
                    'max': float(data[column].max()),
                    'mean': float(data[column].mean()),
                    'std': float(data[column].std())
                })
            elif column in categorical_columns:
                col_stats.update({
                    'unique_count': int(data[column].nunique()),
                    'most_frequent': str(data[column].mode().iloc[0]) if len(data[column].mode()) > 0 else None
                })

            column_stats[column] = col_stats

        summary['column_statistics'] = column_stats

        return summary

    def validate_with_great_expectations(self, data: pd.DataFrame,
                                        expectations_config: Optional[Dict] = None) -> Dict[str, Any]:
        """
        Validate data using Great Expectations

        Args:
            data: DataFrame to validate
            expectations_config: Great Expectations configuration

        Returns:
            Validation results
        """
        if not GE_AVAILABLE:
            raise ImportError("Great Expectations not available. Install with: pip install great-expectations")

        # Create Great Expectations dataset
        ge_df = PandasDataset(data)

        # Apply default expectations if no config provided
        if expectations_config is None:
            expectations_config = self._create_default_ge_expectations(data)

        validation_results = []

        for expectation in expectations_config.get('expectations', []):
            try:
                expectation_type = expectation.get('expectation_type')
                kwargs = expectation.get('kwargs', {})

                # Execute expectation
                if hasattr(ge_df, expectation_type):
                    result = getattr(ge_df, expectation_type)(**kwargs)
                    validation_results.append({
                        'expectation_type': expectation_type,
                        'success': result.success,
                        'result': result.result
                    })

            except Exception as e:
                logger.error(f"Great Expectations validation failed: {e}")
                validation_results.append({
                    'expectation_type': expectation_type,
                    'success': False,
                    'error': str(e)
                })

        return {
            'great_expectations_results': validation_results,
            'overall_success': all(r.get('success', False) for r in validation_results)
        }

    def _create_default_ge_expectations(self, data: pd.DataFrame) -> Dict[str, Any]:
        """Create default Great Expectations expectations"""
        expectations = []

        # Basic expectations for all columns
        for column in data.columns:
            expectations.append({
                'expectation_type': 'expect_column_to_exist',
                'kwargs': {'column': column}
            })

        # Numeric column expectations
        numeric_columns = data.select_dtypes(include=[np.number]).columns
        for column in numeric_columns:
            expectations.extend([
                {
                    'expectation_type': 'expect_column_values_to_not_be_null',
                    'kwargs': {'column': column}
                },
                {
                    'expectation_type': 'expect_column_values_to_be_of_type',
                    'kwargs': {'column': column, 'type_': str(data[column].dtype)}
                }
            ])

        return {'expectations': expectations}

    def generate_validation_report(self, output_path: str = "validation_report.html"):
        """Generate HTML validation report"""
        if not self.validation_history:
            logger.warning("No validation history available for report generation")
            return

        # Get latest validation result
        latest_validation = self.validation_history[-1]

        html_content = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <title>Data Validation Report - {latest_validation['dataset_name']}</title>
            <style>
                body {{ font-family: Arial, sans-serif; margin: 20px; }}
                .header {{ background-color: #f0f0f0; padding: 20px; border-radius: 5px; }}
                .summary {{ margin: 20px 0; }}
                .rule-result {{ margin: 10px 0; padding: 10px; border: 1px solid #ddd; border-radius: 5px; }}
                .passed {{ background-color: #d4edda; }}
                .failed {{ background-color: #f8d7da; }}
                .table {{ border-collapse: collapse; width: 100%; }}
                .table th, .table td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
                .table th {{ background-color: #f2f2f2; }}
            </style>
        </head>
        <body>
            <div class="header">
                <h1>Data Validation Report</h1>
                <p><strong>Dataset:</strong> {latest_validation['dataset_name']}</p>
                <p><strong>Validation Time:</strong> {latest_validation['validation_timestamp']}</p>
                <p><strong>Dataset Shape:</strong> {latest_validation['dataset_shape']}</p>
            </div>

            <div class="summary">
                <h2>Validation Summary</h2>
                <p><strong>Total Rules:</strong> {latest_validation['total_rules']}</p>
                <p><strong>Passed Rules:</strong> {latest_validation['passed_rules']}</p>
                <p><strong>Failed Rules:</strong> {latest_validation['failed_rules']}</p>
                <p><strong>Overall Status:</strong> {'PASSED' if latest_validation['overall_passed'] else 'FAILED'}</p>
            </div>

            <div class="rules">
                <h2>Validation Rules Results</h2>
        """

        # Add rule results
        for result in latest_validation['validation_results']:
            status_class = 'passed' if result.get('overall_passed', False) else 'failed'
            html_content += f"""
                <div class="rule-result {status_class}">
                    <h3>{result['rule_name']}</h3>
                    <p><strong>Status:</strong> {'PASSED' if result.get('overall_passed', False) else 'FAILED'}</p>
                    <p><strong>Details:</strong> {json.dumps(result.get('results', []), indent=2)}</p>
                </div>
            """

        html_content += """
            </div>
        </body>
        </html>
        """

        # Write report to file
        with open(output_path, 'w') as f:
            f.write(html_content)

        logger.info(f"Validation report generated: {output_path}")

    def get_validation_trends(self, days: int = 30) -> Dict[str, Any]:
        """Get validation trends over time"""
        if len(self.validation_history) < 2:
            return {'message': 'Insufficient history for trend analysis'}

        # Filter recent validations
        cutoff_date = datetime.now() - timedelta(days=days)
        recent_validations = [
            v for v in self.validation_history
            if v['validation_timestamp'] >= cutoff_date
        ]

        if not recent_validations:
            return {'message': f'No validations in the last {days} days'}

        # Calculate trends
        trend_data = {
            'total_validations': len(recent_validations),
            'avg_pass_rate': sum(v['passed_rules'] / v['total_rules'] for v in recent_validations) / len(recent_validations),
            'trend_by_day': {}
        }

        # Group by day
        for validation in recent_validations:
            day = validation['validation_timestamp'].date()
            if day not in trend_data['trend_by_day']:
                trend_data['trend_by_day'][day] = []

            trend_data['trend_by_day'][day].append({
                'pass_rate': validation['passed_rules'] / validation['total_rules'],
                'total_rules': validation['total_rules']
            })

        return trend_data

    def save_validation_config(self, output_path: str):
        """Save current validation rules to configuration file"""
        config = {
            'validation_rules': []
        }

        for rule in self.validation_rules:
            rule_config = {
                'type': rule.name,
                'description': rule.description,
                'severity': rule.severity
            }

            # Add rule-specific configuration
            if isinstance(rule, CompletenessRule):
                rule_config.update({
                    'columns': rule.columns,
                    'max_null_percentage': rule.max_null_percentage
                })
            elif isinstance(rule, UniquenessRule):
                rule_config.update({
                    'columns': rule.columns,
                    'allow_duplicates': rule.allow_duplicates
                })
            elif isinstance(rule, RangeRule):
                rule_config.update({
                    'column_ranges': rule.column_ranges
                })
            elif isinstance(rule, FormatRule):
                rule_config.update({
                    'column_patterns': rule.column_patterns
                })
            elif isinstance(rule, ConsistencyRule):
                rule_config.update({
                    'consistency_checks': rule.consistency_checks
                })

            config['validation_rules'].append(rule_config)

        with open(output_path, 'w') as f:
            json.dump(config, f, indent=2, default=str)

        logger.info(f"Validation configuration saved to {output_path}")


# Convenience functions
def validate_sales_data(sales_df: pd.DataFrame) -> Dict[str, Any]:
    """Quick validation for sales data"""
    validator = DataValidationEngine()
    validator.create_default_rules('sales')
    return validator.validate_dataset(sales_df, 'sales_data')


def validate_customer_data(customers_df: pd.DataFrame) -> Dict[str, Any]:
    """Quick validation for customer data"""
    validator = DataValidationEngine()
    validator.create_default_rules('customers')
    return validator.validate_dataset(customers_df, 'customer_data')


def validate_product_data(products_df: pd.DataFrame) -> Dict[str, Any]:
    """Quick validation for product data"""
    validator = DataValidationEngine()
    validator.create_default_rules('products')
    return validator.validate_dataset(products_df, 'product_data')
