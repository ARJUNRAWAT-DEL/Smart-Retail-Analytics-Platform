"""
Data Quality Monitor for Smart Retail Analytics Platform
Real-time data quality monitoring and alerting system
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Any, Callable
from datetime import datetime, timedelta
import json
from pathlib import Path
import threading
import time
import warnings

from ..utils.logger import get_logger, log_performance
from ..utils.config_loader import get_config
from ..utils.database import execute_query
from .validation_engine import DataValidationEngine
from .data_profiler import DataProfiler

logger = get_logger(__name__)


class QualityMetric:
    """Base class for quality metrics"""

    def __init__(self, name: str, description: str, threshold: float, operator: str = 'gte'):
        """
        Initialize quality metric

        Args:
            name: Metric name
            description: Metric description
            threshold: Alert threshold value
            operator: Comparison operator ('gte', 'lte', 'eq', 'ne')
        """
        self.name = name
        self.description = description
        self.threshold = threshold
        self.operator = operator
        self.history = []

    def calculate(self, data: pd.DataFrame) -> float:
        """Calculate metric value"""
        raise NotImplementedError("Subclasses must implement calculate method")

    def evaluate(self, data: pd.DataFrame) -> Dict[str, Any]:
        """Evaluate metric and check against threshold"""
        value = self.calculate(data)

        # Compare against threshold
        if self.operator == 'gte':
            passed = value >= self.threshold
        elif self.operator == 'lte':
            passed = value <= self.threshold
        elif self.operator == 'eq':
            passed = abs(value - self.threshold) < 1e-6
        elif self.operator == 'ne':
            passed = abs(value - self.threshold) >= 1e-6
        else:
            passed = True

        result = {
            'metric_name': self.name,
            'value': value,
            'threshold': self.threshold,
            'operator': self.operator,
            'passed': passed,
            'timestamp': datetime.now(),
            'deviation': abs(value - self.threshold)
        }

        self.history.append(result)
        return result


class CompletenessMetric(QualityMetric):
    """Measure data completeness (non-null percentage)"""

    def __init__(self, columns: List[str] = None, threshold: float = 95.0):
        super().__init__(
            name="completeness",
            description="Percentage of non-null values",
            threshold=threshold,
            operator='gte'
        )
        self.columns = columns

    def calculate(self, data: pd.DataFrame) -> float:
        if self.columns:
            subset_data = data[self.columns]
        else:
            subset_data = data

        total_cells = subset_data.shape[0] * subset_data.shape[1]
        if total_cells == 0:
            return 100.0

        non_null_cells = subset_data.count().sum()
        return (non_null_cells / total_cells) * 100


class UniquenessMetric(QualityMetric):
    """Measure data uniqueness"""

    def __init__(self, column: str, threshold: float = 90.0):
        super().__init__(
            name=f"uniqueness_{column}",
            description=f"Percentage of unique values in {column}",
            threshold=threshold,
            operator='gte'
        )
        self.column = column

    def calculate(self, data: pd.DataFrame) -> float:
        if self.column not in data.columns:
            return 0.0

        col_data = data[self.column].dropna()
        if len(col_data) == 0:
            return 100.0

        return (col_data.nunique() / len(col_data)) * 100


class ValidityMetric(QualityMetric):
    """Measure data validity using custom validation function"""

    def __init__(self, name: str, column: str, validation_func: Callable, threshold: float = 95.0):
        super().__init__(
            name=f"validity_{name}",
            description=f"Percentage of valid values in {column}",
            threshold=threshold,
            operator='gte'
        )
        self.column = column
        self.validation_func = validation_func

    def calculate(self, data: pd.DataFrame) -> float:
        if self.column not in data.columns:
            return 0.0

        col_data = data[self.column].dropna()
        if len(col_data) == 0:
            return 100.0

        valid_values = col_data.apply(self.validation_func)
        return (valid_values.sum() / len(valid_values)) * 100


class ConsistencyMetric(QualityMetric):
    """Measure cross-column consistency"""

    def __init__(self, name: str, consistency_func: Callable, threshold: float = 95.0):
        super().__init__(
            name=f"consistency_{name}",
            description=f"Cross-column consistency check: {name}",
            threshold=threshold,
            operator='gte'
        )
        self.consistency_func = consistency_func

    def calculate(self, data: pd.DataFrame) -> float:
        if len(data) == 0:
            return 100.0

        consistent_rows = data.apply(self.consistency_func, axis=1)
        return (consistent_rows.sum() / len(consistent_rows)) * 100


class DataQualityMonitor:
    """
    Comprehensive data quality monitoring system

    Features:
    - Real-time quality metric calculation
    - Threshold-based alerting
    - Historical tracking and trending
    - Automated quality scoring
    - Integration with validation engine
    """

    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize data quality monitor

        Args:
            config_path: Path to monitoring configuration
        """
        self.config = get_config()
        self.metrics = []
        self.monitoring_history = []
        self.alerts = []
        self.validation_engine = DataValidationEngine()
        self.data_profiler = DataProfiler()

        # Monitoring state
        self.is_monitoring = False
        self.monitoring_thread = None
        self.monitoring_interval = 300  # 5 minutes default

        # Load configuration
        if config_path:
            self._load_monitoring_config(config_path)

    def _load_monitoring_config(self, config_path: str):
        """Load monitoring configuration from file"""
        try:
            with open(config_path, 'r') as f:
                config = json.load(f)

            self.monitoring_interval = config.get('monitoring_interval', 300)

            # Load metrics configuration
            for metric_config in config.get('metrics', []):
                metric = self._create_metric_from_config(metric_config)
                if metric:
                    self.add_metric(metric)

            logger.info(f"Loaded monitoring configuration from {config_path}")

        except Exception as e:
            logger.error(f"Failed to load monitoring config: {e}")

    def _create_metric_from_config(self, metric_config: Dict[str, Any]) -> Optional[QualityMetric]:
        """Create quality metric from configuration"""
        metric_type = metric_config.get('type')

        if metric_type == 'completeness':
            return CompletenessMetric(
                columns=metric_config.get('columns'),
                threshold=metric_config.get('threshold', 95.0)
            )
        elif metric_type == 'uniqueness':
            return UniquenessMetric(
                column=metric_config.get('column'),
                threshold=metric_config.get('threshold', 90.0)
            )
        # Add more metric types as needed

        return None

    def add_metric(self, metric: QualityMetric):
        """Add quality metric to monitor"""
        self.metrics.append(metric)
        logger.info(f"Added quality metric: {metric.name}")

    def create_default_metrics(self, table_type: str):
        """Create default quality metrics for common table types"""
        if table_type == 'sales':
            self.add_metric(CompletenessMetric(
                columns=['transaction_id', 'customer_id', 'product_id'],
                threshold=99.0
            ))
            self.add_metric(UniquenessMetric('transaction_id', threshold=100.0))

        elif table_type == 'customers':
            self.add_metric(CompletenessMetric(
                columns=['customer_id', 'email'],
                threshold=95.0
            ))
            self.add_metric(UniquenessMetric('customer_id', threshold=100.0))
            self.add_metric(UniquenessMetric('email', threshold=95.0))

        elif table_type == 'products':
            self.add_metric(CompletenessMetric(
                columns=['product_id', 'product_name'],
                threshold=100.0
            ))
            self.add_metric(UniquenessMetric('product_id', threshold=100.0))

        logger.info(f"Created default metrics for {table_type} table")

    @log_performance()
    def monitor_dataset(self, data: pd.DataFrame, dataset_name: str = "dataset") -> Dict[str, Any]:
        """
        Monitor data quality for a dataset

        Args:
            data: DataFrame to monitor
            dataset_name: Name of the dataset

        Returns:
            Monitoring results
        """
        logger.info(f"Monitoring data quality for: {dataset_name}")

        monitoring_start = datetime.now()
        metric_results = []
        alerts_generated = []

        # Evaluate all metrics
        for metric in self.metrics:
            try:
                result = metric.evaluate(data)
                metric_results.append(result)

                # Generate alert if metric failed
                if not result['passed']:
                    alert = self._generate_alert(result, dataset_name)
                    alerts_generated.append(alert)
                    self.alerts.append(alert)

            except Exception as e:
                logger.error(f"Failed to evaluate metric {metric.name}: {e}")
                metric_results.append({
                    'metric_name': metric.name,
                    'error': str(e),
                    'passed': False,
                    'timestamp': datetime.now()
                })

        # Calculate overall quality score
        passed_metrics = sum(1 for r in metric_results if r.get('passed', False))
        total_metrics = len(metric_results)
        quality_score = (passed_metrics / total_metrics * 100) if total_metrics > 0 else 0

        # Run comprehensive validation
        validation_results = self.validation_engine.validate_dataset(data, dataset_name)

        # Generate data profile
        profile_results = self.data_profiler.profile_dataset(data, dataset_name)

        # Compile monitoring results
        monitoring_result = {
            'dataset_name': dataset_name,
            'monitoring_timestamp': monitoring_start,
            'dataset_shape': data.shape,
            'quality_score': quality_score,
            'quality_grade': self._get_quality_grade(quality_score),
            'metrics_evaluated': total_metrics,
            'metrics_passed': passed_metrics,
            'metrics_failed': total_metrics - passed_metrics,
            'metric_results': metric_results,
            'alerts_generated': alerts_generated,
            'validation_summary': {
                'total_rules': validation_results['total_rules'],
                'passed_rules': validation_results['passed_rules'],
                'overall_passed': validation_results['overall_passed']
            },
            'profile_summary': {
                'overall_quality_score': profile_results['quality_assessment']['overall_quality_score'],
                'completeness_score': profile_results['quality_assessment']['completeness_score'],
                'null_percentage': profile_results['quality_assessment']['null_percentage']
            },
            'monitoring_duration': (datetime.now() - monitoring_start).total_seconds()
        }

        # Store results
        self.monitoring_history.append(monitoring_result)

        # Log summary
        logger.info(f"Quality monitoring completed: Score {quality_score:.1f}%, "
                    f"{passed_metrics}/{total_metrics} metrics passed, "
                    f"{len(alerts_generated)} alerts generated")

        return monitoring_result

    def _generate_alert(self, metric_result: Dict[str, Any], dataset_name: str) -> Dict[str, Any]:
        """Generate quality alert"""
        severity = self._determine_alert_severity(metric_result['deviation'])

        alert = {
            'alert_id': f"ALERT_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{metric_result['metric_name']}",
            'timestamp': metric_result['timestamp'],
            'dataset_name': dataset_name,
            'metric_name': metric_result['metric_name'],
            'severity': severity,
            'message': f"Quality metric '{metric_result['metric_name']}' failed: "
                        f"Value {metric_result['value']:.2f} {metric_result['operator']} {metric_result['threshold']}",
            'current_value': metric_result['value'],
            'threshold': metric_result['threshold'],
            'deviation': metric_result['deviation'],
            'acknowledged': False
        }

        logger.warning(f"Quality alert generated: {alert['message']}")
        return alert

    def _determine_alert_severity(self, deviation: float) -> str:
        """Determine alert severity based on deviation from threshold"""
        if deviation >= 20:
            return 'critical'
        elif deviation >= 10:
            return 'high'
        elif deviation >= 5:
            return 'medium'
        else:
            return 'low'

    def _get_quality_grade(self, score: float) -> str:
        """Convert quality score to letter grade"""
        if score >= 95:
            return 'A+'
        elif score >= 90:
            return 'A'
        elif score >= 85:
            return 'A-'
        elif score >= 80:
            return 'B+'
        elif score >= 75:
            return 'B'
        elif score >= 70:
            return 'B-'
        elif score >= 65:
            return 'C+'
        elif score >= 60:
            return 'C'
        else:
            return 'F'

    def start_continuous_monitoring(self, data_source_func: Callable, dataset_name: str = "dataset"):
        """Start continuous monitoring of data source"""
        if self.is_monitoring:
            logger.warning("Monitoring already in progress")
            return

        self.is_monitoring = True
        self.monitoring_thread = threading.Thread(
            target=self._continuous_monitoring_loop,
            args=(data_source_func, dataset_name),
            daemon=True
        )
        self.monitoring_thread.start()

        logger.info(f"Started continuous monitoring for {dataset_name} with {self.monitoring_interval}s interval")

    def stop_continuous_monitoring(self):
        """Stop continuous monitoring"""
        self.is_monitoring = False
        if self.monitoring_thread:
            self.monitoring_thread.join(timeout=10)

        logger.info("Continuous monitoring stopped")

    def _continuous_monitoring_loop(self, data_source_func: Callable, dataset_name: str):
        """Continuous monitoring loop"""
        while self.is_monitoring:
            try:
                # Get fresh data
                data = data_source_func()

                if data is not None and not data.empty:
                    # Monitor quality
                    self.monitor_dataset(data, dataset_name)

                # Wait for next iteration
                time.sleep(self.monitoring_interval)

            except Exception as e:
                logger.error(f"Error in continuous monitoring: {e}")
                time.sleep(self.monitoring_interval)

    def get_quality_trends(self, dataset_name: str = None, days: int = 7) -> Dict[str, Any]:
        """Get quality trends over time"""
        # Filter history by dataset and time period
        cutoff_time = datetime.now() - timedelta(days=days)

        if dataset_name:
            history = [h for h in self.monitoring_history
                        if h['dataset_name'] == dataset_name and h['monitoring_timestamp'] >= cutoff_time]
        else:
            history = [h for h in self.monitoring_history
                        if h['monitoring_timestamp'] >= cutoff_time]

        if not history:
            return {'message': f'No monitoring history for the last {days} days'}

        # Calculate trends
        quality_scores = [h['quality_score'] for h in history]
        timestamps = [h['monitoring_timestamp'] for h in history]

        trend_data = {
            'total_monitoring_runs': len(history),
            'avg_quality_score': np.mean(quality_scores),
            'min_quality_score': min(quality_scores),
            'max_quality_score': max(quality_scores),
            'quality_trend': 'improving' if quality_scores[-1] > quality_scores[0] else 'declining',
            'score_variance': np.var(quality_scores),
            'monitoring_frequency': len(history) / days,
            'time_series_data': [
                {'timestamp': str(ts), 'quality_score': score}
                for ts, score in zip(timestamps, quality_scores)
            ]
        }

        return trend_data

    def get_active_alerts(self, severity: str = None) -> List[Dict[str, Any]]:
        """Get active (unacknowledged) alerts"""
        active_alerts = [alert for alert in self.alerts if not alert['acknowledged']]

        if severity:
            active_alerts = [alert for alert in active_alerts if alert['severity'] == severity]

        return active_alerts

    def acknowledge_alert(self, alert_id: str) -> bool:
        """Acknowledge an alert"""
        for alert in self.alerts:
            if alert['alert_id'] == alert_id:
                alert['acknowledged'] = True
                alert['acknowledged_timestamp'] = datetime.now()
                logger.info(f"Alert acknowledged: {alert_id}")
                return True

        return False

    def export_monitoring_results(self, output_path: str, format: str = 'json'):
        """Export monitoring results to file"""
        if format == 'json':
            with open(output_path, 'w') as f:
                json.dump(self.monitoring_history, f, indent=2, default=str)
        elif format == 'csv':
            # Convert to DataFrame for CSV export
            df_data = []
            for result in self.monitoring_history:
                row = {
                    'dataset_name': result['dataset_name'],
                    'timestamp': result['monitoring_timestamp'],
                    'quality_score': result['quality_score'],
                    'quality_grade': result['quality_grade'],
                    'metrics_passed': result['metrics_passed'],
                    'metrics_failed': result['metrics_failed'],
                    'alerts_count': len(result['alerts_generated'])
                }
                df_data.append(row)

            pd.DataFrame(df_data).to_csv(output_path, index=False)

        logger.info(f"Monitoring results exported to {output_path}")

    def generate_quality_dashboard_data(self) -> Dict[str, Any]:
        """Generate data for quality monitoring dashboard"""
        recent_results = self.monitoring_history[-10:] if self.monitoring_history else []

        dashboard_data = {
            'current_status': {
                'total_datasets_monitored': len(set(r['dataset_name'] for r in self.monitoring_history)),
                'active_alerts': len(self.get_active_alerts()),
                'last_monitoring_run': str(recent_results[-1]['monitoring_timestamp']) if recent_results else None,
                'avg_quality_score': np.mean([r['quality_score'] for r in recent_results]) if recent_results else 0
            },
            'quality_trends': [
                {
                    'timestamp': str(r['monitoring_timestamp']),
                    'dataset': r['dataset_name'],
                    'quality_score': r['quality_score'],
                    'grade': r['quality_grade']
                }
                for r in recent_results
            ],
            'alert_summary': {
                'critical': len([a for a in self.alerts if a['severity'] == 'critical' and not a['acknowledged']]),
                'high': len([a for a in self.alerts if a['severity'] == 'high' and not a['acknowledged']]),
                'medium': len([a for a in self.alerts if a['severity'] == 'medium' and not a['acknowledged']]),
                'low': len([a for a in self.alerts if a['severity'] == 'low' and not a['acknowledged']])
            },
            'metric_performance': self._get_metric_performance_summary()
        }

        return dashboard_data

    def _get_metric_performance_summary(self) -> Dict[str, Any]:
        """Get performance summary for all metrics"""
        metric_stats = {}

        for metric in self.metrics:
            if metric.history:
                values = [h['value'] for h in metric.history]
                passed_count = sum(1 for h in metric.history if h['passed'])

                metric_stats[metric.name] = {
                    'avg_value': np.mean(values),
                    'min_value': min(values),
                    'max_value': max(values),
                    'pass_rate': (passed_count / len(metric.history)) * 100,
                    'last_value': values[-1],
                    'trend': 'improving' if len(values) > 1 and values[-1] > values[0] else 'stable'
                }

        return metric_stats


# Convenience functions
def monitor_sales_data(sales_df: pd.DataFrame) -> Dict[str, Any]:
    """Quick quality monitoring for sales data"""
    monitor = DataQualityMonitor()
    monitor.create_default_metrics('sales')
    return monitor.monitor_dataset(sales_df, 'sales_data')


def monitor_customer_data(customers_df: pd.DataFrame) -> Dict[str, Any]:
    """Quick quality monitoring for customer data"""
    monitor = DataQualityMonitor()
    monitor.create_default_metrics('customers')
    return monitor.monitor_dataset(customers_df, 'customer_data')
