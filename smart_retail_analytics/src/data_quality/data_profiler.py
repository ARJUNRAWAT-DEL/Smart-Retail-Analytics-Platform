"""
Data Profiler for Smart Retail Analytics Platform
Automated data profiling and statistical analysis
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Any, Tuple
from datetime import datetime
import json
from pathlib import Path
import warnings

from ..utils.logger import get_logger, log_performance
from ..utils.config_loader import get_config

logger = get_logger(__name__)


class DataProfiler:
    """
    Comprehensive data profiler for automated data analysis

    Features:
    - Statistical analysis of all data types
    - Data distribution analysis
    - Correlation analysis
    - Missing value patterns
    - Outlier detection
    - Data quality scoring
    """

    def __init__(self):
        """Initialize data profiler"""
        self.config = get_config()
        self.profile_results = {}
        self.profile_history = []

    @log_performance()
    def profile_dataset(self, data: pd.DataFrame, dataset_name: str = "dataset") -> Dict[str, Any]:
        """
        Generate comprehensive profile for dataset

        Args:
            data: DataFrame to profile
            dataset_name: Name of the dataset

        Returns:
            Complete data profile dictionary
        """
        logger.info(f"Profiling dataset: {dataset_name}")

        profile_start = datetime.now()

        # Basic dataset information
        basic_info = self._get_basic_info(data)

        # Column-level analysis
        column_profiles = self._profile_columns(data)

        # Data quality assessment
        quality_assessment = self._assess_data_quality(data, column_profiles)

        # Statistical analysis
        statistical_analysis = self._perform_statistical_analysis(data)

        # Correlation analysis
        correlation_analysis = self._analyze_correlations(data)

        # Missing value patterns
        missing_patterns = self._analyze_missing_patterns(data)

        # Outlier analysis
        outlier_analysis = self._detect_outliers(data)

        # Data distribution analysis
        distribution_analysis = self._analyze_distributions(data)

        # Compile complete profile
        profile = {
            'dataset_name': dataset_name,
            'profile_timestamp': profile_start,
            'basic_info': basic_info,
            'column_profiles': column_profiles,
            'quality_assessment': quality_assessment,
            'statistical_analysis': statistical_analysis,
            'correlation_analysis': correlation_analysis,
            'missing_patterns': missing_patterns,
            'outlier_analysis': outlier_analysis,
            'distribution_analysis': distribution_analysis,
            'profile_duration': (datetime.now() - profile_start).total_seconds()
        }

        # Store results
        self.profile_results[dataset_name] = profile
        self.profile_history.append(profile)

        logger.info(f"Dataset profiling completed for {dataset_name} in {profile['profile_duration']:.2f}s")

        return profile

    def _get_basic_info(self, data: pd.DataFrame) -> Dict[str, Any]:
        """Get basic dataset information"""
        return {
            'shape': data.shape,
            'total_rows': len(data),
            'total_columns': len(data.columns),
            'memory_usage_mb': data.memory_usage(deep=True).sum() / 1024 / 1024,
            'dtypes_summary': data.dtypes.value_counts().to_dict(),
            'column_names': list(data.columns),
            'duplicate_rows': data.duplicated().sum(),
            'duplicate_percentage': (data.duplicated().sum() / len(data)) * 100 if len(data) > 0 else 0
        }

    def _profile_columns(self, data: pd.DataFrame) -> Dict[str, Dict[str, Any]]:
        """Profile each column individually"""
        column_profiles = {}

        for column in data.columns:
            col_data = data[column]

            # Basic column info
            profile = {
                'dtype': str(col_data.dtype),
                'non_null_count': int(col_data.count()),
                'null_count': int(col_data.isnull().sum()),
                'null_percentage': float(col_data.isnull().mean() * 100),
                'unique_count': int(col_data.nunique()),
                'unique_percentage': float(col_data.nunique() / len(col_data) * 100) if len(col_data) > 0 else 0
            }

            # Type-specific analysis
            if pd.api.types.is_numeric_dtype(col_data):
                profile.update(self._profile_numeric_column(col_data))
            elif pd.api.types.is_datetime64_any_dtype(col_data):
                profile.update(self._profile_datetime_column(col_data))
            elif pd.api.types.is_categorical_dtype(col_data) or col_data.dtype == 'object':
                profile.update(self._profile_categorical_column(col_data))
            elif pd.api.types.is_bool_dtype(col_data):
                profile.update(self._profile_boolean_column(col_data))

            column_profiles[column] = profile

        return column_profiles

    def _profile_numeric_column(self, col_data: pd.Series) -> Dict[str, Any]:
        """Profile numeric column"""
        non_null_data = col_data.dropna()

        if len(non_null_data) == 0:
            return {'error': 'No non-null values'}

        return {
            'min': float(non_null_data.min()),
            'max': float(non_null_data.max()),
            'mean': float(non_null_data.mean()),
            'median': float(non_null_data.median()),
            'mode': float(non_null_data.mode().iloc[0]) if len(non_null_data.mode()) > 0 else None,
            'std': float(non_null_data.std()),
            'var': float(non_null_data.var()),
            'skewness': float(non_null_data.skew()),
            'kurtosis': float(non_null_data.kurtosis()),
            'range': float(non_null_data.max() - non_null_data.min()),
            'iqr': float(non_null_data.quantile(0.75) - non_null_data.quantile(0.25)),
            'percentiles': {
                '1%': float(non_null_data.quantile(0.01)),
                '5%': float(non_null_data.quantile(0.05)),
                '25%': float(non_null_data.quantile(0.25)),
                '75%': float(non_null_data.quantile(0.75)),
                '95%': float(non_null_data.quantile(0.95)),
                '99%': float(non_null_data.quantile(0.99))
            },
            'zeros_count': int((non_null_data == 0).sum()),
            'zeros_percentage': float((non_null_data == 0).mean() * 100),
            'negative_count': int((non_null_data < 0).sum()),
            'negative_percentage': float((non_null_data < 0).mean() * 100),
            'infinite_count': int(np.isinf(non_null_data).sum()),
            'is_integer': bool(non_null_data.dtype in ['int64', 'int32', 'int16', 'int8']),
            'monotonic_increasing': bool(non_null_data.is_monotonic_increasing),
            'monotonic_decreasing': bool(non_null_data.is_monotonic_decreasing)
        }

    def _profile_datetime_column(self, col_data: pd.Series) -> Dict[str, Any]:
        """Profile datetime column"""
        non_null_data = col_data.dropna()

        if len(non_null_data) == 0:
            return {'error': 'No non-null values'}

        # Convert to datetime if not already
        if not pd.api.types.is_datetime64_any_dtype(non_null_data):
            try:
                non_null_data = pd.to_datetime(non_null_data)
            except:
                return {'error': 'Cannot convert to datetime'}

        return {
            'min_date': str(non_null_data.min()),
            'max_date': str(non_null_data.max()),
            'date_range_days': (non_null_data.max() - non_null_data.min()).days,
            'most_frequent_year': int(non_null_data.dt.year.mode().iloc[0]) if len(non_null_data.dt.year.mode()) > 0 else None,
            'most_frequent_month': int(non_null_data.dt.month.mode().iloc[0]) if len(non_null_data.dt.month.mode()) > 0 else None,
            'most_frequent_day': int(non_null_data.dt.day.mode().iloc[0]) if len(non_null_data.dt.day.mode()) > 0 else None,
            'most_frequent_weekday': int(non_null_data.dt.dayofweek.mode().iloc[0]) if len(non_null_data.dt.dayofweek.mode()) > 0 else None,
            'year_distribution': non_null_data.dt.year.value_counts().head(10).to_dict(),
            'month_distribution': non_null_data.dt.month.value_counts().to_dict(),
            'weekday_distribution': non_null_data.dt.dayofweek.value_counts().to_dict(),
            'has_time_component': bool(non_null_data.dt.time.nunique() > 1)
        }

    def _profile_categorical_column(self, col_data: pd.Series) -> Dict[str, Any]:
        """Profile categorical/string column"""
        non_null_data = col_data.dropna().astype(str)

        if len(non_null_data) == 0:
            return {'error': 'No non-null values'}

        value_counts = non_null_data.value_counts()

        return {
            'most_frequent_value': str(value_counts.index[0]) if len(value_counts) > 0 else None,
            'most_frequent_count': int(value_counts.iloc[0]) if len(value_counts) > 0 else 0,
            'least_frequent_value': str(value_counts.index[-1]) if len(value_counts) > 0 else None,
            'least_frequent_count': int(value_counts.iloc[-1]) if len(value_counts) > 0 else 0,
            'value_distribution': value_counts.head(20).to_dict(),
            'avg_length': float(non_null_data.str.len().mean()),
            'min_length': int(non_null_data.str.len().min()),
            'max_length': int(non_null_data.str.len().max()),
            'empty_strings_count': int((non_null_data == '').sum()),
            'whitespace_only_count': int(non_null_data.str.isspace().sum()),
            'numeric_strings_count': int(non_null_data.str.isnumeric().sum()),
            'alphabetic_strings_count': int(non_null_data.str.isalpha().sum()),
            'alphanumeric_strings_count': int(non_null_data.str.isalnum().sum()),
            'contains_email_pattern': int(non_null_data.str.contains(r'@.*\.', regex=True, na=False).sum()),
            'contains_url_pattern': int(non_null_data.str.contains(r'http[s]?://', regex=True, na=False).sum()),
            'contains_phone_pattern': int(non_null_data.str.contains(r'\d{3}-\d{3}-\d{4}', regex=True, na=False).sum())
        }

    def _profile_boolean_column(self, col_data: pd.Series) -> Dict[str, Any]:
        """Profile boolean column"""
        non_null_data = col_data.dropna()

        if len(non_null_data) == 0:
            return {'error': 'No non-null values'}

        return {
            'true_count': int(non_null_data.sum()),
            'false_count': int(len(non_null_data) - non_null_data.sum()),
            'true_percentage': float(non_null_data.mean() * 100),
            'false_percentage': float((1 - non_null_data.mean()) * 100)
        }

    def _assess_data_quality(self, data: pd.DataFrame, column_profiles: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
        """Assess overall data quality"""
        total_cells = data.shape[0] * data.shape[1]
        total_nulls = sum(prof.get('null_count', 0) for prof in column_profiles.values())

        # Calculate quality scores
        completeness_score = (1 - total_nulls / total_cells) * 100 if total_cells > 0 else 100

        # Uniqueness score (average of unique percentages for key columns)
        uniqueness_scores = [prof.get('unique_percentage', 0) for prof in column_profiles.values()]
        uniqueness_score = np.mean(uniqueness_scores) if uniqueness_scores else 0

        # Consistency score (based on data type consistency)
        consistency_issues = 0
        for col, prof in column_profiles.items():
            if prof.get('error'):
                consistency_issues += 1

        consistency_score = (1 - consistency_issues / len(column_profiles)) * 100 if column_profiles else 100

        # Overall quality score
        overall_score = (completeness_score + uniqueness_score + consistency_score) / 3

        return {
            'completeness_score': completeness_score,
            'uniqueness_score': uniqueness_score,
            'consistency_score': consistency_score,
            'overall_quality_score': overall_score,
            'quality_grade': self._get_quality_grade(overall_score),
            'total_cells': total_cells,
            'total_nulls': total_nulls,
            'null_percentage': (total_nulls / total_cells) * 100 if total_cells > 0 else 0,
            'columns_with_issues': [col for col, prof in column_profiles.items() if prof.get('error')]
        }

    def _get_quality_grade(self, score: float) -> str:
        """Convert quality score to letter grade"""
        if score >= 90:
            return 'A'
        elif score >= 80:
            return 'B'
        elif score >= 70:
            return 'C'
        elif score >= 60:
            return 'D'
        else:
            return 'F'

    def _perform_statistical_analysis(self, data: pd.DataFrame) -> Dict[str, Any]:
        """Perform statistical analysis on the dataset"""
        numeric_columns = data.select_dtypes(include=[np.number]).columns.tolist()

        if not numeric_columns:
            return {'message': 'No numeric columns for statistical analysis'}

        numeric_data = data[numeric_columns]

        return {
            'numeric_columns_count': len(numeric_columns),
            'correlation_matrix_shape': numeric_data.corr().shape,
            'highly_correlated_pairs': self._find_highly_correlated_pairs(numeric_data),
            'variance_analysis': {
                'high_variance_columns': [col for col in numeric_columns
                                        if numeric_data[col].var() > numeric_data[col].mean()],
                'low_variance_columns': [col for col in numeric_columns
                                        if numeric_data[col].var() < numeric_data[col].mean() * 0.1]
            },
            'distribution_normality': self._test_normality(numeric_data)
        }

    def _find_highly_correlated_pairs(self, numeric_data: pd.DataFrame, threshold: float = 0.8) -> List[Dict[str, Any]]:
        """Find highly correlated column pairs"""
        corr_matrix = numeric_data.corr()
        highly_correlated = []

        for i in range(len(corr_matrix.columns)):
            for j in range(i + 1, len(corr_matrix.columns)):
                corr_value = corr_matrix.iloc[i, j]
                if abs(corr_value) >= threshold:
                    highly_correlated.append({
                        'column1': corr_matrix.columns[i],
                        'column2': corr_matrix.columns[j],
                        'correlation': float(corr_value)
                    })

        return highly_correlated

    def _test_normality(self, numeric_data: pd.DataFrame) -> Dict[str, Any]:
        """Test normality of numeric columns"""
        try:
            from scipy import stats
            normality_results = {}

            for column in numeric_data.columns:
                col_data = numeric_data[column].dropna()
                if len(col_data) > 3:  # Need at least 4 data points
                    try:
                        statistic, p_value = stats.shapiro(col_data[:5000])  # Limit sample size
                        normality_results[column] = {
                            'is_normal': p_value > 0.05,
                            'p_value': float(p_value),
                            'statistic': float(statistic)
                        }
                    except:
                        normality_results[column] = {'error': 'Could not test normality'}

            return normality_results

        except ImportError:
            return {'error': 'SciPy not available for normality testing'}

    def _analyze_correlations(self, data: pd.DataFrame) -> Dict[str, Any]:
        """Analyze correlations between variables"""
        numeric_columns = data.select_dtypes(include=[np.number]).columns.tolist()

        if len(numeric_columns) < 2:
            return {'message': 'Insufficient numeric columns for correlation analysis'}

        correlation_matrix = data[numeric_columns].corr()

        return {
            'correlation_matrix': correlation_matrix.to_dict(),
            'strongest_positive_correlation': self._find_strongest_correlation(correlation_matrix, positive=True),
            'strongest_negative_correlation': self._find_strongest_correlation(correlation_matrix, positive=False),
            'average_correlation': float(correlation_matrix.values[np.triu_indices_from(correlation_matrix.values, k=1)].mean()),
            'correlation_summary': {
                'high_positive': len(correlation_matrix.values[correlation_matrix.values > 0.7]) - len(numeric_columns),
                'moderate_positive': len(correlation_matrix.values[(correlation_matrix.values > 0.3) & (correlation_matrix.values <= 0.7)]),
                'low_correlation': len(correlation_matrix.values[abs(correlation_matrix.values) <= 0.3]) - len(numeric_columns),
                'moderate_negative': len(correlation_matrix.values[(correlation_matrix.values < -0.3) & (correlation_matrix.values >= -0.7)]),
                'high_negative': len(correlation_matrix.values[correlation_matrix.values < -0.7])
            }
        }

    def _find_strongest_correlation(self, corr_matrix: pd.DataFrame, positive: bool = True) -> Optional[Dict[str, Any]]:
        """Find strongest correlation in matrix"""
        # Get upper triangle (excluding diagonal)
        mask = np.triu(np.ones_like(corr_matrix.values, dtype=bool), k=1)
        correlations = corr_matrix.values[mask]

        if len(correlations) == 0:
            return None

        if positive:
            max_corr = np.max(correlations)
            if max_corr <= 0:
                return None
        else:
            max_corr = np.min(correlations)
            if max_corr >= 0:
                return None

        # Find the position of max correlation
        positions = np.where(corr_matrix.values == max_corr)
        if len(positions[0]) > 0:
            i, j = positions[0][0], positions[1][0]
            return {
                'column1': corr_matrix.columns[i],
                'column2': corr_matrix.columns[j],
                'correlation': float(max_corr)
            }

        return None

    def _analyze_missing_patterns(self, data: pd.DataFrame) -> Dict[str, Any]:
        """Analyze missing value patterns"""
        missing_data = data.isnull()

        # Columns with missing values
        columns_with_missing = missing_data.sum()[missing_data.sum() > 0].to_dict()

        # Missing value patterns
        missing_patterns = missing_data.value_counts().head(10).to_dict()

        # Rows with missing values
        rows_with_missing = missing_data.any(axis=1).sum()

        return {
            'columns_with_missing': columns_with_missing,
            'rows_with_missing': int(rows_with_missing),
            'rows_with_missing_percentage': float(rows_with_missing / len(data) * 100) if len(data) > 0 else 0,
            'complete_rows': int(len(data) - rows_with_missing),
            'complete_rows_percentage': float((len(data) - rows_with_missing) / len(data) * 100) if len(data) > 0 else 0,
            'missing_patterns': {str(k): v for k, v in missing_patterns.items()},
            'columns_missing_together': self._find_columns_missing_together(missing_data)
        }

    def _find_columns_missing_together(self, missing_data: pd.DataFrame) -> List[Dict[str, Any]]:
        """Find columns that are often missing together"""
        missing_together = []
        columns = missing_data.columns.tolist()

        for i in range(len(columns)):
            for j in range(i + 1, len(columns)):
                col1, col2 = columns[i], columns[j]
                both_missing = (missing_data[col1] & missing_data[col2]).sum()

                if both_missing > 0:
                    total_missing = max(missing_data[col1].sum(), missing_data[col2].sum())
                    together_percentage = both_missing / total_missing if total_missing > 0 else 0

                    if together_percentage > 0.5:  # More than 50% missing together
                        missing_together.append({
                            'column1': col1,
                            'column2': col2,
                            'both_missing_count': int(both_missing),
                            'together_percentage': float(together_percentage)
                        })

        return missing_together

    def _detect_outliers(self, data: pd.DataFrame) -> Dict[str, Any]:
        """Detect outliers in numeric columns"""
        numeric_columns = data.select_dtypes(include=[np.number]).columns.tolist()

        if not numeric_columns:
            return {'message': 'No numeric columns for outlier detection'}

        outlier_analysis = {}

        for column in numeric_columns:
            col_data = data[column].dropna()

            if len(col_data) < 4:
                outlier_analysis[column] = {'error': 'Insufficient data'}
                continue

            # IQR method
            Q1 = col_data.quantile(0.25)
            Q3 = col_data.quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR

            iqr_outliers = ((col_data < lower_bound) | (col_data > upper_bound)).sum()

            # Z-score method
            z_scores = np.abs((col_data - col_data.mean()) / col_data.std())
            z_outliers = (z_scores > 3).sum()

            outlier_analysis[column] = {
                'iqr_outliers_count': int(iqr_outliers),
                'iqr_outliers_percentage': float(iqr_outliers / len(col_data) * 100),
                'iqr_lower_bound': float(lower_bound),
                'iqr_upper_bound': float(upper_bound),
                'z_score_outliers_count': int(z_outliers),
                'z_score_outliers_percentage': float(z_outliers / len(col_data) * 100),
                'extreme_values': {
                    'min_5_values': col_data.nsmallest(5).tolist(),
                    'max_5_values': col_data.nlargest(5).tolist()
                }
            }

        return outlier_analysis

    def _analyze_distributions(self, data: pd.DataFrame) -> Dict[str, Any]:
        """Analyze data distributions"""
        numeric_columns = data.select_dtypes(include=[np.number]).columns.tolist()
        categorical_columns = data.select_dtypes(include=['object']).columns.tolist()

        distribution_analysis = {
            'numeric_distributions': {},
            'categorical_distributions': {}
        }

        # Analyze numeric distributions
        for column in numeric_columns:
            col_data = data[column].dropna()

            if len(col_data) == 0:
                continue

            distribution_analysis['numeric_distributions'][column] = {
                'distribution_type': self._identify_distribution_type(col_data),
                'histogram_bins': min(50, int(np.sqrt(len(col_data)))),
                'value_range': [float(col_data.min()), float(col_data.max())],
                'concentration_in_quartiles': {
                    'q1': float((col_data <= col_data.quantile(0.25)).mean()),
                    'q2': float(((col_data > col_data.quantile(0.25)) & (col_data <= col_data.quantile(0.5))).mean()),
                    'q3': float(((col_data > col_data.quantile(0.5)) & (col_data <= col_data.quantile(0.75))).mean()),
                    'q4': float((col_data > col_data.quantile(0.75)).mean())
                }
            }

        # Analyze categorical distributions
        for column in categorical_columns:
            col_data = data[column].dropna()

            if len(col_data) == 0:
                continue

            value_counts = col_data.value_counts()

            distribution_analysis['categorical_distributions'][column] = {
                'cardinality': len(value_counts),
                'entropy': float(-np.sum((value_counts / len(col_data)) * np.log2(value_counts / len(col_data)))),
                'concentration_ratio': float(value_counts.head(5).sum() / len(col_data)),
                'distribution_evenness': float(value_counts.std() / value_counts.mean()) if value_counts.mean() > 0 else 0,
                'top_values': value_counts.head(10).to_dict()
            }

        return distribution_analysis

    def _identify_distribution_type(self, col_data: pd.Series) -> str:
        """Identify the likely distribution type of numeric data"""
        try:
            skewness = col_data.skew()
            kurtosis = col_data.kurtosis()

            if abs(skewness) < 0.5 and abs(kurtosis) < 0.5:
                return 'normal'
            elif skewness > 1:
                return 'right_skewed'
            elif skewness < -1:
                return 'left_skewed'
            elif kurtosis > 3:
                return 'heavy_tailed'
            elif kurtosis < -1:
                return 'light_tailed'
            else:
                return 'unknown'
        except:
            return 'error'

    def generate_profile_report(self, dataset_name: str, output_path: str = None) -> str:
        """Generate HTML profile report"""
        if dataset_name not in self.profile_results:
            raise ValueError(f"No profile found for dataset: {dataset_name}")

        profile = self.profile_results[dataset_name]

        if output_path is None:
            output_path = f"profile_report_{dataset_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.html"

        html_content = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <title>Data Profile Report - {dataset_name}</title>
            <style>
                body {{ font-family: Arial, sans-serif; margin: 20px; }}
                .header {{ background-color: #f0f0f0; padding: 20px; border-radius: 5px; }}
                .section {{ margin: 20px 0; padding: 15px; border: 1px solid #ddd; border-radius: 5px; }}
                .quality-score {{ font-size: 24px; font-weight: bold; }}
                .grade-A {{ color: #28a745; }}
                .grade-B {{ color: #ffc107; }}
                .grade-C {{ color: #fd7e14; }}
                .grade-D, .grade-F {{ color: #dc3545; }}
                table {{ border-collapse: collapse; width: 100%; }}
                th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
                th {{ background-color: #f2f2f2; }}
            </style>
        </head>
        <body>
            <div class="header">
                <h1>Data Profile Report: {dataset_name}</h1>
                <p><strong>Generated:</strong> {profile['profile_timestamp']}</p>
                <p><strong>Duration:</strong> {profile['profile_duration']:.2f} seconds</p>
            </div>

            <div class="section">
                <h2>Dataset Overview</h2>
                <p><strong>Shape:</strong> {profile['basic_info']['shape']}</p>
                <p><strong>Memory Usage:</strong> {profile['basic_info']['memory_usage_mb']:.2f} MB</p>
                <p><strong>Duplicate Rows:</strong> {profile['basic_info']['duplicate_rows']} ({profile['basic_info']['duplicate_percentage']:.2f}%)</p>
            </div>

            <div class="section">
                <h2>Data Quality Assessment</h2>
                <div class="quality-score grade-{profile['quality_assessment']['quality_grade']}">
                    Overall Quality Score: {profile['quality_assessment']['overall_quality_score']:.1f}/100 (Grade {profile['quality_assessment']['quality_grade']})
                </div>
                <p><strong>Completeness:</strong> {profile['quality_assessment']['completeness_score']:.1f}%</p>
                <p><strong>Uniqueness:</strong> {profile['quality_assessment']['uniqueness_score']:.1f}%</p>
                <p><strong>Consistency:</strong> {profile['quality_assessment']['consistency_score']:.1f}%</p>
            </div>

            <div class="section">
                <h2>Column Profiles</h2>
                <table>
                    <tr>
                        <th>Column</th>
                        <th>Type</th>
                        <th>Non-Null</th>
                        <th>Unique</th>
                        <th>Null %</th>
                    </tr>
        """

        # Add column information
        for col_name, col_profile in profile['column_profiles'].items():
            html_content += f"""
                    <tr>
                        <td>{col_name}</td>
                        <td>{col_profile['dtype']}</td>
                        <td>{col_profile['non_null_count']}</td>
                        <td>{col_profile['unique_count']}</td>
                        <td>{col_profile['null_percentage']:.1f}%</td>
                    </tr>
            """

        html_content += """
                </table>
            </div>
        </body>
        </html>
        """

        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(html_content)

        logger.info(f"Profile report generated: {output_path}")
        return output_path

    def compare_profiles(self, dataset1: str, dataset2: str) -> Dict[str, Any]:
        """Compare profiles of two datasets"""
        if dataset1 not in self.profile_results or dataset2 not in self.profile_results:
            raise ValueError("One or both datasets not found in profile results")

        profile1 = self.profile_results[dataset1]
        profile2 = self.profile_results[dataset2]

        comparison = {
            'dataset1': dataset1,
            'dataset2': dataset2,
            'basic_info_comparison': {
                'shape_diff': (profile2['basic_info']['shape'][0] - profile1['basic_info']['shape'][0],
                                profile2['basic_info']['shape'][1] - profile1['basic_info']['shape'][1]),
                'memory_diff_mb': profile2['basic_info']['memory_usage_mb'] - profile1['basic_info']['memory_usage_mb'],
                'columns_added': set(profile2['basic_info']['column_names']) - set(profile1['basic_info']['column_names']),
                'columns_removed': set(profile1['basic_info']['column_names']) - set(profile2['basic_info']['column_names'])
            },
            'quality_comparison': {
                'overall_score_diff': profile2['quality_assessment']['overall_quality_score'] - profile1['quality_assessment']['overall_quality_score'],
                'completeness_diff': profile2['quality_assessment']['completeness_score'] - profile1['quality_assessment']['completeness_score'],
                'uniqueness_diff': profile2['quality_assessment']['uniqueness_score'] - profile1['quality_assessment']['uniqueness_score']
            }
        }

        return comparison


# Convenience function
def profile_dataframe(df: pd.DataFrame, dataset_name: str = "dataset") -> Dict[str, Any]:
    """Quick function to profile a DataFrame"""
    profiler = DataProfiler()
    return profiler.profile_dataset(df, dataset_name)
