"""
Anomaly Detection for Smart Retail Analytics Platform
Detects fraud, unusual transactions, and system anomalies using multiple algorithms
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.preprocessing import StandardScaler, RobustScaler, LabelEncoder
from sklearn.decomposition import PCA
from sklearn.cluster import DBSCAN
from sklearn.metrics import classification_report, confusion_matrix
from typing import Dict, List, Optional, Tuple, Any
import joblib
from datetime import datetime, timedelta
import warnings

from ..utils.logger import get_logger, log_performance
from ..utils.config_loader import get_ml_config
from ..utils.database import execute_query

logger = get_logger(__name__)
warnings.filterwarnings('ignore')


class AnomalyDetector:
    """
    Advanced anomaly detection system for retail analytics

    Detects:
    - Fraudulent transactions
    - Unusual customer behavior
    - Inventory anomalies
    - System performance issues
    """

    def __init__(self, contamination: float = 0.1, algorithm: str = 'isolation_forest'):
        """
        Initialize anomaly detector

        Args:
            contamination: Expected proportion of outliers in the data
            algorithm: Anomaly detection algorithm ('isolation_forest', 'one_class_svm', 'dbscan')
        """
        self.contamination = contamination
        self.algorithm = algorithm
        self.models = {}
        self.scalers = {}
        self.feature_columns = {}
        self.config = get_ml_config()

        # Initialize models
        self._initialize_models()

    def _initialize_models(self):
        """Initialize anomaly detection models"""
        if self.algorithm == 'isolation_forest':
            self.models['transaction'] = IsolationForest(
                contamination=self.contamination,
                random_state=self.config.random_state,
                n_estimators=100
            )
        elif self.algorithm == 'one_class_svm':
            self.models['transaction'] = OneClassSVM(nu=self.contamination)
        elif self.algorithm == 'dbscan':
            self.models['transaction'] = DBSCAN(eps=0.5, min_samples=5)

        # Initialize scalers
        self.scalers['transaction'] = RobustScaler()
        self.scalers['customer'] = StandardScaler()
        self.scalers['inventory'] = StandardScaler()

    @log_performance()
    def prepare_transaction_features(self, sales_df: pd.DataFrame) -> pd.DataFrame:
        """
        Prepare features for transaction anomaly detection

        Args:
            sales_df: Sales transaction data

        Returns:
            DataFrame with features for anomaly detection
        """
        logger.info("Preparing transaction features for anomaly detection")

        try:
            features_df = sales_df.copy()

            # Ensure datetime column
            if 'transaction_date' in features_df.columns:
                features_df['transaction_date'] = pd.to_datetime(features_df['transaction_date'])

            # Basic transaction features (ensure numeric)
            numeric_features = []

            # Quantity features
            if 'quantity' in features_df.columns:
                features_df['quantity'] = pd.to_numeric(features_df['quantity'], errors='coerce').fillna(0)
                numeric_features.append('quantity')

            # Price features
            if 'unit_price' in features_df.columns:
                features_df['unit_price'] = pd.to_numeric(features_df['unit_price'], errors='coerce').fillna(0)
                numeric_features.append('unit_price')

            if 'final_total' in features_df.columns:
                features_df['final_total'] = pd.to_numeric(features_df['final_total'], errors='coerce').fillna(0)
                numeric_features.append('final_total')
            elif 'item_total' in features_df.columns:
                features_df['final_total'] = pd.to_numeric(features_df['item_total'], errors='coerce').fillna(0)
                numeric_features.append('final_total')

            # Discount features
            if 'discount_rate' in features_df.columns:
                features_df['discount_rate'] = pd.to_numeric(features_df['discount_rate'], errors='coerce').fillna(0)
                numeric_features.append('discount_rate')

            if 'discount_amount' in features_df.columns:
                features_df['discount_amount'] = pd.to_numeric(features_df['discount_amount'], errors='coerce').fillna(0)
                numeric_features.append('discount_amount')

            # Calculate derived features
            if 'final_total' in features_df.columns and 'quantity' in features_df.columns:
                # Avoid division by zero
                features_df['avg_price_per_item'] = features_df['final_total'] / features_df['quantity'].replace(0, 1)
                numeric_features.append('avg_price_per_item')

            # Time-based features
            if 'transaction_date' in features_df.columns:
                features_df['hour'] = features_df['transaction_date'].dt.hour
                features_df['day_of_week'] = features_df['transaction_date'].dt.dayofweek
                features_df['day_of_month'] = features_df['transaction_date'].dt.day
                features_df['month'] = features_df['transaction_date'].dt.month

                numeric_features.extend(['hour', 'day_of_week', 'day_of_month', 'month'])

            # Categorical features - encode properly
            categorical_columns = ['payment_method', 'category', 'store_id']

            for col in categorical_columns:
                if col in features_df.columns:
                    # Use label encoding for categorical variables
                    le = LabelEncoder()
                    # Fill NaN values and convert to string first
                    features_df[col] = features_df[col].fillna('Unknown').astype(str)
                    features_df[f'{col}_encoded'] = le.fit_transform(features_df[col])
                    numeric_features.append(f'{col}_encoded')

            # Customer and product frequency features
            if 'customer_id' in features_df.columns:
                customer_freq = features_df['customer_id'].value_counts()
                features_df['customer_frequency'] = features_df['customer_id'].map(customer_freq).fillna(0)
                numeric_features.append('customer_frequency')

            if 'product_id' in features_df.columns:
                product_freq = features_df['product_id'].value_counts()
                features_df['product_frequency'] = features_df['product_id'].map(product_freq).fillna(0)
                numeric_features.append('product_frequency')

            # Statistical features based on customer behavior
            if 'customer_id' in features_df.columns and 'final_total' in features_df.columns:
                customer_stats = features_df.groupby('customer_id')['final_total'].agg(['mean', 'std']).reset_index()
                customer_stats.columns = ['customer_id', 'customer_avg_spend', 'customer_spend_std']
                customer_stats['customer_spend_std'] = customer_stats['customer_spend_std'].fillna(0)

                features_df = features_df.merge(customer_stats, on='customer_id', how='left')

                # Calculate deviation from customer's normal behavior
                features_df['spend_deviation'] = abs(features_df['final_total'] - features_df['customer_avg_spend'])

                numeric_features.extend(['customer_avg_spend', 'customer_spend_std', 'spend_deviation'])

            # Select only numeric features for anomaly detection
            feature_cols = [col for col in numeric_features if col in features_df.columns]

            # Ensure all selected features are numeric
            for col in feature_cols:
                features_df[col] = pd.to_numeric(features_df[col], errors='coerce').fillna(0)

            # Add transaction_id for tracking
            if 'transaction_id' in features_df.columns:
                feature_cols.insert(0, 'transaction_id')

            result_df = features_df[feature_cols].copy()

            logger.info(f"Prepared {len(feature_cols)-1} features for {len(result_df)} transactions")
            return result_df

        except Exception as e:
            logger.error(f"Failed to prepare transaction features: {e}")
            raise

    def prepare_customer_features(self, customer_df: pd.DataFrame,
                                sales_df: pd.DataFrame) -> pd.DataFrame:
        """
        Prepare features for customer behavior anomaly detection

        Args:
            customer_df: Customer data
            sales_df: Sales transaction data

        Returns:
            Feature matrix for customer anomaly detection
        """
        logger.info("Preparing customer features for anomaly detection")

        # Calculate RFM features
        current_date = datetime.now()

        # Ensure transaction_date is datetime
        sales_df = sales_df.copy()
        sales_df['transaction_date'] = pd.to_datetime(sales_df['transaction_date'])

        customer_features = sales_df.groupby('customer_id').agg({
            'transaction_date': lambda x: (current_date - x.max()).days,  # Recency
            'transaction_id': 'nunique',  # Frequency
            'final_total': 'sum',  # Monetary
            'quantity': 'sum',  # Total items purchased
            'discount_rate': 'mean',  # Average discount used
        }).reset_index()

        customer_features.columns = [
            'customer_id', 'recency_days', 'frequency', 'monetary_value',
            'total_items', 'avg_discount'
        ]

        # Additional behavioral features
        transaction_patterns = sales_df.groupby('customer_id').agg({
            'transaction_date': lambda x: x.dt.hour.std(),  # Time consistency
            'category': lambda x: x.nunique(),  # Category diversity
            'store_id': lambda x: x.nunique(),  # Store loyalty
        }).reset_index()

        transaction_patterns.columns = [
            'customer_id', 'time_pattern_std', 'category_diversity', 'store_diversity'
        ]

        # Merge features
        customer_features = customer_features.merge(
            transaction_patterns, on='customer_id', how='left'
        )

        # Calculate derived features
        customer_features['avg_transaction_value'] = (
            customer_features['monetary_value'] / customer_features['frequency']
        )

        customer_features['items_per_transaction'] = (
            customer_features['total_items'] / customer_features['frequency']
        )

        # Store feature columns
        feature_cols = [col for col in customer_features.columns if col != 'customer_id']
        self.feature_columns['customer'] = feature_cols

        logger.info(f"Prepared {len(feature_cols)} features for {len(customer_features)} customers")
        return customer_features

    @log_performance()
    def fit_transaction_anomalies(self, transaction_features: pd.DataFrame) -> 'AnomalyDetector':
        """
        Train anomaly detection model on transaction data

        Args:
            transaction_features: Prepared transaction features

        Returns:
            Self for method chaining
        """
        logger.info("Training transaction anomaly detection model")

        # Prepare feature matrix
        feature_cols = self.feature_columns['transaction']
        X = transaction_features[feature_cols].fillna(0)

        # Scale features
        X_scaled = self.scalers['transaction'].fit_transform(X)

        # Train model
        if self.algorithm == 'dbscan':
            # DBSCAN doesn't have a fit method, we'll use it directly in predict
            pass
        else:
            self.models['transaction'].fit(X_scaled)

        logger.info("Transaction anomaly detection model trained successfully")
        return self

    def fit_customer_anomalies(self, customer_features: pd.DataFrame) -> 'AnomalyDetector':
        """
        Train anomaly detection model on customer behavior data

        Args:
            customer_features: Prepared customer features

        Returns:
            Self for method chaining
        """
        logger.info("Training customer anomaly detection model")

        # Initialize customer model if not exists
        if 'customer' not in self.models:
            if self.algorithm == 'isolation_forest':
                self.models['customer'] = IsolationForest(
                    contamination=self.contamination,
                    random_state=self.config.random_state
                )

        # Prepare feature matrix
        feature_cols = self.feature_columns['customer']
        X = customer_features[feature_cols].fillna(0)

        # Scale features
        X_scaled = self.scalers['customer'].fit_transform(X)

        # Train model
        if self.algorithm != 'dbscan':
            self.models['customer'].fit(X_scaled)

        logger.info("Customer anomaly detection model trained successfully")
        return self

    @log_performance()
    def detect_transaction_anomalies(self, features_df: pd.DataFrame) -> pd.DataFrame:
        """
        Detect anomalies in transaction data

        Args:
            features_df: Features prepared for anomaly detection

        Returns:
            DataFrame with anomaly predictions and scores
        """
        logger.info("Detecting transaction anomalies")

        try:
            if self.transaction_model is None:
                raise ValueError("Transaction anomaly model not trained. Run fit_transaction_anomalies first.")

            # Prepare features for prediction (exclude transaction_id if present)
            feature_columns = [col for col in features_df.columns if col != 'transaction_id']
            X = features_df[feature_columns].copy()

            # Ensure all features are numeric and handle any remaining issues
            for col in X.columns:
                X[col] = pd.to_numeric(X[col], errors='coerce').fillna(0)

            # Make predictions
            anomaly_predictions = self.transaction_model.predict(X)
            anomaly_scores = self.transaction_model.decision_function(X)

            # Create results DataFrame
            results = features_df.copy()
            results['is_anomaly'] = anomaly_predictions == -1  # Isolation Forest uses -1 for anomalies
            results['anomaly_score'] = anomaly_scores

            # Add confidence level
            score_percentiles = np.percentile(np.abs(anomaly_scores), [25, 75])
            results['confidence_level'] = pd.cut(
                np.abs(results['anomaly_score']),
                bins=[-np.inf, score_percentiles[0], score_percentiles[1], np.inf],
                labels=['Low', 'Medium', 'High']
            )

            anomaly_count = results['is_anomaly'].sum()
            logger.info(f"Detected {anomaly_count} anomalies out of {len(results)} transactions")

            return results

        except Exception as e:
            logger.error(f"Failed to detect transaction anomalies: {e}")
            # Return a safe fallback result
            results = features_df.copy()
            results['is_anomaly'] = False
            results['anomaly_score'] = 0.0
            results['confidence_level'] = 'Low'
            return results

    def detect_customer_anomalies(self, customer_features: pd.DataFrame) -> pd.DataFrame:
        """
        Detect anomalies in customer behavior

        Args:
            customer_features: Prepared customer features

        Returns:
            DataFrame with customer anomaly information
        """
        logger.info("Detecting customer behavior anomalies")

        # Prepare feature matrix
        feature_cols = self.feature_columns['customer']
        X = customer_features[feature_cols].fillna(0)

        # Scale features
        X_scaled = self.scalers['customer'].transform(X)

        # Predict anomalies
        predictions = self.models['customer'].predict(X_scaled)

        # Get anomaly scores
        if hasattr(self.models['customer'], 'decision_function'):
            anomaly_scores = self.models['customer'].decision_function(X_scaled)
        else:
            anomaly_scores = predictions

        # Create results DataFrame
        results = customer_features[['customer_id']].copy()
        results['anomaly_score'] = anomaly_scores
        results['is_anomaly'] = (predictions == -1)
        results['anomaly_probability'] = self._calculate_anomaly_probability(anomaly_scores)

        anomaly_count = results['is_anomaly'].sum()
        logger.info(f"Detected {anomaly_count} customer anomalies out of {len(results)} customers")

        return results

    def _calculate_anomaly_probability(self, scores: np.ndarray) -> np.ndarray:
        """Convert anomaly scores to probabilities"""
        # Normalize scores to [0, 1] range
        min_score, max_score = scores.min(), scores.max()
        if max_score == min_score:
            return np.ones_like(scores) * 0.5

        normalized = (scores - min_score) / (max_score - min_score)

        # For isolation forest, lower scores indicate anomalies
        if self.algorithm == 'isolation_forest':
            return 1 - normalized
        else:
            return normalized

    def _identify_anomaly_reasons(self, features_df: pd.DataFrame,
                                X: np.ndarray, feature_cols: List[str]) -> List[str]:
        """
        Identify reasons for anomalies based on feature values

        Args:
            features_df: Original feature DataFrame
            X: Scaled feature matrix
            feature_cols: List of feature column names

        Returns:
            List of anomaly reasons for each row
        """
        reasons = []

        # Calculate feature statistics
        feature_means = X.mean(axis=0)
        feature_stds = X.std(axis=0)

        for i, row in enumerate(X):
            row_reasons = []

            for j, (feature_name, value) in enumerate(zip(feature_cols, row)):
                # Check if feature value is extreme (beyond 2 standard deviations)
                z_score = abs((value - feature_means[j]) / (feature_stds[j] + 1e-8))

                if z_score > 2:
                    if 'total' in feature_name.lower() or 'sum' in feature_name.lower():
                        if value > feature_means[j]:
                            row_reasons.append(f"High {feature_name}")
                        else:
                            row_reasons.append(f"Low {feature_name}")
                    elif 'count' in feature_name.lower():
                        if value > feature_means[j]:
                            row_reasons.append(f"Unusual {feature_name}")
                    elif 'time' in feature_name.lower() or 'hour' in feature_name.lower():
                        row_reasons.append(f"Unusual timing ({feature_name})")
                    elif 'discount' in feature_name.lower():
                        if value > feature_means[j]:
                            row_reasons.append("High discount usage")

            reasons.append("; ".join(row_reasons) if row_reasons else "Multiple factors")

        return reasons

    def get_anomaly_summary(self, anomaly_results: pd.DataFrame) -> Dict[str, Any]:
        """
        Generate summary statistics for detected anomalies

        Args:
            anomaly_results: Results from anomaly detection

        Returns:
            Summary statistics dictionary
        """
        total_records = len(anomaly_results)
        total_anomalies = anomaly_results['is_anomaly'].sum()
        anomaly_rate = total_anomalies / total_records if total_records > 0 else 0

        summary = {
            'total_records': total_records,
            'total_anomalies': int(total_anomalies),
            'anomaly_rate': round(anomaly_rate, 4),
            'avg_anomaly_score': round(anomaly_results['anomaly_score'].mean(), 4),
            'max_anomaly_score': round(anomaly_results['anomaly_score'].max(), 4),
            'min_anomaly_score': round(anomaly_results['anomaly_score'].min(), 4)
        }

        # Top anomaly reasons
        if 'anomaly_reasons' in anomaly_results.columns:
            anomaly_subset = anomaly_results[anomaly_results['is_anomaly'] == True]
            if len(anomaly_subset) > 0:
                reason_counts = {}
                for reasons in anomaly_subset['anomaly_reasons']:
                    for reason in str(reasons).split(';'):
                        reason = reason.strip()
                        if reason and reason != 'Multiple factors':
                            reason_counts[reason] = reason_counts.get(reason, 0) + 1

                summary['top_anomaly_reasons'] = dict(
                    sorted(reason_counts.items(), key=lambda x: x[1], reverse=True)[:5]
                )

        return summary

    def save_model(self, filepath: str):
        """Save trained models and scalers"""
        model_data = {
            'models': self.models,
            'scalers': self.scalers,
            'feature_columns': self.feature_columns,
            'contamination': self.contamination,
            'algorithm': self.algorithm
        }

        joblib.dump(model_data, filepath)
        logger.info(f"Anomaly detection models saved to {filepath}")

    def load_model(self, filepath: str):
        """Load trained models and scalers"""
        model_data = joblib.load(filepath)

        self.models = model_data['models']
        self.scalers = model_data['scalers']
        self.feature_columns = model_data['feature_columns']
        self.contamination = model_data['contamination']
        self.algorithm = model_data['algorithm']

        logger.info(f"Anomaly detection models loaded from {filepath}")


# Convenience function for real-time anomaly detection
def detect_real_time_anomalies(transaction_data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Detect anomalies in real-time transaction data

    Args:
        transaction_data: Single transaction data dictionary

    Returns:
        Anomaly detection results
    """
    try:
        # Load pre-trained model (in production, this would be cached)
        detector = AnomalyDetector()
        # detector.load_model("models/anomaly_detector.pkl")  # Uncomment when model exists

        # Convert single transaction to DataFrame
        df = pd.DataFrame([transaction_data])

        # Prepare features
        features = detector.prepare_transaction_features(df)

        # Detect anomalies
        results = detector.detect_transaction_anomalies(features)

        if len(results) > 0:
            result = results.iloc[0]
            return {
                'is_anomaly': bool(result['is_anomaly']),
                'anomaly_score': float(result['anomaly_score']),
                'anomaly_probability': float(result['anomaly_probability']),
                'reasons': result.get('anomaly_reasons', 'Unknown')
            }
        else:
            return {'is_anomaly': False, 'anomaly_score': 0.0}

    except Exception as e:
        logger.error(f"Real-time anomaly detection failed: {e}")
        return {'is_anomaly': False, 'error': str(e)}
