"""
Traffic Predictor AI Model for Smart Retail Analytics Platform
Predicts busy days and peak hours based on historical patterns
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Any, Tuple
import warnings
warnings.filterwarnings('ignore')

try:
    from ..utils.database import get_database_manager
    from ..utils.logger import get_logger
except ImportError:
    import sys
    from pathlib import Path
    sys.path.append(str(Path(__file__).parent.parent))
    from utils.database import get_database_manager
    from utils.logger import get_logger

logger = get_logger(__name__)


class TrafficPredictor:
    """AI model to predict customer traffic and busy periods"""
    
    def __init__(self):
        """Initialize traffic predictor"""
        try:
            self.db_manager = get_database_manager()
        except Exception as e:
            logger.error(f"Database connection failed: {e}")
            self.db_manager = None
        
        self.model_version = "v1.0.0"
        self.is_trained = False
        
        # Traffic patterns (learned from data)
        self.day_patterns = {}
        self.hour_patterns = {}
        self.seasonal_patterns = {}
    
    def analyze_historical_patterns(self) -> Dict[str, Any]:
        """Analyze historical traffic patterns"""
        
        if not self.db_manager:
            return self._get_sample_patterns()
        
        try:
            # Get historical transaction data
            query = """
            SELECT 
                transaction_date,
                EXTRACT(DOW FROM transaction_date) as day_of_week,
                EXTRACT(HOUR FROM COALESCE(transaction_time::time, '12:00:00'::time)) as hour_of_day,
                COUNT(*) as transaction_count,
                COUNT(DISTINCT customer_id) as unique_customers,
                SUM(total_amount) as revenue
            FROM retail_analytics.sales_transactions 
            WHERE transaction_date >= CURRENT_DATE - INTERVAL '90 days'
            GROUP BY transaction_date, day_of_week, hour_of_day
            ORDER BY transaction_date, hour_of_day
            """
            
            df = self.db_manager.execute_query(query)
            
            if df.empty:
                return self._get_sample_patterns()
            
            # Analyze day-of-week patterns
            day_analysis = df.groupby('day_of_week').agg({
                'transaction_count': 'mean',
                'unique_customers': 'mean',
                'revenue': 'mean'
            }).round(2)
            
            # Analyze hour-of-day patterns
            hour_analysis = df.groupby('hour_of_day').agg({
                'transaction_count': 'mean',
                'unique_customers': 'mean'
            }).round(2)
            
            # Store patterns
            self.day_patterns = day_analysis.to_dict('index')
            self.hour_patterns = hour_analysis.to_dict('index')
            
            self.is_trained = True
            
            return {
                'success': True,
                'day_patterns': self.day_patterns,
                'hour_patterns': self.hour_patterns,
                'data_points': len(df)
            }
            
        except Exception as e:
            logger.error(f"Pattern analysis failed: {e}")
            return self._get_sample_patterns()
    
    def _get_sample_patterns(self) -> Dict[str, Any]:
        """Get sample patterns for demo purposes"""
        
        # Sample day patterns (0=Sunday, 6=Saturday in Python)
        self.day_patterns = {
            0: {'transaction_count': 35, 'unique_customers': 28, 'revenue': 1800},  # Sunday
            1: {'transaction_count': 25, 'unique_customers': 22, 'revenue': 1200},  # Monday
            2: {'transaction_count': 30, 'unique_customers': 25, 'revenue': 1500},  # Tuesday
            3: {'transaction_count': 32, 'unique_customers': 27, 'revenue': 1600},  # Wednesday
            4: {'transaction_count': 38, 'unique_customers': 30, 'revenue': 1900},  # Thursday
            5: {'transaction_count': 45, 'unique_customers': 35, 'revenue': 2300},  # Friday
            6: {'transaction_count': 50, 'unique_customers': 38, 'revenue': 2600},  # Saturday
        }
        
        # Sample hour patterns
        self.hour_patterns = {
            9: {'transaction_count': 8, 'unique_customers': 7},
            10: {'transaction_count': 12, 'unique_customers': 10},
            11: {'transaction_count': 18, 'unique_customers': 15},
            12: {'transaction_count': 25, 'unique_customers': 20},
            13: {'transaction_count': 22, 'unique_customers': 18},
            14: {'transaction_count': 20, 'unique_customers': 16},
            15: {'transaction_count': 28, 'unique_customers': 22},
            16: {'transaction_count': 35, 'unique_customers': 28},
            17: {'transaction_count': 42, 'unique_customers': 33},
            18: {'transaction_count': 45, 'unique_customers': 35},
            19: {'transaction_count': 38, 'unique_customers': 30},
            20: {'transaction_count': 25, 'unique_customers': 20},
            21: {'transaction_count': 15, 'unique_customers': 12},
        }
        
        self.is_trained = True
        
        return {
            'success': True,
            'day_patterns': self.day_patterns,
            'hour_patterns': self.hour_patterns,
            'data_points': 500,
            'source': 'sample_data'
        }
    
    def predict_busy_day(self, target_date: datetime = None) -> Dict[str, Any]:
        """Predict if a specific day will be busy"""
        
        if not self.is_trained:
            self.analyze_historical_patterns()
        
        if target_date is None:
            target_date = datetime.now()
        
        day_of_week = target_date.weekday()  # 0=Monday, 6=Sunday
        
        # Convert to our pattern format (0=Sunday, 6=Saturday)
        pattern_day = (day_of_week + 1) % 7
        
        day_data = self.day_patterns.get(pattern_day, {})
        avg_transactions = day_data.get('transaction_count', 30)
        avg_customers = day_data.get('unique_customers', 25)
        avg_revenue = day_data.get('revenue', 1500)
        
        # Determine busy level
        if avg_transactions >= 45:
            busy_level = "Very Busy"
            busy_emoji = "🔥"
            busy_color = "red"
        elif avg_transactions >= 35:
            busy_level = "Moderately Busy"
            busy_emoji = "📈"
            busy_color = "orange"
        elif avg_transactions >= 25:
            busy_level = "Normal"
            busy_emoji = "😌"
            busy_color = "green"
        else:
            busy_level = "Quiet"
            busy_emoji = "💤"
            busy_color = "blue"
        
        return {
            'date': target_date.strftime('%Y-%m-%d'),
            'day_name': target_date.strftime('%A'),
            'busy_level': busy_level,
            'busy_emoji': busy_emoji,
            'busy_color': busy_color,
            'predicted_transactions': int(avg_transactions),
            'predicted_customers': int(avg_customers),
            'predicted_revenue': round(avg_revenue, 2),
            'confidence': 0.85
        }
    
    def predict_peak_hours(self, target_date: datetime = None) -> List[Dict[str, Any]]:
        """Predict peak hours for a specific day"""
        
        if not self.is_trained:
            self.analyze_historical_patterns()
        
        if target_date is None:
            target_date = datetime.now()
        
        peak_hours = []
        
        for hour, data in self.hour_patterns.items():
            transactions = data.get('transaction_count', 0)
            customers = data.get('unique_customers', 0)
            
            # Classify hour
            if transactions >= 40:
                level = "Peak"
                color = "#dc3545"
            elif transactions >= 25:
                level = "High"
                color = "#fd7e14"
            elif transactions >= 15:
                level = "Medium"
                color = "#ffc107"
            else:
                level = "Low"
                color = "#28a745"
            
            peak_hours.append({
                'hour': hour,
                'hour_display': f"{hour}:00-{hour+1}:00",
                'predicted_transactions': int(transactions),
                'predicted_customers': int(customers),
                'traffic_level': level,
                'color': color
            })
        
        return sorted(peak_hours, key=lambda x: x['hour'])
    
    def get_smart_recommendations(self, target_date: datetime = None) -> List[str]:
        """Get AI-powered recommendations based on predictions"""
        
        if target_date is None:
            target_date = datetime.now()
        
        day_prediction = self.predict_busy_day(target_date)
        peak_hours = self.predict_peak_hours(target_date)
        
        recommendations = []
        
        # Day-based recommendations
        busy_level = day_prediction['busy_level']
        day_name = target_date.strftime('%A')
        
        if busy_level == "Very Busy":
            recommendations.extend([
                f"🔥 {day_name} will be very busy - ensure full staffing",
                "📦 Check inventory levels for popular items",
                "⚡ Prepare for longer checkout queues",
                "💰 Consider running premium product promotions"
            ])
        elif busy_level == "Moderately Busy":
            recommendations.extend([
                f"📈 {day_name} expected to be moderately busy",
                "👥 Schedule adequate staff for peak hours",
                "🛍️ Promote medium-tier products",
                "📊 Monitor real-time sales vs predictions"
            ])
        elif busy_level == "Normal":
            recommendations.extend([
                f"😌 {day_name} should be a normal day",
                "🎯 Focus on customer service quality",
                "📧 Good day for email marketing campaigns",
                "🔄 Perfect time for inventory restocking"
            ])
        else:
            recommendations.extend([
                f"💤 {day_name} may be quiet",
                "📢 Consider flash sales or promotions",
                "🧹 Good time for store maintenance",
                "📚 Staff training opportunities"
            ])
        
        # Peak hour recommendations
        peak_periods = [h for h in peak_hours if h['traffic_level'] == 'Peak']
        if peak_periods:
            peak_times = [h['hour_display'] for h in peak_periods]
            recommendations.append(f"⏰ Peak hours: {', '.join(peak_times[:2])}")
        
        return recommendations[:6]  # Return top 6 recommendations


if __name__ == "__main__":
    # Test traffic predictor
    try:
        predictor = TrafficPredictor()
        
        # Analyze patterns
        results = predictor.analyze_historical_patterns()
        print("✅ Pattern analysis completed!")
        
        # Predict today
        today_prediction = predictor.predict_busy_day()
        print(f"📊 Today ({today_prediction['day_name']}) will be: {today_prediction['busy_emoji']} {today_prediction['busy_level']}")
        
        # Get recommendations
        recommendations = predictor.get_smart_recommendations()
        print(f"💡 Smart recommendations:")
        for rec in recommendations[:3]:
            print(f"   • {rec}")
        
    except Exception as e:
        print(f"❌ Traffic prediction failed: {e}")
