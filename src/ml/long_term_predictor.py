"""
Long-term Business Calendar Predictor for Smart Retail Analytics Platform
Predicts busy periods, festivals, holidays, and special occasions for 2+ months ahead
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta, date
from typing import Dict, List, Any, Tuple
import calendar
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


class LongTermPredictor:
    """AI model for long-term business calendar predictions"""
    
    def __init__(self):
        """Initialize long-term predictor"""
        try:
            self.db_manager = get_database_manager()
        except Exception as e:
            logger.error(f"Database connection failed: {e}")
            self.db_manager = None
        
        self.model_version = "v1.0.0"
        
        # Festival and special occasion data (Indian and international)
        self.special_occasions = self._load_special_occasions()
        
        # Base traffic patterns
        self.base_patterns = self._get_base_patterns()
    
    def _load_special_occasions(self) -> Dict[str, Dict]:
        """Load festival and special occasion data"""
        
        # 2024-2025 Special occasions (can be expanded)
        occasions = {
            # Major Indian Festivals
            '2024-01-14': {'name': 'Makar Sankranti', 'type': 'festival', 'impact': 'high'},
            '2024-01-26': {'name': 'Republic Day', 'type': 'national_holiday', 'impact': 'medium'},
            '2024-03-08': {'name': 'Holi', 'type': 'festival', 'impact': 'very_high'},
            '2024-03-29': {'name': 'Good Friday', 'type': 'religious', 'impact': 'medium'},
            '2024-04-14': {'name': 'Baisakhi', 'type': 'festival', 'impact': 'high'},
            '2024-08-15': {'name': 'Independence Day', 'type': 'national_holiday', 'impact': 'medium'},
            '2024-08-26': {'name': 'Janmashtami', 'type': 'festival', 'impact': 'high'},
            '2024-09-07': {'name': 'Ganesh Chaturthi', 'type': 'festival', 'impact': 'very_high'},
            '2024-10-12': {'name': 'Dussehra', 'type': 'festival', 'impact': 'very_high'},
            '2024-11-01': {'name': 'Diwali', 'type': 'festival', 'impact': 'very_high'},
            '2024-12-25': {'name': 'Christmas', 'type': 'festival', 'impact': 'very_high'},
            
            # International Occasions
            '2024-02-14': {'name': "Valentine's Day", 'type': 'commercial', 'impact': 'high'},
            '2024-05-12': {'name': "Mother's Day", 'type': 'commercial', 'impact': 'high'},
            '2024-06-16': {'name': "Father's Day", 'type': 'commercial', 'impact': 'medium'},
            '2024-10-31': {'name': 'Halloween', 'type': 'commercial', 'impact': 'medium'},
            
            # 2025 Festivals (approximate dates)
            '2025-01-14': {'name': 'Makar Sankranti', 'type': 'festival', 'impact': 'high'},
            '2025-01-26': {'name': 'Republic Day', 'type': 'national_holiday', 'impact': 'medium'},
            '2025-02-14': {'name': "Valentine's Day", 'type': 'commercial', 'impact': 'high'},
            '2025-03-14': {'name': 'Holi', 'type': 'festival', 'impact': 'very_high'},
            '2025-05-11': {'name': "Mother's Day", 'type': 'commercial', 'impact': 'high'},
            '2025-08-15': {'name': 'Independence Day', 'type': 'national_holiday', 'impact': 'medium'},
            '2025-10-20': {'name': 'Diwali', 'type': 'festival', 'impact': 'very_high'},
            '2025-12-25': {'name': 'Christmas', 'type': 'festival', 'impact': 'very_high'},
        }
        
        return occasions
    
    def _get_base_patterns(self) -> Dict[str, float]:
        """Get base traffic patterns for different day types"""
        
        # Base multipliers for different days (relative to normal weekday = 1.0)
        return {
            'monday': 0.85,
            'tuesday': 0.90,
            'wednesday': 0.95,
            'thursday': 1.05,
            'friday': 1.25,
            'saturday': 1.60,
            'sunday': 1.20,
            
            # Special occasion multipliers
            'festival_very_high': 2.2,  # Diwali, Holi, Christmas
            'festival_high': 1.8,       # Ganesh Chaturthi, Valentine's
            'festival_medium': 1.4,     # Republic Day, Mother's Day
            'commercial_high': 1.6,     # Valentine's, Mother's Day
            'commercial_medium': 1.3,   # Father's Day, Halloween
            'national_holiday': 1.2     # Republic Day, Independence Day
        }
    
    def generate_calendar_predictions(self, start_date: date, months: int) -> List[Dict[str, Any]]:
        """Generate comprehensive calendar predictions"""
        
        predictions = []
        current_date = datetime.combine(start_date, datetime.min.time())
        end_date = current_date + timedelta(days=months * 30)
        
        # Get base traffic data
        base_daily_transactions = 35  # Average from sample data
        base_daily_revenue = 1800     # Average from sample data
        
        while current_date <= end_date:
            prediction = self._predict_single_day(
                current_date, 
                base_daily_transactions, 
                base_daily_revenue
            )
            predictions.append(prediction)
            current_date += timedelta(days=1)
        
        logger.info(f"Generated {len(predictions)} daily predictions")
        return predictions
    
    def _predict_single_day(self, target_date: datetime, base_transactions: int, base_revenue: float) -> Dict[str, Any]:
        """Predict business metrics for a single day"""
        
        day_name = target_date.strftime('%A')
        date_str = target_date.strftime('%Y-%m-%d')
        
        # Start with base day-of-week pattern
        day_multiplier = self.base_patterns.get(day_name.lower(), 1.0)
        
        # Check for special occasions
        special_occasion = None
        special_multiplier = 1.0
        
        if date_str in self.special_occasions:
            occasion_data = self.special_occasions[date_str]
            special_occasion = occasion_data['name']
            impact = occasion_data['impact']
            occasion_type = occasion_data['type']
            
            # Apply special occasion multiplier
            if impact == 'very_high':
                special_multiplier = self.base_patterns['festival_very_high']
            elif impact == 'high':
                if occasion_type == 'commercial':
                    special_multiplier = self.base_patterns['commercial_high']
                else:
                    special_multiplier = self.base_patterns['festival_high']
            elif impact == 'medium':
                if occasion_type == 'national_holiday':
                    special_multiplier = self.base_patterns['national_holiday']
                else:
                    special_multiplier = self.base_patterns['festival_medium']
        
        # Check for festival preparation days (1-2 days before major festivals)
        elif self._is_festival_preparation_day(target_date):
            special_occasion = "Festival Preparation"
            special_multiplier = 1.3
        
        # Check for month-end salary days (28th-31st)
        elif target_date.day >= 28:
            special_occasion = "Month-end Shopping"
            special_multiplier = 1.2
        
        # Apply seasonal adjustments
        seasonal_multiplier = self._get_seasonal_multiplier(target_date)
        
        # Calculate final predictions
        total_multiplier = day_multiplier * special_multiplier * seasonal_multiplier
        
        predicted_transactions = int(base_transactions * total_multiplier)
        predicted_revenue = base_revenue * total_multiplier
        
        # Add some realistic variance
        np.random.seed(target_date.timetuple().tm_yday)  # Consistent randomness based on day
        variance = np.random.normal(1.0, 0.1)  # ±10% variance
        
        predicted_transactions = max(1, int(predicted_transactions * variance))
        predicted_revenue = max(100, predicted_revenue * variance)
        
        # Classify busy level
        busy_level = self._classify_busy_level(predicted_transactions)
        
        # Generate recommendations
        recommendations = self._generate_recommendations(
            target_date, busy_level, special_occasion
        )
        
        return {
            'date': target_date.date(),
            'day_name': day_name,
            'predicted_transactions': predicted_transactions,
            'predicted_revenue': round(predicted_revenue, 2),
            'busy_level': busy_level,
            'special_occasion': special_occasion,
            'day_multiplier': round(day_multiplier, 2),
            'special_multiplier': round(special_multiplier, 2),
            'seasonal_multiplier': round(seasonal_multiplier, 2),
            'total_multiplier': round(total_multiplier, 2),
            'recommendations': recommendations,
            'top_recommendation': recommendations[0] if recommendations else None
        }
    
    def _is_festival_preparation_day(self, target_date: datetime) -> bool:
        """Check if date is 1-2 days before a major festival"""
        
        for i in range(1, 3):  # Check 1-2 days ahead
            check_date = (target_date + timedelta(days=i)).strftime('%Y-%m-%d')
            if check_date in self.special_occasions:
                occasion = self.special_occasions[check_date]
                if occasion['impact'] in ['very_high', 'high'] and occasion['type'] == 'festival':
                    return True
        return False
    
    def _get_seasonal_multiplier(self, target_date: datetime) -> float:
        """Get seasonal adjustment multiplier"""
        
        month = target_date.month
        
        # Seasonal patterns (India-focused)
        if month in [10, 11, 12]:  # Festival season (Oct-Dec)
            return 1.15
        elif month in [1, 2]:      # New Year season
            return 1.05
        elif month in [3, 4]:      # Spring season
            return 1.10
        elif month in [5, 6]:      # Summer season
            return 0.95
        elif month in [7, 8, 9]:   # Monsoon season
            return 0.90
        else:
            return 1.0
    
    def _classify_busy_level(self, transactions: int) -> str:
        """Classify busy level based on predicted transactions"""
        
        if transactions >= 60:
            return "Very Busy"
        elif transactions >= 45:
            return "Moderately Busy"
        elif transactions >= 25:
            return "Normal"
        else:
            return "Quiet"
    
    def _generate_recommendations(self, target_date: datetime, busy_level: str, special_occasion: str) -> List[str]:
        """Generate business recommendations for the day"""
        
        recommendations = []
        day_name = target_date.strftime('%A')
        
        # Busy level recommendations
        if busy_level == "Very Busy":
            recommendations.extend([
                f"🔥 {day_name} will be very busy - schedule maximum staff",
                "📦 Ensure all popular items are well-stocked",
                "⚡ Prepare for longer checkout queues",
                "💰 Perfect day for premium product promotions"
            ])
        elif busy_level == "Moderately Busy":
            recommendations.extend([
                f"📈 {day_name} expected to be moderately busy",
                "👥 Schedule adequate staff for anticipated traffic",
                "🛍️ Good day for mid-range product promotions",
                "📊 Monitor real-time vs predictions"
            ])
        elif busy_level == "Normal":
            recommendations.extend([
                f"😌 {day_name} should be a normal day",
                "🎯 Focus on customer service quality",
                "📧 Good opportunity for email marketing",
                "🔄 Perfect time for inventory management"
            ])
        else:
            recommendations.extend([
                f"💤 {day_name} may be quiet",
                "📢 Consider flash sales or special promotions",
                "🧹 Good time for store maintenance and organization",
                "📚 Staff training and development opportunities"
            ])
        
        # Special occasion recommendations
        if special_occasion:
            if "Diwali" in special_occasion:
                recommendations.extend([
                    "🎆 Diwali preparation: Stock diyas, sweets, decorations",
                    "🎁 Create attractive gift packaging options",
                    "✨ Set up festive store decorations"
                ])
            elif "Valentine" in special_occasion:
                recommendations.extend([
                    "💝 Valentine's Day: Stock roses, chocolates, gifts",
                    "💕 Create romantic product displays",
                    "🎁 Offer couple discounts and gift wrapping"
                ])
            elif "Christmas" in special_occasion:
                recommendations.extend([
                    "🎄 Christmas prep: Stock decorations, gifts, treats",
                    "🎅 Set up Christmas-themed displays",
                    "🎁 Promote gift cards and wrapping services"
                ])
            elif "Holi" in special_occasion:
                recommendations.extend([
                    "🌈 Holi preparation: Stock colors, sweets, water guns",
                    "🎨 Create colorful festival displays",
                    "👕 Promote white clothing and protective gear"
                ])
            elif "Mother's Day" in special_occasion:
                recommendations.extend([
                    "👩 Mother's Day: Promote flowers, jewelry, spa items",
                    "💐 Create special mother-child displays",
                    "🎁 Offer mother's day gift packages"
                ])
            elif "Republic Day" in special_occasion or "Independence Day" in special_occasion:
                recommendations.extend([
                    "🇮🇳 National holiday: Promote patriotic items",
                    "🎌 Set up tricolor decorations",
                    "📺 Consider extended hours for celebrations"
                ])
            elif "Festival Preparation" in special_occasion:
                recommendations.extend([
                    "🎪 Festival approaching: Stock up on essentials",
                    "🛒 Customers will be shopping for celebrations",
                    "📦 Ensure fast-moving items are available"
                ])
        
        return recommendations[:6]  # Return top 6 recommendations


if __name__ == "__main__":
    # Test long-term predictor
    try:
        predictor = LongTermPredictor()
        
        # Generate predictions for next 2 months
        start = date.today()
        predictions = predictor.generate_calendar_predictions(start, 2)
        
        print("✅ Long-term predictions generated!")
        print(f"📅 Generated {len(predictions)} daily predictions")
        
        # Show sample predictions
        for pred in predictions[:10]:
            special = f" ({pred['special_occasion']})" if pred['special_occasion'] else ""
            print(f"📊 {pred['date']} ({pred['day_name']}){special}: {pred['busy_level']} - {pred['predicted_transactions']} transactions")
        
    except Exception as e:
        print(f"❌ Long-term prediction failed: {e}")
