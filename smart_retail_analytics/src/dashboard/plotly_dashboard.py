"""
Interactive Plotly Dash Dashboard for Smart Retail Analytics Platform
Real-time interactive visualizations and analytics dashboard
"""

import dash
from dash import dcc, html, Input, Output, State, callback_context
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional
import json

from ..utils.logger import get_logger
from ..utils.config_loader import get_config
from ..utils.database import execute_query
from ..ml.customer_segmentation import CustomerSegmentation
from ..ml.demand_forecasting import DemandForecaster
from ..ml.anomaly_detection import AnomalyDetector
from ..data_quality.quality_monitor import DataQualityMonitor

logger = get_logger(__name__)


class SmartRetailDashboard:
    """
    Comprehensive interactive dashboard for Smart Retail Analytics

    Features:
    - Real-time KPI monitoring
    - Interactive ML model results
    - Data quality dashboards
    - Sales analytics visualizations
    - Customer segmentation views
    - Demand forecasting charts
    """

    def __init__(self, debug: bool = False):
        """
        Initialize Smart Retail Dashboard

        Args:
            debug: Enable debug mode for development
        """
        self.config = get_config()
        self.debug = debug

        # Initialize Dash app
        self.app = dash.Dash(
            __name__,
            external_stylesheets=[
                'https://codepen.io/chriddyp/pen/bWLwgP.css',
                'https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.0.0/css/all.min.css'
            ],
            suppress_callback_exceptions=True
        )

        # Dashboard data cache
        self.data_cache = {}
        self.last_update = {}

        # Setup layout and callbacks
        self._setup_layout()
        self._register_callbacks()

        logger.info("Smart Retail Dashboard initialized")

    def _setup_layout(self):
        """Setup the main dashboard layout"""
        self.app.layout = html.Div([
            # Header
            html.Div([
                html.H1("🏪 Smart Retail Analytics Dashboard",
                        className="dashboard-title"),
                html.Div([
                    html.Span(f"Last Updated: ", className="update-label"),
                    html.Span(id="last-update-time", className="update-time"),
                    html.Button("🔄 Refresh", id="refresh-btn",
                                className="refresh-button")
                ], className="header-controls")
            ], className="dashboard-header"),

            # Navigation Tabs
            dcc.Tabs(id="main-tabs", value="overview", children=[
                dcc.Tab(label="📊 Overview", value="overview"),
                dcc.Tab(label="💰 Sales Analytics", value="sales"),
                dcc.Tab(label="👥 Customer Insights", value="customers"),
                dcc.Tab(label="🔮 Forecasting", value="forecasting"),
                dcc.Tab(label="⚠️ Quality Monitor", value="quality"),
                dcc.Tab(label="🤖 ML Models", value="models")
            ]),

            # Main Content Area
            html.Div(id="tab-content", className="tab-content"),

            # Hidden divs for data storage
            html.Div(id="data-store", style={"display": "none"}),

            # Auto-refresh interval
            dcc.Interval(
                id='interval-component',
                interval=30*1000,  # Update every 30 seconds
                n_intervals=0
            )
        ], className="dashboard-container")

    def _register_callbacks(self):
        """Register all dashboard callbacks"""

        @self.app.callback(
            Output("tab-content", "children"),
            [Input("main-tabs", "value")]
        )
        def render_tab_content(active_tab):
            if active_tab == "overview":
                return self._create_overview_layout()
            elif active_tab == "sales":
                return self._create_sales_layout()
            elif active_tab == "customers":
                return self._create_customers_layout()
            elif active_tab == "forecasting":
                return self._create_forecasting_layout()
            elif active_tab == "quality":
                return self._create_quality_layout()
            elif active_tab == "models":
                return self._create_models_layout()

            return html.Div("Content not available")

        @self.app.callback(
            [Output("last-update-time", "children"),
            Output("data-store", "children")],
            [Input("interval-component", "n_intervals"),
            Input("refresh-btn", "n_clicks")]
        )
        def update_data(n_intervals, n_clicks):
            current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

            # Update data cache
            self._refresh_data_cache()

            return current_time, ""

        # KPI Cards callbacks
        @self.app.callback(
            [Output("total-revenue-card", "children"),
            Output("total-customers-card", "children"),
            Output("total-transactions-card", "children"),
            Output("avg-order-value-card", "children")],
            [Input("data-store", "children")]
        )
        def update_kpi_cards(data_trigger):
            return self._get_kpi_values()

        # Sales trend chart callback
        @self.app.callback(
            Output("sales-trend-chart", "figure"),
            [Input("data-store", "children"),
            Input("sales-period-dropdown", "value")]
        )
        def update_sales_trend(data_trigger, period):
            return self._create_sales_trend_chart(period)

        # Customer segmentation chart callback
        @self.app.callback(
            Output("customer-segments-chart", "figure"),
            [Input("data-store", "children")]
        )
        def update_customer_segments(data_trigger):
            return self._create_customer_segments_chart()

        # Quality monitoring charts callback
        @self.app.callback(
            [Output("quality-score-gauge", "figure"),
            Output("quality-trends-chart", "figure")],
            [Input("data-store", "children")]
        )
        def update_quality_charts(data_trigger):
            gauge_fig = self._create_quality_gauge()
            trends_fig = self._create_quality_trends_chart()
            return gauge_fig, trends_fig

    def _create_overview_layout(self):
        """Create overview dashboard layout"""
        return html.Div([
            # KPI Cards Row
            html.Div([
                html.Div([
                    html.H3("💰 Total Revenue"),
                    html.H2(id="total-revenue-card", className="kpi-value")
                ], className="kpi-card"),

                html.Div([
                    html.H3("👥 Total Customers"),
                    html.H2(id="total-customers-card", className="kpi-value")
                ], className="kpi-card"),

                html.Div([
                    html.H3("🛒 Transactions"),
                    html.H2(id="total-transactions-card", className="kpi-value")
                ], className="kpi-card"),

                html.Div([
                    html.H3("📊 Avg Order Value"),
                    html.H2(id="avg-order-value-card", className="kpi-value")
                ], className="kpi-card")
            ], className="kpi-row"),

            # Charts Row
            html.Div([
                html.Div([
                    html.H3("📈 Sales Trend"),
                    dcc.Dropdown(
                        id="sales-period-dropdown",
                        options=[
                            {"label": "Last 7 Days", "value": "7d"},
                            {"label": "Last 30 Days", "value": "30d"},
                            {"label": "Last 90 Days", "value": "90d"}
                        ],
                        value="30d",
                        className="period-dropdown"
                    ),
                    dcc.Graph(id="sales-trend-chart")
                ], className="chart-container"),

                html.Div([
                    html.H3("🎯 Customer Segments"),
                    dcc.Graph(id="customer-segments-chart")
                ], className="chart-container")
            ], className="charts-row"),

            # Real-time Metrics Row
            html.Div([
                html.Div([
                    html.H3("⚡ Real-time Metrics"),
                    html.Div(id="realtime-metrics", className="metrics-grid")
                ], className="realtime-section")
            ])
        ])

    def _create_sales_layout(self):
        """Create sales analytics layout"""
        return html.Div([
            html.H2("💰 Sales Analytics Dashboard"),

            # Sales Filters
            html.Div([
                html.Div([
                    html.Label("Date Range:"),
                    dcc.DatePickerRange(
                        id="sales-date-range",
                        start_date=datetime.now() - timedelta(days=30),
                        end_date=datetime.now(),
                        display_format="YYYY-MM-DD"
                    )
                ], className="filter-item"),

                html.Div([
                    html.Label("Store:"),
                    dcc.Dropdown(
                        id="store-filter",
                        options=[{"label": "All Stores", "value": "all"}],
                        value="all",
                        multi=True
                    )
                ], className="filter-item")
            ], className="filters-row"),

            # Sales Charts
            html.Div([
                html.Div([
                    dcc.Graph(id="revenue-by-category-chart")
                ], className="chart-half"),

                html.Div([
                    dcc.Graph(id="sales-by-hour-chart")
                ], className="chart-half")
            ], className="charts-row"),

            html.Div([
                html.Div([
                    dcc.Graph(id="top-products-chart")
                ], className="chart-half"),

                html.Div([
                    dcc.Graph(id="sales-growth-chart")
                ], className="chart-half")
            ], className="charts-row")
        ])

    def _create_customers_layout(self):
        """Create customer insights layout"""
        return html.Div([
            html.H2("👥 Customer Insights Dashboard"),

            # Customer Metrics
            html.Div([
                html.Div([
                    html.H4("Customer Segments Distribution"),
                    dcc.Graph(id="customer-segments-pie")
                ], className="chart-half"),

                html.Div([
                    html.H4("Customer Lifetime Value"),
                    dcc.Graph(id="clv-distribution")
                ], className="chart-half")
            ], className="charts-row"),

            html.Div([
                html.Div([
                    html.H4("RFM Analysis"),
                    dcc.Graph(id="rfm-scatter")
                ], className="chart-half"),

                html.Div([
                    html.H4("Churn Risk Analysis"),
                    dcc.Graph(id="churn-risk-chart")
                ], className="chart-half")
            ], className="charts-row")
        ])

    def _create_forecasting_layout(self):
        """Create demand forecasting layout"""
        return html.Div([
            html.H2("🔮 Demand Forecasting Dashboard"),

            # Forecasting Controls
            html.Div([
                html.Div([
                    html.Label("Product/Category:"),
                    dcc.Dropdown(
                        id="forecast-product-dropdown",
                        options=[{"label": "All Products", "value": "all"}],
                        value="all"
                    )
                ], className="filter-item"),

                html.Div([
                    html.Label("Forecast Horizon:"),
                    dcc.Slider(
                        id="forecast-horizon-slider",
                        min=7, max=90, step=7, value=30,
                        marks={7: "1W", 30: "1M", 60: "2M", 90: "3M"}
                    )
                ], className="filter-item")
            ], className="filters-row"),

            # Forecast Charts
            html.Div([
                html.Div([
                    dcc.Graph(id="demand-forecast-chart")
                ], className="chart-full")
            ]),

            html.Div([
                html.Div([
                    dcc.Graph(id="forecast-accuracy-chart")
                ], className="chart-half"),

                html.Div([
                    dcc.Graph(id="seasonal-patterns-chart")
                ], className="chart-half")
            ], className="charts-row")
        ])

    def _create_quality_layout(self):
        """Create data quality monitoring layout"""
        return html.Div([
            html.H2("⚠️ Data Quality Monitor"),

            # Quality Overview
            html.Div([
                html.Div([
                    html.H4("Overall Quality Score"),
                    dcc.Graph(id="quality-score-gauge")
                ], className="chart-half"),

                html.Div([
                    html.H4("Quality Trends"),
                    dcc.Graph(id="quality-trends-chart")
                ], className="chart-half")
            ], className="charts-row"),

            # Detailed Quality Metrics
            html.Div([
                html.Div(id="quality-details-table", className="quality-table")
            ])
        ])

    def _create_models_layout(self):
        """Create ML models status layout"""
        return html.Div([
            html.H2("🤖 ML Models Dashboard"),

            # Model Status Cards
            html.Div(id="model-status-cards", className="model-cards-row"),

            # Model Performance Metrics
            html.Div([
                html.Div([
                    dcc.Graph(id="model-accuracy-chart")
                ], className="chart-half"),

                html.Div([
                    dcc.Graph(id="model-usage-chart")
                ], className="chart-half")
            ], className="charts-row")
        ])

    def _refresh_data_cache(self):
        """Refresh cached data from database"""
        try:
            # Sample queries - replace with actual database queries
            self.data_cache = {
                'sales_summary': self._get_sample_sales_data(),
                'customer_segments': self._get_sample_customer_segments(),
                'quality_metrics': self._get_sample_quality_metrics(),
                'forecasts': self._get_sample_forecasts()
            }

            self.last_update['timestamp'] = datetime.now()
            logger.info("Dashboard data cache refreshed")

        except Exception as e:
            logger.error(f"Failed to refresh data cache: {e}")

    def _get_kpi_values(self):
        """Get current KPI values"""
        try:
            sales_data = self.data_cache.get('sales_summary', {})

            total_revenue = f"${sales_data.get('total_revenue', 0):,.0f}"
            total_customers = f"{sales_data.get('total_customers', 0):,}"
            total_transactions = f"{sales_data.get('total_transactions', 0):,}"
            avg_order_value = f"${sales_data.get('avg_order_value', 0):,.2f}"

            return total_revenue, total_customers, total_transactions, avg_order_value

        except Exception as e:
            logger.error(f"Failed to get KPI values: {e}")
            return "$0", "0", "0", "$0"

    def _create_sales_trend_chart(self, period="30d"):
        """Create sales trend chart"""
        try:
            # Generate sample data - replace with actual data
            days = int(period.replace('d', ''))
            dates = pd.date_range(end=datetime.now(), periods=days)

            # Simulate sales trend with some seasonality
            np.random.seed(42)
            base_sales = 10000 + np.random.normal(0, 1000, days)
            weekend_boost = [1.3 if d.weekday() >= 5 else 1.0 for d in dates]
            sales = base_sales * weekend_boost + np.random.normal(0, 500, days)

            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=dates, y=sales,
                mode='lines+markers',
                name='Daily Sales',
                line=dict(color='#1f77b4', width=2),
                marker=dict(size=6)
            ))

            fig.update_layout(
                title=f"Sales Trend - Last {period}",
                xaxis_title="Date",
                yaxis_title="Sales ($)",
                template="plotly_white",
                height=400
            )

            return fig

        except Exception as e:
            logger.error(f"Failed to create sales trend chart: {e}")
            return go.Figure()

    def _create_customer_segments_chart(self):
        """Create customer segments visualization"""
        try:
            # Sample segment data
            segments = ['Champions', 'Loyal Customers', 'Potential Loyalists',
                        'New Customers', 'At Risk', 'Lost Customers']
            values = [150, 300, 200, 250, 100, 50]
            colors = ['#2E8B57', '#32CD32', '#FFD700', '#87CEEB', '#FF6347', '#DC143C']

            fig = go.Figure(data=[go.Pie(
                labels=segments,
                values=values,
                hole=0.4,
                marker=dict(colors=colors)
            )])

            fig.update_layout(
                title="Customer Segments Distribution",
                template="plotly_white",
                height=400
            )

            return fig

        except Exception as e:
            logger.error(f"Failed to create customer segments chart: {e}")
            return go.Figure()

    def _create_quality_gauge(self):
        """Create data quality gauge chart"""
        try:
            quality_score = self.data_cache.get('quality_metrics', {}).get('overall_score', 85)

            fig = go.Figure(go.Indicator(
                mode="gauge+number+delta",
                value=quality_score,
                domain={'x': [0, 1], 'y': [0, 1]},
                title={'text': "Data Quality Score"},
                delta={'reference': 90},
                gauge={
                    'axis': {'range': [None, 100]},
                    'bar': {'color': "darkblue"},
                    'steps': [
                        {'range': [0, 50], 'color': "lightgray"},
                        {'range': [50, 80], 'color': "yellow"},
                        {'range': [80, 100], 'color': "green"}
                    ],
                    'threshold': {
                        'line': {'color': "red", 'width': 4},
                        'thickness': 0.75,
                        'value': 90
                    }
                }
            ))

            fig.update_layout(height=300)
            return fig

        except Exception as e:
            logger.error(f"Failed to create quality gauge: {e}")
            return go.Figure()

    def _create_quality_trends_chart(self):
        """Create quality trends chart"""
        try:
            # Sample quality trend data
            dates = pd.date_range(end=datetime.now(), periods=30)
            np.random.seed(42)
            scores = 85 + np.random.normal(0, 5, 30)
            scores = np.clip(scores, 60, 100)  # Keep within reasonable range

            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=dates, y=scores,
                mode='lines+markers',
                name='Quality Score',
                line=dict(color='#28a745', width=2)
            ))

            # Add threshold line
            fig.add_hline(y=90, line_dash="dash", line_color="red",
                        annotation_text="Target: 90%")

            fig.update_layout(
                title="Quality Score Trends",
                xaxis_title="Date",
                yaxis_title="Quality Score (%)",
                template="plotly_white",
                height=300,
                yaxis=dict(range=[60, 100])
            )

            return fig

        except Exception as e:
            logger.error(f"Failed to create quality trends chart: {e}")
            return go.Figure()

    # Sample data methods (replace with actual database queries)
    def _get_sample_sales_data(self):
        """Get sample sales data"""
        return {
            'total_revenue': 2456789,
            'total_customers': 12543,
            'total_transactions': 45678,
            'avg_order_value': 87.65
        }

    def _get_sample_customer_segments(self):
        """Get sample customer segments data"""
        return {
            'segments': ['Champions', 'Loyal', 'Potential', 'New', 'At Risk', 'Lost'],
            'counts': [150, 300, 200, 250, 100, 50]
        }

    def _get_sample_quality_metrics(self):
        """Get sample quality metrics"""
        return {
            'overall_score': 87.5,
            'completeness': 92.3,
            'accuracy': 89.1,
            'consistency': 91.8
        }

    def _get_sample_forecasts(self):
        """Get sample forecast data"""
        dates = pd.date_range(start=datetime.now(), periods=30)
        forecasts = 10000 + np.random.normal(0, 1000, 30)
        return {
            'dates': dates.tolist(),
            'forecasts': forecasts.tolist()
        }

    def run_server(self, host: str = "0.0.0.0", port: int = 8050, debug: bool = None):
        """Run the dashboard server"""
        if debug is None:
            debug = self.debug

        logger.info(f"Starting Smart Retail Dashboard on {host}:{port}")
        self.app.run_server(host=host, port=port, debug=debug)

    def get_app(self):
        """Get the Dash app instance"""
        return self.app


# CSS Styles for the dashboard
DASHBOARD_STYLES = """
.dashboard-container {
    font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
    margin: 0;
    padding: 20px;
    background-color: #f8f9fa;
}

.dashboard-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    color: white;
    padding: 20px;
    border-radius: 10px;
    margin-bottom: 20px;
    box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
}

.dashboard-title {
    margin: 0;
    font-size: 2rem;
    font-weight: 600;
}

.header-controls {
    display: flex;
    align-items: center;
    gap: 10px;
}

.refresh-button {
    background-color: #28a745;
    color: white;
    border: none;
    padding: 10px 15px;
    border-radius: 5px;
    cursor: pointer;
    font-size: 14px;
}

.refresh-button:hover {
    background-color: #218838;
}

.kpi-row {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
    gap: 20px;
    margin-bottom: 30px;
}

.kpi-card {
    background: white;
    padding: 20px;
    border-radius: 10px;
    box-shadow: 0 2px 4px rgba(0, 0, 0, 0.1);
    text-align: center;
    border-left: 4px solid #007bff;
}

.kpi-value {
    color: #007bff;
    margin: 10px 0;
    font-size: 2rem;
    font-weight: bold;
}

.charts-row {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 20px;
    margin-bottom: 30px;
}

.chart-container, .chart-half, .chart-full {
    background: white;
    padding: 20px;
    border-radius: 10px;
    box-shadow: 0 2px 4px rgba(0, 0, 0, 0.1);
}

.chart-full {
    grid-column: 1 / -1;
}

.filters-row {
    display: flex;
    gap: 20px;
    margin-bottom: 20px;
    align-items: end;
}

.filter-item {
    min-width: 200px;
}

.filter-item label {
    display: block;
    margin-bottom: 5px;
    font-weight: 500;
}
"""

# Convenience function to create and run dashboard
def create_dashboard(debug: bool = False) -> SmartRetailDashboard:
    """Create and return Smart Retail Dashboard instance"""
    dashboard = SmartRetailDashboard(debug=debug)
    return dashboard

def run_dashboard(host: str = "0.0.0.0", port: int = 8050, debug: bool = False):
    """Create and run Smart Retail Dashboard"""
    dashboard = create_dashboard(debug=debug)
    dashboard.run_server(host=host, port=port, debug=debug)

if __name__ == "__main__":
    run_dashboard(debug=True)
