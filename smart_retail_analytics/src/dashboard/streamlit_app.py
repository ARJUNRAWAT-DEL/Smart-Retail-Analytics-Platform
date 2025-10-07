"""
Interactive Streamlit Dashboard for Smart Retail Analytics Platform
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import seaborn as sns
import matplotlib.pyplot as plt
from datetime import datetime, timedelta, date
import warnings
warnings.filterwarnings('ignore')

# Import your modules
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent.parent))

from src.utils.database import get_database_manager
from src.utils.logger import get_logger
from src.ml.customer_segmentation import CustomerSegmentation
from src.ml.demand_forecasting import DemandForecaster
from src.etl.pipeline import ETLProcessor

# Configure Streamlit page
st.set_page_config(
    page_title="Smart Retail Analytics",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize components
@st.cache_resource
def init_components():
    """Initialize dashboard components"""
    try:
        db_manager = get_database_manager()
        logger = get_logger(__name__)
        return db_manager, logger
    except Exception as e:
        st.error(f"Failed to initialize components: {e}")
        return None, None

db_manager, logger = init_components()

# Custom CSS
st.markdown("""
<style>
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 0.25rem solid #1f77b4;
    }
    .success-metric {
        border-left-color: #28a745;
    }
    .warning-metric {
        border-left-color: #ffc107;
    }
    .danger-metric {
        border-left-color: #dc3545;
    }
</style>
""", unsafe_allow_html=True)

# Sidebar Navigation
st.sidebar.title("🛒 Smart Retail Analytics")
st.sidebar.markdown("---")

# Navigation menu
page = st.sidebar.selectbox(
    "Navigate to:",
    [
        "📊 Executive Dashboard",
        "👥 Customer Analytics", 
        "📈 Sales Analytics",
        "🔮 Demand Forecasting",
        "📦 Inventory Management",
        "🚶 Foot Traffic Analysis",
        "🤖 ML Model Status",
        "⚙️ System Health"
    ]
)

# Helper functions
@st.cache_data(ttl=300)  # Cache for 5 minutes
def load_data(query: str, params: dict = None):
    """Load data with caching and fallback to sample data"""
    if db_manager is None:
        st.warning("Database not configured. Using sample data for demonstration.")
        return generate_sample_data(query)
    
    try:
        return db_manager.execute_query(query, params)
    except Exception as e:
        st.error(f"Error loading sales data: {str(e)}")
        st.info("Switching to sample data for demonstration purposes.")
        return generate_sample_data(query)

def generate_sample_data(query: str):
    """Generate sample data based on query type"""
    import random
    from datetime import datetime, timedelta
    
    # Detect query type and generate appropriate sample data
    if "sales_transactions" in query.lower():
        if "daily_revenue" in query.lower() or "sale_date" in query.lower():
            # Sales trend data - check if query uses DATE(transaction_date) as sale_date
            dates = [datetime.now() - timedelta(days=i) for i in range(30, 0, -1)]
            date_col = 'sale_date' if 'sale_date' in query.lower() else 'transaction_date'
            return pd.DataFrame({
                date_col: dates,
                'daily_revenue': [random.uniform(5000, 15000) for _ in dates],
                'daily_transactions': [random.randint(50, 150) for _ in dates],
                'daily_customers': [random.randint(40, 120) for _ in dates],
                'avg_transaction_value': [random.uniform(80, 120) for _ in dates]
            })
        elif "total_revenue" in query.lower() and "join" not in query.lower():
            # Summary metrics (only if no JOIN - to avoid matching top products query)
            return pd.DataFrame([{
                'total_transactions': 2847,
                'unique_customers': 1523,
                'total_revenue': 284750.50,
                'avg_transaction_value': 99.98
            }])
    elif "customers" in query.lower():
        if "rfm" in query.lower():
            # RFM analysis data
            customers = [f"Customer_{i}" for i in range(1, 21)]
            return pd.DataFrame({
                'customer_name': customers,
                'recency_days': [random.randint(1, 365) for _ in customers],
                'frequency_count': [random.randint(1, 50) for _ in customers],
                'monetary_value': [random.uniform(100, 5000) for _ in customers]
            })
        else:
            # Customer metrics
            return pd.DataFrame([{
                'total_customers': 1523,
                'avg_loyalty_points': 347.5
            }])
    elif "products" in query.lower():
        if "product_id" in query.lower() and "product_name" in query.lower() and "is_active" in query.lower():
            # Product list with IDs for dropdown (Demand Forecasting page)
            products = ['Laptop Pro', 'Wireless Mouse', 'USB-C Cable', 'Headphones', 
                       'Keyboard', 'Monitor 24"', 'Webcam HD', 'Phone Charger',
                       'External SSD', 'Laptop Bag']
            return pd.DataFrame({
                'product_id': list(range(1, len(products) + 1)),
                'product_name': products
            })
        elif "product_name" in query.lower() and "total_revenue" in query.lower():
            # Top products query (Sales Analytics page)
            products = ['Laptop Pro', 'Wireless Mouse', 'USB-C Cable', 'Headphones', 
                       'Keyboard', 'Monitor 24"', 'Webcam HD', 'Phone Charger',
                       'External SSD', 'Laptop Bag']
            categories = ['Electronics', 'Electronics', 'Accessories', 'Electronics',
                         'Electronics', 'Electronics', 'Electronics', 'Accessories',
                         'Storage', 'Accessories']
            return pd.DataFrame({
                'product_name': products,
                'category': categories,
                'total_sold': [random.randint(50, 500) for _ in products],
                'total_revenue': [random.uniform(5000, 50000) for _ in products],
                'avg_price': [random.uniform(20, 500) for _ in products]
            })
        else:
            # Product metrics
            return pd.DataFrame([{
                'total_products': 456,
                'avg_stock_level': 127.3
            }])
    
    # Default empty dataframe
    return pd.DataFrame()

def create_metric_card(title, value, delta=None, delta_color="normal"):
    """Create a styled metric card"""
    col1, col2, col3 = st.columns([2, 1, 1])
    with col1:
        if delta is not None:
            st.metric(title, value, delta=delta, delta_color=delta_color)
        else:
            st.metric(title, value)

# Executive Dashboard
if page == "📊 Executive Dashboard":
    st.title("📊 Executive Dashboard")
    st.markdown("### Key Performance Indicators")
    
    # Load summary data
    with st.spinner("Loading dashboard data..."):
        # Sales metrics
        sales_query = """
        SELECT 
            COUNT(DISTINCT transaction_id) as total_transactions,
            COUNT(DISTINCT customer_id) as unique_customers,
            SUM(total_amount) as total_revenue,
            AVG(total_amount) as avg_transaction_value
        FROM retail_analytics.sales_transactions
        WHERE transaction_date >= CURRENT_DATE - INTERVAL '30 days'
        """
        sales_data = load_data(sales_query)
        
        # Customer metrics
        customer_query = """
        SELECT 
            COUNT(*) as total_customers,
            AVG(loyalty_points) as avg_loyalty_points
        FROM retail_analytics.customers
        """
        customer_data = load_data(customer_query)
        
        # Product metrics
        product_query = """
        SELECT 
            COUNT(*) as total_products,
            AVG(stock_quantity) as avg_stock_level
        FROM retail_analytics.products
        WHERE is_active = true
        """
        product_data = load_data(product_query)
    
    # Display KPIs
    if not sales_data.empty:
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            revenue = sales_data.iloc[0]['total_revenue'] or 0
            st.metric("💰 Monthly Revenue", f"${revenue:,.2f}")
        
        with col2:
            transactions = sales_data.iloc[0]['total_transactions'] or 0
            st.metric("🛒 Transactions", f"{transactions:,}")
        
        with col3:
            customers = sales_data.iloc[0]['unique_customers'] or 0
            st.metric("👥 Active Customers", f"{customers:,}")
        
        with col4:
            avg_value = sales_data.iloc[0]['avg_transaction_value'] or 0
            st.metric("📊 Avg Transaction", f"${avg_value:.2f}")
    
    st.markdown("---")
    
    # Charts section
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📈 Sales Trend (Last 30 Days)")
        sales_trend_query = """
        SELECT 
            transaction_date,
            SUM(total_amount) as daily_revenue,
            COUNT(DISTINCT transaction_id) as daily_transactions
        FROM retail_analytics.sales_transactions
        WHERE transaction_date >= CURRENT_DATE - INTERVAL '30 days'
        GROUP BY transaction_date
        ORDER BY transaction_date
        """
        trend_data = load_data(sales_trend_query)
        
        if not trend_data.empty:
            fig = px.line(trend_data, x='transaction_date', y='daily_revenue',
                         title='Daily Revenue Trend',
                         labels={'daily_revenue': 'Revenue ($)', 'transaction_date': 'Date'})
            fig.update_traces(line_color='#1f77b4', line_width=3)
            st.plotly_chart(fig, width='stretch')
        else:
            st.info("No sales data available for trend analysis")
    
    with col2:
        st.subheader("🎯 Customer Segments")
        segment_query = """
        SELECT 
            segment_name,
            COUNT(*) as customer_count
        FROM retail_analytics.customer_segmentation
        WHERE analysis_date = (SELECT MAX(analysis_date) FROM retail_analytics.customer_segmentation)
        GROUP BY segment_name
        ORDER BY customer_count DESC
        """
        segment_data = load_data(segment_query)
        
        if not segment_data.empty:
            fig = px.pie(segment_data, values='customer_count', names='segment_name',
                        title='Customer Distribution by Segment')
            st.plotly_chart(fig, width='stretch')
        else:
            st.info("No customer segmentation data available")

# Customer Analytics
elif page == "👥 Customer Analytics":
    st.title("👥 Customer Analytics")
    
    # Customer segmentation controls
    st.sidebar.subheader("🎛️ Controls")
    auto_segment = st.sidebar.button("🔄 Run Customer Segmentation")
    
    if auto_segment:
        with st.spinner("Running customer segmentation..."):
            try:
                segmentation = CustomerSegmentation()
                results = segmentation.fit_predict()
                st.success(f"✅ Segmented {results['n_customers_segmented']} customers!")
            except Exception as e:
                st.error(f"❌ Segmentation failed: {e}")
    
    # RFM Analysis
    st.subheader("📊 RFM Analysis")
    
    rfm_query = """
    SELECT 
        c.customer_id,
        c.first_name || ' ' || c.last_name as customer_name,
        EXTRACT(DAYS FROM (CURRENT_DATE - MAX(s.transaction_date))) as recency_days,
        COUNT(DISTINCT s.transaction_id) as frequency_count,
        SUM(s.total_amount) as monetary_value
    FROM retail_analytics.customers c
    LEFT JOIN retail_analytics.sales_transactions s ON c.customer_id = s.customer_id
    GROUP BY c.customer_id, c.first_name, c.last_name
    HAVING COUNT(s.transaction_id) > 0
    ORDER BY monetary_value DESC
    LIMIT 100
    """
    
    rfm_data = load_data(rfm_query)
    
    if not rfm_data.empty:
        col1, col2 = st.columns(2)
        
        with col1:
            # RFM scatter plot
            fig = px.scatter(rfm_data, x='frequency_count', y='monetary_value',
                           size='recency_days', hover_name='customer_name',
                           title='Customer Value Matrix (Frequency vs Monetary)',
                           labels={'frequency_count': 'Purchase Frequency', 
                                  'monetary_value': 'Total Spent ($)'})
            st.plotly_chart(fig, width='stretch')
        
        with col2:
            # Top customers table
            st.subheader("🏆 Top Customers")
            top_customers = rfm_data.head(10)[['customer_name', 'monetary_value', 'frequency_count']]
            top_customers['monetary_value'] = top_customers['monetary_value'].apply(lambda x: f"${x:,.2f}")
            st.dataframe(top_customers, width='stretch')

# Sales Analytics
elif page == "📈 Sales Analytics":
    st.title("📈 Sales Analytics")
    
    # Date range selector
    col1, col2 = st.columns(2)
    with col1:
        start_date = st.date_input("Start Date", value=date.today() - timedelta(days=30))
    with col2:
        end_date = st.date_input("End Date", value=date.today())
    
    # Sales performance metrics
    sales_perf_query = f"""
    SELECT 
        DATE(transaction_date) as sale_date,
        SUM(total_amount) as daily_revenue,
        COUNT(DISTINCT transaction_id) as daily_transactions,
        COUNT(DISTINCT customer_id) as daily_customers,
        AVG(total_amount) as avg_transaction_value
    FROM retail_analytics.sales_transactions
    WHERE transaction_date BETWEEN '{start_date}' AND '{end_date}'
    GROUP BY DATE(transaction_date)
    ORDER BY sale_date
    """
    
    sales_perf = load_data(sales_perf_query)
    
    if not sales_perf.empty:
        # Multi-metric chart
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Daily Revenue', 'Daily Transactions', 
                          'Daily Customers', 'Avg Transaction Value'),
            specs=[[{"secondary_y": False}, {"secondary_y": False}],
                   [{"secondary_y": False}, {"secondary_y": False}]]
        )
        
        fig.add_trace(go.Scatter(x=sales_perf['sale_date'], y=sales_perf['daily_revenue'],
                                name='Revenue'), row=1, col=1)
        fig.add_trace(go.Scatter(x=sales_perf['sale_date'], y=sales_perf['daily_transactions'],
                                name='Transactions'), row=1, col=2)
        fig.add_trace(go.Scatter(x=sales_perf['sale_date'], y=sales_perf['daily_customers'],
                                name='Customers'), row=2, col=1)
        fig.add_trace(go.Scatter(x=sales_perf['sale_date'], y=sales_perf['avg_transaction_value'],
                                name='Avg Value'), row=2, col=2)
        
        fig.update_layout(height=600, showlegend=False, title_text="Sales Performance Dashboard")
        st.plotly_chart(fig, width='stretch')
        
        # Product performance
        st.subheader("🏆 Top Performing Products")
        
        top_products_query = f"""
        SELECT 
            p.product_name,
            p.category,
            SUM(s.quantity) as total_sold,
            SUM(s.total_amount) as total_revenue,
            AVG(s.unit_price) as avg_price
        FROM retail_analytics.sales_transactions s
        JOIN retail_analytics.products p ON s.product_id = p.product_id
        WHERE s.transaction_date BETWEEN '{start_date}' AND '{end_date}'
        GROUP BY p.product_id, p.product_name, p.category
        ORDER BY total_revenue DESC
        LIMIT 10
        """
        
        top_products = load_data(top_products_query)
        
        if not top_products.empty:
            col1, col2 = st.columns(2)
            
            with col1:
                fig = px.bar(top_products, x='product_name', y='total_revenue',
                           title='Revenue by Product',
                           labels={'total_revenue': 'Revenue ($)', 'product_name': 'Product'})
                fig.update_xaxes(tickangle=45)
                st.plotly_chart(fig, width='stretch')
            
            with col2:
                st.dataframe(top_products, width='stretch')

# Demand Forecasting
elif page == "🔮 Demand Forecasting":
    st.title("🔮 Demand Forecasting")
    
    # Product selector for forecasting
    product_query = "SELECT product_id, product_name FROM retail_analytics.products WHERE is_active = true ORDER BY product_name"
    products_df = load_data(product_query)
    
    if not products_df.empty:
        selected_product = st.selectbox(
            "Select Product for Forecasting:",
            options=products_df['product_id'].tolist(),
            format_func=lambda x: products_df[products_df['product_id'] == x]['product_name'].iloc[0]
        )
        
        forecast_horizon = st.slider("Forecast Horizon (days)", 7, 90, 30)
        
        if st.button("🔮 Generate Forecast"):
            with st.spinner("Generating demand forecast..."):
                try:
                    forecaster = DemandForecaster()
                    forecast_results = forecaster.forecast_next_30_days(selected_product)
                    
                    st.success("✅ Forecast generated successfully!")
                    
                    # Display ensemble forecast
                    ensemble_forecast = forecast_results['ensemble_forecast']
                    
                    fig = go.Figure()
                    
                    # Add forecast line
                    fig.add_trace(go.Scatter(
                        x=ensemble_forecast['ds'],
                        y=ensemble_forecast['ensemble_forecast'],
                        mode='lines',
                        name='Forecast',
                        line=dict(color='blue', width=2)
                    ))
                    
                    # Add confidence bands
                    fig.add_trace(go.Scatter(
                        x=ensemble_forecast['ds'],
                        y=ensemble_forecast['ensemble_upper'],
                        fill=None,
                        mode='lines',
                        line_color='rgba(0,100,80,0)',
                        showlegend=False
                    ))
                    
                    fig.add_trace(go.Scatter(
                        x=ensemble_forecast['ds'],
                        y=ensemble_forecast['ensemble_lower'],
                        fill='tonexty',
                        mode='lines',
                        line_color='rgba(0,100,80,0)',
                        name='Confidence Interval'
                    ))
                    
                    fig.update_layout(
                        title=f'Demand Forecast for {selected_product}',
                        xaxis_title='Date',
                        yaxis_title='Predicted Demand',
                        hovermode='x unified'
                    )
                    
                    st.plotly_chart(fig, width='stretch')
                    
                    # Show forecast summary
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        avg_demand = ensemble_forecast['ensemble_forecast'].mean()
                        st.metric("📊 Avg Daily Demand", f"{avg_demand:.1f}")
                    with col2:
                        total_demand = ensemble_forecast['ensemble_forecast'].sum()
                        st.metric("📦 Total Forecast", f"{total_demand:.0f}")
                    with col3:
                        models_used = len(forecast_results['models_used'])
                        st.metric("🤖 Models Used", f"{models_used}")
                    
                except Exception as e:
                    st.error(f"❌ Forecasting failed: {e}")
    else:
        st.warning("No products available for forecasting")

# ML Model Status
elif page == "🤖 ML Model Status":
    st.title("🤖 ML Model Status")
    
    # Model status cards
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("👥 Customer Segmentation")
        segmentation_model = CustomerSegmentation()
        
        status_color = "🟢" if segmentation_model.is_trained else "🔴"
        st.markdown(f"**Status:** {status_color} {'Trained' if segmentation_model.is_trained else 'Not Trained'}")
        st.markdown(f"**Version:** {segmentation_model.model_version}")
        
        if segmentation_model.training_date:
            st.markdown(f"**Last Trained:** {segmentation_model.training_date}")
        
        if st.button("🔄 Retrain Customer Segmentation"):
            with st.spinner("Retraining model..."):
                try:
                    results = segmentation_model.fit_predict()
                    st.success(f"✅ Model retrained! Processed {results['n_customers_segmented']} customers")
                except Exception as e:
                    st.error(f"❌ Training failed: {e}")
    
    with col2:
        st.subheader("📈 Demand Forecasting")
        forecasting_model = DemandForecaster()
        
        status_color = "🟢" if forecasting_model.is_trained else "🔴"
        st.markdown(f"**Status:** {status_color} {'Trained' if forecasting_model.is_trained else 'Not Trained'}")
        st.markdown(f"**Version:** {forecasting_model.model_version}")
        
        if forecasting_model.training_date:
            st.markdown(f"**Last Trained:** {forecasting_model.training_date}")
    
    # Model performance metrics
    st.subheader("📊 Model Performance")
    
    performance_query = """
    SELECT 
        'Customer Segmentation' as model_name,
        COUNT(*) as predictions_made,
        AVG(confidence_score) as avg_confidence
    FROM retail_analytics.customer_segmentation
    WHERE analysis_date >= CURRENT_DATE - INTERVAL '7 days'
    
    UNION ALL
    
    SELECT 
        'Demand Forecasting' as model_name,
        COUNT(*) as predictions_made,
        AVG(accuracy_score) as avg_confidence
    FROM retail_analytics.demand_forecasts
    WHERE created_at >= CURRENT_DATE - INTERVAL '7 days'
    """
    
    performance_data = load_data(performance_query)
    
    if not performance_data.empty:
        st.dataframe(performance_data, width='stretch')

# System Health
elif page == "⚙️ System Health":
    st.title("⚙️ System Health Monitor")
    
    # Database connection status
    st.subheader("🗄️ Database Status")
    
    try:
        if db_manager:
            db_manager._test_connection()
            st.success("✅ Database connection: Healthy")
            
            # Table row counts
            tables = ['customers', 'products', 'sales_transactions', 'inventory_movements']
            table_status = []
            
            for table in tables:
                try:
                    count = db_manager.get_row_count(table, 'retail_analytics')
                    table_status.append({'Table': table, 'Row Count': count, 'Status': '✅ OK'})
                except Exception as e:
                    table_status.append({'Table': table, 'Row Count': 0, 'Status': f'❌ {str(e)}'})
            
            st.dataframe(pd.DataFrame(table_status), width='stretch')
        else:
            st.error("❌ Database connection: Failed")
    
    except Exception as e:
        st.error(f"❌ Database connection: {e}")
    
    # ETL Pipeline Status
    st.subheader("🔄 ETL Pipeline Status")
    
    try:
        etl = ETLProcessor()
        status = etl.get_pipeline_status()
        
        col1, col2 = st.columns(2)
        
        with col1:
            if status['last_run_time']:
                st.success(f"✅ Last Run: {status['last_run_time']}")
            else:
                st.warning("⚠️ Pipeline not yet executed")
        
        with col2:
            total_records = sum(status['table_counts'].values())
            st.metric("📊 Total Records", f"{total_records:,}")
        
        # Pipeline stats
        if status['pipeline_stats']:
            st.json(status['pipeline_stats'])
    
    except Exception as e:
        st.error(f"❌ ETL Pipeline: {e}")

# Footer
st.sidebar.markdown("---")
st.sidebar.markdown("### 📞 Support")
st.sidebar.info("""
**Smart Retail Analytics v1.0**

🔧 Technical Issues: Check system logs
📊 Data Questions: Review data quality reports
🤖 Model Issues: Check ML model status
""")

# Auto-refresh option
if st.sidebar.checkbox("🔄 Auto-refresh (30s)"):
    import time
    time.sleep(30)
    st.experimental_rerun()

# Display current time
st.sidebar.markdown(f"**Last Updated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
