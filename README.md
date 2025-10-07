# 🛒 Smart Retail Analytics Platform

A comprehensive AI-powered retail analytics dashboard built with Streamlit, featuring customer segmentation, demand forecasting, inventory management, and business intelligence.

## 🚀 Quick Start Guide

### Prerequisites
- Python 3.9 or higher
- PostgreSQL 12+ (optional - works with sample data too)
- Git (for cloning)

### 1. Installation

```bash
# Clone or navigate to the project directory
cd "c:\Users\arjun\OneDrive\Desktop\INTERN\Smart_RETAIL"

# Install Python dependencies
pip install -r requirements.txt

# Alternative: Install with pip
pip install streamlit plotly pandas numpy python-dotenv pyyaml psycopg2-binary scikit-learn
```

### 2. Database Setup (Optional)

The dashboard works with **sample data** if you don't have a database. For full functionality:

```sql
-- Create database in PostgreSQL
CREATE DATABASE smart_retail_db;

-- Create user (optional)
CREATE USER retail_user WITH PASSWORD 'your_password';
GRANT ALL PRIVILEGES ON DATABASE smart_retail_db TO retail_user;
```

### 3. Environment Configuration

```bash
# Copy environment template
copy .env.example .env

# Edit .env file with your database credentials
```

### 4. Run the Dashboard

**Option A: Using Streamlit directly**
```bash
streamlit run src/dashboard/streamlit_app.py
```

**Option B: Using the batch file (Windows)**
```bash
# Double-click or run:
run.bat
```

**Option C: Using Python**
```bash
python -m streamlit run src/dashboard/streamlit_app.py
```

## 📊 Features Overview

### 🎯 Core Analytics
- **Executive Dashboard** - Real-time business intelligence
- **Customer Analytics** - RFM segmentation and behavior analysis
- **Sales Analytics** - Revenue trends and performance metrics
- **Demand Forecasting** - AI-powered predictions
- **Inventory Management** - Stock optimization
- **Foot Traffic Analysis** - Customer movement patterns

### 🤖 AI/ML Features
- Customer segmentation using K-Means clustering
- Demand forecasting with time-series analysis
- Smart business recommendations
- Predictive analytics for inventory

### 📅 Advanced Features
- Long-term business calendar predictions
- Festival and holiday impact analysis
- Peak hours and traffic optimization
- Export capabilities for all data

## 🔧 Troubleshooting

### Common Issues

**1. Module Import Errors**
```bash
# Install missing packages
pip install streamlit plotly pandas numpy
```

**2. Database Connection Issues**
- Check if PostgreSQL is running
- Verify credentials in .env file
- **Solution**: Dashboard works in sample data mode without database

**3. Port Already in Use**
```bash
# Use different port
streamlit run src/dashboard/streamlit_app.py --server.port 8502
```

**4. Python Version Issues**
```bash
# Check Python version
python --version

# Should be 3.9 or higher
```

### Quick Fixes

**Sample Data Mode**: If database setup is complex, the dashboard automatically uses sample data for all features.

**Browser Issues**: 
- Try Chrome or Firefox
- Clear browser cache
- Use incognito/private mode

## 📁 Project Structure

```
Smart_RETAIL/
├── src/
│   ├── dashboard/
│   │   └── streamlit_app.py    # Main dashboard
│   ├── ml/                     # ML models (optional)
│   └── utils/                  # Utilities (optional)
├── models/                     # Saved ML models
├── data/                       # Data files (optional)
├── docs/                       # Documentation
├── requirements.txt            # Dependencies
├── .env.example               # Environment template
├── run.bat                    # Windows runner
└── README.md                  # This file
```

## 🌐 Accessing the Dashboard

Once running, the dashboard will be available at:
- **Local**: http://localhost:8501
- **Network**: http://your-ip:8501

### Navigation
1. **Sidebar**: Use the navigation menu to switch between different analytics pages
2. **Filters**: Use date ranges and filters to customize views
3. **Export**: Download data as CSV from any page
4. **Refresh**: Use browser refresh or sidebar buttons to update data

## 📊 Sample Data Mode

The dashboard includes comprehensive sample data that demonstrates all features:
- 200+ sample customers with realistic segments
- 90 days of sales transactions
- Product inventory with realistic stock levels
- Traffic patterns and predictions

## 🔒 Environment Variables

Create a `.env` file with:

```env
# Database Configuration
DB_HOST=localhost
DB_PORT=5432
DB_NAME=smart_retail_db
DB_USER=retail_user
DB_PASSWORD=your_password
DB_SCHEMA=retail_analytics

# Application Settings
APP_DEBUG=False
APP_PORT=8501
```

## 🤝 Support & Development

### Getting Help
1. Check the **System Health** page in the dashboard
2. Review error messages in the terminal
3. Ensure all dependencies are installed
4. Try sample data mode if database issues persist

### Development Mode
```bash
# Run with debug mode
streamlit run src/dashboard/streamlit_app.py --server.runOnSave true
```

## 📈 Usage Examples

### Basic Usage
1. Start the dashboard: `streamlit run src/dashboard/streamlit_app.py`
2. Navigate to http://localhost:8501
3. Explore different analytics pages using the sidebar
4. All features work immediately with sample data

### With Database
1. Set up PostgreSQL database
2. Configure .env file
3. Dashboard automatically detects and uses real data
4. All ML features become fully functional

## 🚀 Next Steps

1. **Explore Features**: Navigate through all dashboard pages
2. **Customize Data**: Replace sample data with your actual retail data
3. **Extend Analytics**: Add custom metrics and visualizations
4. **Production Deploy**: Deploy to cloud platforms like Streamlit Cloud, Heroku, or AWS

---

**Happy Analyzing! 🛒📊**

For technical support, check the System Health page in the dashboard or review the troubleshooting section above.
