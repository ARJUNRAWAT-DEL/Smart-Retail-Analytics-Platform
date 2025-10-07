-- Smart Retail Analytics Platform - PostgreSQL Database Schema
-- This script creates the complete database schema for the retail analytics platform

-- Create database (run this separately as superuser)
-- CREATE DATABASE smart_retail_db;

-- Create schema
CREATE SCHEMA IF NOT EXISTS retail_analytics;

-- Set search path
SET search_path TO retail_analytics;

-- Enable extensions
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";
CREATE EXTENSION IF NOT EXISTS "pg_stat_statements";

-- ============================================================================
-- DIMENSION TABLES
-- ============================================================================

-- Customers table
CREATE TABLE customers (
    customer_id VARCHAR(20) PRIMARY KEY,
    first_name VARCHAR(100) NOT NULL,
    last_name VARCHAR(100) NOT NULL,
    email VARCHAR(255) UNIQUE,
    phone VARCHAR(20),
    date_of_birth DATE,
    gender VARCHAR(10),
    address TEXT,
    city VARCHAR(100),
    state VARCHAR(100),
    zip_code VARCHAR(20),
    country VARCHAR(100),
    registration_date DATE NOT NULL,
    customer_segment VARCHAR(20),
    preferred_contact VARCHAR(20),
    loyalty_points INTEGER DEFAULT 0,
    is_active BOOLEAN DEFAULT TRUE,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Products table
CREATE TABLE products (
    product_id VARCHAR(20) PRIMARY KEY,
    product_name VARCHAR(255) NOT NULL,
    category VARCHAR(100) NOT NULL,
    subcategory VARCHAR(100),
    brand VARCHAR(100),
    description TEXT,
    price DECIMAL(10,2) NOT NULL,
    cost DECIMAL(10,2),
    weight DECIMAL(8,2),
    dimensions VARCHAR(50),
    stock_quantity INTEGER DEFAULT 0,
    reorder_level INTEGER DEFAULT 0,
    supplier_id VARCHAR(20),
    is_active BOOLEAN DEFAULT TRUE,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Stores table
CREATE TABLE stores (
    store_id VARCHAR(20) PRIMARY KEY,
    store_name VARCHAR(255) NOT NULL,
    address TEXT,
    city VARCHAR(100),
    state VARCHAR(100),
    zip_code VARCHAR(20),
    country VARCHAR(100),
    store_type VARCHAR(50),
    manager_id VARCHAR(20),
    phone VARCHAR(20),
    email VARCHAR(255),
    opening_hours JSONB,
    is_active BOOLEAN DEFAULT TRUE,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Employees table
CREATE TABLE employees (
    employee_id VARCHAR(20) PRIMARY KEY,
    first_name VARCHAR(100) NOT NULL,
    last_name VARCHAR(100) NOT NULL,
    email VARCHAR(255) UNIQUE,
    phone VARCHAR(20),
    position VARCHAR(100),
    department VARCHAR(100),
    store_id VARCHAR(20),
    hire_date DATE NOT NULL,
    salary DECIMAL(10,2),
    is_active BOOLEAN DEFAULT TRUE,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (store_id) REFERENCES stores(store_id)
);

-- ============================================================================
-- FACT TABLES
-- ============================================================================

-- Sales transactions table
CREATE TABLE sales_transactions (
    transaction_id VARCHAR(30) NOT NULL,
    line_item_id VARCHAR(40) PRIMARY KEY,
    customer_id VARCHAR(20),
    product_id VARCHAR(20) NOT NULL,
    store_id VARCHAR(20),
    employee_id VARCHAR(20),
    transaction_date DATE NOT NULL,
    transaction_time TIME,
    quantity INTEGER NOT NULL CHECK (quantity > 0),
    unit_price DECIMAL(10,2) NOT NULL,
    total_amount DECIMAL(10,2) NOT NULL,
    discount_amount DECIMAL(10,2) DEFAULT 0,
    tax_amount DECIMAL(10,2) DEFAULT 0,
    payment_method VARCHAR(50),
    channel VARCHAR(50),
    promotion_id VARCHAR(20),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (customer_id) REFERENCES customers(customer_id),
    FOREIGN KEY (product_id) REFERENCES products(product_id),
    FOREIGN KEY (store_id) REFERENCES stores(store_id),
    FOREIGN KEY (employee_id) REFERENCES employees(employee_id)
);

-- Inventory movements table
CREATE TABLE inventory_movements (
    movement_id VARCHAR(30) PRIMARY KEY,
    product_id VARCHAR(20) NOT NULL,
    store_id VARCHAR(20),
    movement_type VARCHAR(20) NOT NULL, -- RESTOCK, SALE, ADJUSTMENT, RETURN, TRANSFER
    quantity INTEGER NOT NULL, -- Positive for inbound, negative for outbound
    movement_date DATE NOT NULL,
    reference_id VARCHAR(30), -- Transaction ID, PO number, etc.
    notes TEXT,
    created_by VARCHAR(20),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (product_id) REFERENCES products(product_id),
    FOREIGN KEY (store_id) REFERENCES stores(store_id)
);

-- Foot traffic table
CREATE TABLE foot_traffic (
    traffic_id VARCHAR(30) PRIMARY KEY,
    store_id VARCHAR(20) NOT NULL,
    date DATE NOT NULL,
    hour INTEGER NOT NULL CHECK (hour >= 0 AND hour <= 23),
    visitor_count INTEGER DEFAULT 0,
    customer_count INTEGER DEFAULT 0,
    conversion_rate DECIMAL(5,3),
    weather_condition VARCHAR(50),
    temperature DECIMAL(5,2),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (store_id) REFERENCES stores(store_id)
);

-- ============================================================================
-- ANALYTICS TABLES
-- ============================================================================

-- Customer RFM analysis results
CREATE TABLE customer_rfm_analysis (
    analysis_id UUID DEFAULT uuid_generate_v4() PRIMARY KEY,
    customer_id VARCHAR(20) NOT NULL,
    analysis_date DATE NOT NULL,
    recency_days INTEGER,
    frequency_count INTEGER,
    monetary_value DECIMAL(12,2),
    recency_score INTEGER CHECK (recency_score BETWEEN 1 AND 5),
    frequency_score INTEGER CHECK (frequency_score BETWEEN 1 AND 5),
    monetary_score INTEGER CHECK (monetary_score BETWEEN 1 AND 5),
    rfm_segment VARCHAR(20),
    customer_value_segment VARCHAR(20),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (customer_id) REFERENCES customers(customer_id)
);

-- Customer segmentation results
CREATE TABLE customer_segmentation (
    segmentation_id UUID DEFAULT uuid_generate_v4() PRIMARY KEY,
    customer_id VARCHAR(20) NOT NULL,
    model_version VARCHAR(20) NOT NULL,
    segment_id INTEGER NOT NULL,
    segment_name VARCHAR(50),
    segment_characteristics JSONB,
    confidence_score DECIMAL(5,4),
    analysis_date DATE NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (customer_id) REFERENCES customers(customer_id)
);

-- Demand forecast results
CREATE TABLE demand_forecasts (
    forecast_id UUID DEFAULT uuid_generate_v4() PRIMARY KEY,
    product_id VARCHAR(20) NOT NULL,
    store_id VARCHAR(20),
    forecast_date DATE NOT NULL,
    forecast_horizon_days INTEGER NOT NULL,
    predicted_demand DECIMAL(10,2),
    confidence_interval_lower DECIMAL(10,2),
    confidence_interval_upper DECIMAL(10,2),
    model_name VARCHAR(50) NOT NULL,
    model_version VARCHAR(20) NOT NULL,
    accuracy_score DECIMAL(5,4),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (product_id) REFERENCES products(product_id),
    FOREIGN KEY (store_id) REFERENCES stores(store_id)
);

-- Churn prediction results
CREATE TABLE churn_predictions (
    prediction_id UUID DEFAULT uuid_generate_v4() PRIMARY KEY,
    customer_id VARCHAR(20) NOT NULL,
    prediction_date DATE NOT NULL,
    churn_probability DECIMAL(5,4) NOT NULL,
    churn_risk_level VARCHAR(20),
    key_factors JSONB,
    recommended_actions JSONB,
    model_version VARCHAR(20) NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (customer_id) REFERENCES customers(customer_id)
);

-- Product recommendations
CREATE TABLE product_recommendations (
    recommendation_id UUID DEFAULT uuid_generate_v4() PRIMARY KEY,
    customer_id VARCHAR(20) NOT NULL,
    product_id VARCHAR(20) NOT NULL,
    recommendation_type VARCHAR(50), -- collaborative, content_based, hybrid
    recommendation_score DECIMAL(5,4),
    recommendation_rank INTEGER,
    context VARCHAR(100), -- purchase_history, browsing, seasonal, etc.
    model_version VARCHAR(20) NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    expires_at TIMESTAMP,
    FOREIGN KEY (customer_id) REFERENCES customers(customer_id),
    FOREIGN KEY (product_id) REFERENCES products(product_id)
);

-- ============================================================================
-- MODEL METADATA TABLES
-- ============================================================================

-- ML models registry
CREATE TABLE ml_models (
    model_id UUID DEFAULT uuid_generate_v4() PRIMARY KEY,
    model_name VARCHAR(100) NOT NULL,
    model_type VARCHAR(50) NOT NULL, -- classification, regression, clustering, etc.
    model_version VARCHAR(20) NOT NULL,
    algorithm VARCHAR(50),
    hyperparameters JSONB,
    training_data_period DATERANGE,
    training_date TIMESTAMP NOT NULL,
    model_file_path VARCHAR(500),
    performance_metrics JSONB,
    is_active BOOLEAN DEFAULT FALSE,
    created_by VARCHAR(100),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Model performance monitoring
CREATE TABLE model_performance_logs (
    log_id UUID DEFAULT uuid_generate_v4() PRIMARY KEY,
    model_id UUID NOT NULL,
    evaluation_date DATE NOT NULL,
    performance_metrics JSONB,
    data_drift_score DECIMAL(5,4),
    prediction_drift_score DECIMAL(5,4),
    accuracy_degradation DECIMAL(5,4),
    alert_triggered BOOLEAN DEFAULT FALSE,
    notes TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (model_id) REFERENCES ml_models(model_id)
);

-- ============================================================================
-- INDEXES FOR PERFORMANCE
-- ============================================================================

-- Sales transactions indexes
CREATE INDEX idx_sales_transaction_date ON sales_transactions(transaction_date);
CREATE INDEX idx_sales_customer_id ON sales_transactions(customer_id);
CREATE INDEX idx_sales_product_id ON sales_transactions(product_id);
CREATE INDEX idx_sales_store_id ON sales_transactions(store_id);
CREATE INDEX idx_sales_transaction_id ON sales_transactions(transaction_id);

-- Customer indexes
CREATE INDEX idx_customers_segment ON customers(customer_segment);
CREATE INDEX idx_customers_registration_date ON customers(registration_date);
CREATE INDEX idx_customers_email ON customers(email);

-- Product indexes
CREATE INDEX idx_products_category ON products(category);
CREATE INDEX idx_products_active ON products(is_active);

-- Inventory movements indexes
CREATE INDEX idx_inventory_product_date ON inventory_movements(product_id, movement_date);
CREATE INDEX idx_inventory_store_date ON inventory_movements(store_id, movement_date);

-- Foot traffic indexes
CREATE INDEX idx_traffic_store_date ON foot_traffic(store_id, date);
CREATE INDEX idx_traffic_date_hour ON foot_traffic(date, hour);

-- Analytics indexes
CREATE INDEX idx_rfm_customer_date ON customer_rfm_analysis(customer_id, analysis_date);
CREATE INDEX idx_segmentation_customer ON customer_segmentation(customer_id);
CREATE INDEX idx_forecasts_product_date ON demand_forecasts(product_id, forecast_date);
CREATE INDEX idx_churn_customer_date ON churn_predictions(customer_id, prediction_date);
CREATE INDEX idx_recommendations_customer ON product_recommendations(customer_id);

-- ============================================================================
-- VIEWS FOR COMMON QUERIES
-- ============================================================================

-- Daily sales summary view
CREATE VIEW daily_sales_summary AS
SELECT 
    transaction_date,
    store_id,
    COUNT(DISTINCT transaction_id) as transaction_count,
    COUNT(line_item_id) as items_sold,
    SUM(quantity) as total_quantity,
    SUM(total_amount) as total_revenue,
    SUM(discount_amount) as total_discounts,
    AVG(total_amount) as avg_transaction_value
FROM sales_transactions
GROUP BY transaction_date, store_id;

-- Customer lifetime value view
CREATE VIEW customer_lifetime_value AS
SELECT 
    c.customer_id,
    c.first_name,
    c.last_name,
    c.registration_date,
    COUNT(DISTINCT s.transaction_id) as total_transactions,
    SUM(s.total_amount) as total_spent,
    AVG(s.total_amount) as avg_transaction_value,
    MAX(s.transaction_date) as last_purchase_date,
    CURRENT_DATE - MAX(s.transaction_date) as days_since_last_purchase
FROM customers c
LEFT JOIN sales_transactions s ON c.customer_id = s.customer_id
GROUP BY c.customer_id, c.first_name, c.last_name, c.registration_date;

-- Product performance view
CREATE VIEW product_performance AS
SELECT 
    p.product_id,
    p.product_name,
    p.category,
    p.price,
    COUNT(s.line_item_id) as times_sold,
    SUM(s.quantity) as total_quantity_sold,
    SUM(s.total_amount) as total_revenue,
    AVG(s.total_amount / s.quantity) as avg_selling_price
FROM products p
LEFT JOIN sales_transactions s ON p.product_id = s.product_id
GROUP BY p.product_id, p.product_name, p.category, p.price;

-- ============================================================================
-- FUNCTIONS AND PROCEDURES
-- ============================================================================

-- Function to calculate customer RFM scores
CREATE OR REPLACE FUNCTION calculate_rfm_scores(analysis_date_param DATE DEFAULT CURRENT_DATE)
RETURNS TABLE(
    customer_id VARCHAR(20),
    recency_days INTEGER,
    frequency_count INTEGER,
    monetary_value DECIMAL(12,2),
    recency_score INTEGER,
    frequency_score INTEGER,
    monetary_score INTEGER
) AS $$
BEGIN
    RETURN QUERY
    WITH customer_metrics AS (
        SELECT 
            c.customer_id,
            COALESCE(analysis_date_param - MAX(s.transaction_date), 9999) as recency_days,
            COUNT(DISTINCT s.transaction_id) as frequency_count,
            COALESCE(SUM(s.total_amount), 0) as monetary_value
        FROM customers c
        LEFT JOIN sales_transactions s ON c.customer_id = s.customer_id
        GROUP BY c.customer_id
    ),
    rfm_percentiles AS (
        SELECT 
            *,
            NTILE(5) OVER (ORDER BY recency_days DESC) as recency_score,
            NTILE(5) OVER (ORDER BY frequency_count ASC) as frequency_score,
            NTILE(5) OVER (ORDER BY monetary_value ASC) as monetary_score
        FROM customer_metrics
    )
    SELECT 
        rp.customer_id,
        rp.recency_days,
        rp.frequency_count,
        rp.monetary_value,
        rp.recency_score,
        rp.frequency_score,
        rp.monetary_score
    FROM rfm_percentiles rp;
END;
$$ LANGUAGE plpgsql;

-- Trigger to update updated_at timestamp
CREATE OR REPLACE FUNCTION update_updated_at_column()
RETURNS TRIGGER AS $$
BEGIN
    NEW.updated_at = CURRENT_TIMESTAMP;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

-- Apply update triggers to relevant tables
CREATE TRIGGER update_customers_updated_at BEFORE UPDATE ON customers
    FOR EACH ROW EXECUTE FUNCTION update_updated_at_column();

CREATE TRIGGER update_products_updated_at BEFORE UPDATE ON products
    FOR EACH ROW EXECUTE FUNCTION update_updated_at_column();

CREATE TRIGGER update_stores_updated_at BEFORE UPDATE ON stores
    FOR EACH ROW EXECUTE FUNCTION update_updated_at_column();

CREATE TRIGGER update_employees_updated_at BEFORE UPDATE ON employees
    FOR EACH ROW EXECUTE FUNCTION update_updated_at_column();

-- ============================================================================
-- SAMPLE DATA INSERTION (Optional - for testing)
-- ============================================================================

-- Insert sample store
INSERT INTO stores (store_id, store_name, address, city, state, country, store_type, phone) VALUES
('STORE_001', 'Smart Retail Flagship', '123 Main St', 'New York', 'NY', 'USA', 'Flagship', '555-0101'),
('STORE_002', 'Smart Retail Mall', '456 Mall Ave', 'Los Angeles', 'CA', 'USA', 'Mall', '555-0102');

-- Grant permissions (adjust as needed for your setup)
-- GRANT ALL PRIVILEGES ON ALL TABLES IN SCHEMA retail_analytics TO your_app_user;
-- GRANT ALL PRIVILEGES ON ALL SEQUENCES IN SCHEMA retail_analytics TO your_app_user;
-- GRANT EXECUTE ON ALL FUNCTIONS IN SCHEMA retail_analytics TO your_app_user;

-- Database setup complete
SELECT 'Smart Retail Analytics Database Schema Created Successfully!' as status;
