"""
FastAPI Application for Smart Retail Analytics Platform
REST API endpoints for all platform functionality
"""

from fastapi import FastAPI, HTTPException, Depends, BackgroundTasks, Query, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from fastapi.responses import JSONResponse, FileResponse
from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional, Union
from datetime import datetime, timedelta
import pandas as pd
import numpy as np
import json
import io
import zipfile
from pathlib import Path
import asyncio

from ..utils.logger import get_logger, log_performance
from ..utils.config_loader import get_config
from ..utils.database import get_database_health, execute_query, execute_non_query
from ..utils.sample_data_generator import SampleDataGenerator, generate_sample_data
from ..ml.customer_segmentation import CustomerSegmentation
from ..ml.demand_forecasting import DemandForecaster
from ..ml.anomaly_detection import AnomalyDetector
from ..ml.recommendation_engine import RecommendationEngine
from ..ml.churn_prediction import ChurnPredictor
from ..data_quality.validation_engine import DataValidationEngine
from ..data_quality.data_profiler import DataProfiler
from ..data_quality.quality_monitor import DataQualityMonitor
from .auth import get_auth_manager, get_current_user

logger = get_logger(__name__)
config = get_config()

# Initialize FastAPI app
app = FastAPI(
    title="Smart Retail Analytics API",
    description="Advanced AI/ML-powered retail analytics platform API",
    version="1.3.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Security
security = HTTPBearer()

# Pydantic models for request/response
class HealthResponse(BaseModel):
    status: str
    timestamp: datetime
    version: str
    database_status: Dict[str, Any]
    services_status: Dict[str, str]

class DataUploadResponse(BaseModel):
    message: str
    filename: str
    rows_processed: int
    processing_time: float

class ValidationRequest(BaseModel):
    dataset_name: str
    table_type: str = "generic"
    validation_rules: Optional[List[Dict[str, Any]]] = None

class ValidationResponse(BaseModel):
    dataset_name: str
    validation_timestamp: datetime
    overall_passed: bool
    total_rules: int
    passed_rules: int
    failed_rules: int
    validation_results: List[Dict[str, Any]]

class SegmentationRequest(BaseModel):
    n_clusters: Optional[int] = 5
    algorithm: str = "kmeans"
    include_demographics: bool = True

class SegmentationResponse(BaseModel):
    total_customers: int
    segments_created: int
    segmentation_timestamp: datetime
    segment_summary: List[Dict[str, Any]]

class ForecastRequest(BaseModel):
    product_ids: Optional[List[str]] = None
    forecast_horizon: int = 30
    model_type: str = "prophet"
    aggregate_level: str = "product"

class ForecastResponse(BaseModel):
    forecast_timestamp: datetime
    entities_forecasted: int
    forecast_horizon: int
    model_type: str
    forecast_summary: Dict[str, Any]

class AnomalyDetectionRequest(BaseModel):
    algorithm: str = "isolation_forest"
    contamination: float = 0.1
    detection_type: str = "transaction"  # transaction, customer

class AnomalyDetectionResponse(BaseModel):
    detection_timestamp: datetime
    total_records: int
    anomalies_detected: int
    anomaly_rate: float
    top_anomaly_reasons: Dict[str, int]

class RecommendationRequest(BaseModel):
    customer_id: str
    n_recommendations: int = 10
    method: str = "hybrid"

class RecommendationResponse(BaseModel):
    customer_id: str
    recommendations: List[Dict[str, Any]]
    method_used: str
    generation_timestamp: datetime

class ChurnPredictionRequest(BaseModel):
    customer_ids: Optional[List[str]] = None
    model_type: str = "random_forest"
    churn_threshold_days: int = 90

class ChurnPredictionResponse(BaseModel):
    prediction_timestamp: datetime
    customers_analyzed: int
    high_risk_customers: int
    churn_insights: List[Dict[str, Any]]

# Global variables for model instances
models = {
    'segmentation': None,
    'forecasting': None,
    'anomaly_detection': None,
    'recommendation': None,
    'churn_prediction': None
}

# API Endpoints

@app.get("/", response_model=Dict[str, str])
async def root():
    """Root endpoint with API information"""
    return {
        "message": "Smart Retail Analytics Platform API",
        "version": "1.3.0",
        "docs_url": "/docs",
        "health_check": "/health"
    }

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Comprehensive health check endpoint"""
    try:
        # Check database connectivity
        db_health = get_database_health()

        # Check services status
        services_status = {
            "api": "healthy",
            "database": "healthy" if db_health.get('database_accessible', False) else "unhealthy",
            "ml_models": "healthy" if any(models.values()) else "not_loaded",
            "data_quality": "healthy"
        }

        overall_status = "healthy" if all(
            status in ["healthy", "not_loaded"] for status in services_status.values()
        ) else "unhealthy"

        return HealthResponse(
            status=overall_status,
            timestamp=datetime.now(),
            version="1.3.0",
            database_status=db_health,
            services_status=services_status
        )

    except Exception as e:
        logger.error(f"Health check failed: {e}")
        raise HTTPException(status_code=500, detail="Health check failed")

# Authentication endpoints
@app.post("/auth/login")
async def login(credentials: Dict[str, str]):
    """User login endpoint"""
    try:
        username = credentials.get("username")
        password = credentials.get("password")

        if not username or password:
            raise HTTPException(status_code=400, detail="Username and password required")

        auth_manager = get_auth_manager()
        token = auth_manager.authenticate_user(username, password)
        if not token:
            raise HTTPException(status_code=401, detail="Invalid credentials")

        return {"access_token": token, "token_type": "bearer"}

    except Exception as e:
        logger.error(f"Login failed: {e}")
        raise HTTPException(status_code=500, detail="Login failed")

@app.post("/auth/logout")
async def logout(current_user: Dict = Depends(get_current_user)):
    """User logout endpoint"""
    # In a real implementation, you might invalidate the token
    return {"message": "Logged out successfully"}

# Data Management Endpoints
@app.post("/data/upload", response_model=DataUploadResponse)
async def upload_data(
    file: UploadFile = File(...),
    table_type: str = Query("generic", description="Type of data table"),
    current_user: Dict = Depends(get_current_user)
):
    """Upload CSV data file"""
    try:
        if not file.filename.endswith('.csv'):
            raise HTTPException(status_code=400, detail="Only CSV files are supported")

        start_time = datetime.now()

        # Read uploaded file
        content = await file.read()
        df = pd.read_csv(io.StringIO(content.decode('utf-8')))

        # Store data (in production, save to database or data lake)
        output_dir = Path("data/uploaded")
        output_dir.mkdir(exist_ok=True)

        timestamp_suffix = datetime.now().strftime("_%Y%m%d_%H%M%S")
        output_path = output_dir / f"{table_type}{timestamp_suffix}.csv"
        df.to_csv(output_path, index=False)

        processing_time = (datetime.now() - start_time).total_seconds()

        logger.info(f"Data uploaded: {file.filename}, {len(df)} rows processed")

        return DataUploadResponse(
            message="Data uploaded successfully",
            filename=str(output_path),
            rows_processed=len(df),
            processing_time=processing_time
        )

    except Exception as e:
        logger.error(f"Data upload failed: {e}")
        raise HTTPException(status_code=500, detail=f"Data upload failed: {str(e)}")

@app.get("/data/sample/{table_type}")
async def generate_sample_data_endpoint(
    table_type: str,
    n_records: int = Query(1000, ge=1, le=100000),
    current_user: Dict = Depends(get_current_user)
):
    """Generate sample data for testing"""
    try:
        generator = SampleDataGenerator()

        if table_type == "sales":
            data = generator.generate_sales_data(n_records)
        elif table_type == "customers":
            data = generator.generate_customer_data(n_records)
        elif table_type == "products":
            data = generator.generate_product_data(n_records)
        elif table_type == "complete":
            dataset = generator.generate_complete_dataset(
                n_customers=min(n_records, 1000),
                n_products=min(n_records, 500),
                n_transactions=n_records
            )
            # Return as zip file
            return await _create_dataset_zip(dataset)
        else:
            raise HTTPException(status_code=400, detail="Invalid table type")

        # Return CSV data
        output = io.StringIO()
        data.to_csv(output, index=False)
        output.seek(0)

        return FileResponse(
            path=None,
            media_type='text/csv',
            filename=f"{table_type}_sample_{n_records}.csv",
            content=output.getvalue()
        )

    except Exception as e:
        logger.error(f"Sample data generation failed: {e}")
        raise HTTPException(status_code=500, detail=f"Sample data generation failed: {str(e)}")

async def _create_dataset_zip(dataset: Dict[str, pd.DataFrame]) -> FileResponse:
    """Create zip file with complete dataset"""
    zip_buffer = io.BytesIO()

    with zipfile.ZipFile(zip_buffer, 'w', zipfile.ZIP_DEFLATED) as zip_file:
        for table_name, df in dataset.items():
            csv_buffer = io.StringIO()
            df.to_csv(csv_buffer, index=False)
            zip_file.writestr(f"{table_name}.csv", csv_buffer.getvalue())

    zip_buffer.seek(0)

    # Save temporarily and return file response
    temp_path = Path(f"temp_dataset_{datetime.now().strftime('%Y%m%d_%H%M%S')}.zip")
    with open(temp_path, 'wb') as f:
        f.write(zip_buffer.getvalue())

    return FileResponse(
        path=temp_path,
        media_type='application/zip',
        filename="retail_sample_dataset.zip"
    )

# Data Quality Endpoints
@app.post("/data-quality/validate", response_model=ValidationResponse)
async def validate_data(
    request: ValidationRequest,
    file: UploadFile = File(...),
    current_user: Dict = Depends(get_current_user)
):
    """Validate uploaded data quality"""
    try:
        # Read uploaded data
        content = await file.read()
        df = pd.read_csv(io.StringIO(content.decode('utf-8')))

        # Initialize validation engine
        validator = DataValidationEngine()

        # Create appropriate validation rules
        if request.table_type in ['sales', 'customers', 'products']:
            validator.create_default_rules(request.table_type)

        # Add custom rules if provided
        if request.validation_rules:
            for rule_config in request.validation_rules:
                rule = validator._create_rule_from_config(rule_config)
                if rule:
                    validator.add_rule(rule)

        # Run validation
        results = validator.validate_dataset(df, request.dataset_name)

        return ValidationResponse(
            dataset_name=results['dataset_name'],
            validation_timestamp=results['validation_timestamp'],
            overall_passed=results['overall_passed'],
            total_rules=results['total_rules'],
            passed_rules=results['passed_rules'],
            failed_rules=results['failed_rules'],
            validation_results=results['validation_results']
        )

    except Exception as e:
        logger.error(f"Data validation failed: {e}")
        raise HTTPException(status_code=500, detail=f"Data validation failed: {str(e)}")

@app.post("/data-quality/profile")
async def profile_data(
    file: UploadFile = File(...),
    dataset_name: str = Query("dataset"),
    current_user: Dict = Depends(get_current_user)
):
    """Generate data profile report"""
    try:
        # Read uploaded data
        content = await file.read()
        df = pd.read_csv(io.StringIO(content.decode('utf-8')))

        # Initialize profiler
        profiler = DataProfiler()

        # Generate profile
        profile = profiler.profile_dataset(df, dataset_name)

        return JSONResponse(content=profile)

    except Exception as e:
        logger.error(f"Data profiling failed: {e}")
        raise HTTPException(status_code=500, detail=f"Data profiling failed: {str(e)}")

@app.get("/data-quality/monitor/{dataset_name}")
async def get_quality_metrics(
    dataset_name: str,
    days: int = Query(7, ge=1, le=365),
    current_user: Dict = Depends(get_current_user)
):
    """Get data quality metrics and trends"""
    try:
        monitor = DataQualityMonitor()
        trends = monitor.get_quality_trends(dataset_name, days)

        return JSONResponse(content=trends)

    except Exception as e:
        logger.error(f"Quality metrics retrieval failed: {e}")
        raise HTTPException(status_code=500, detail=f"Quality metrics retrieval failed: {str(e)}")

# Machine Learning Endpoints
@app.post("/ml/segmentation", response_model=SegmentationResponse)
async def customer_segmentation(
    request: SegmentationRequest,
    sales_file: UploadFile = File(...),
    customers_file: Optional[UploadFile] = File(None),
    current_user: Dict = Depends(get_current_user)
):
    """Perform customer segmentation analysis"""
    try:
        # Read sales data
        sales_content = await sales_file.read()
        sales_df = pd.read_csv(io.StringIO(sales_content.decode('utf-8')))

        # Read customer data if provided
        customers_df = None
        if customers_file:
            customers_content = await customers_file.read()
            customers_df = pd.read_csv(io.StringIO(customers_content.decode('utf-8')))

        # Initialize segmentation model
        segmenter = CustomerSegmentation(
            n_clusters=request.n_clusters,
            algorithm=request.algorithm
        )

        # Calculate RFM features
        rfm_data = segmenter.calculate_rfm_features(sales_df, customers_df)

        # Perform segmentation
        segmenter.fit_predict(rfm_data)

        # Get segment summary
        segment_summary = segmenter.get_segment_summary()

        # Store model globally
        models['segmentation'] = segmenter

        return SegmentationResponse(
            total_customers=len(rfm_data),
            segments_created=request.n_clusters,
            segmentation_timestamp=datetime.now(),
            segment_summary=segment_summary.to_dict('records')
        )

    except Exception as e:
        logger.error(f"Customer segmentation failed: {e}")
        raise HTTPException(status_code=500, detail=f"Customer segmentation failed: {str(e)}")

@app.post("/ml/forecasting", response_model=ForecastResponse)
async def demand_forecasting(
    request: ForecastRequest,
    sales_file: UploadFile = File(...),
    products_file: Optional[UploadFile] = File(None),
    current_user: Dict = Depends(get_current_user)
):
    """Perform demand forecasting"""
    try:
        # Read sales data
        sales_content = await sales_file.read()
        sales_df = pd.read_csv(io.StringIO(sales_content.decode('utf-8')))

        # Read product data if provided
        products_df = None
        if products_file:
            products_content = await products_file.read()
            products_df = pd.read_csv(io.StringIO(products_content.decode('utf-8')))

        # Initialize forecasting model
        forecaster = DemandForecaster(
            model_type=request.model_type,
            forecast_horizon=request.forecast_horizon
        )

        # Prepare time series data
        forecaster.prepare_time_series_data(
            sales_df, products_df, aggregate_level=request.aggregate_level
        )

        # Train models
        forecaster.train_all_models()

        # Generate forecasts
        all_forecasts = forecaster.generate_all_forecasts(request.forecast_horizon)

        # Get forecast summary
        forecast_summary = forecaster.get_forecast_summary()

        # Store model globally
        models['forecasting'] = forecaster

        return ForecastResponse(
            forecast_timestamp=datetime.now(),
            entities_forecasted=len(all_forecasts),
            forecast_horizon=request.forecast_horizon,
            model_type=request.model_type,
            forecast_summary=forecast_summary.to_dict('records')
        )

    except Exception as e:
        logger.error(f"Demand forecasting failed: {e}")
        raise HTTPException(status_code=500, detail=f"Demand forecasting failed: {str(e)}")

@app.post("/ml/anomaly-detection", response_model=AnomalyDetectionResponse)
async def anomaly_detection(
    request: AnomalyDetectionRequest,
    transactions_file: UploadFile = File(...),
    customers_file: Optional[UploadFile] = File(None),
    current_user: Dict = Depends(get_current_user)
):
    """Perform anomaly detection"""
    try:
        # Read transaction data
        transactions_content = await transactions_file.read()
        transactions_df = pd.read_csv(io.StringIO(transactions_content.decode('utf-8')))

        # Initialize anomaly detector
        detector = AnomalyDetector(
            contamination=request.contamination,
            algorithm=request.algorithm
        )

        if request.detection_type == "transaction":
            # Prepare transaction features
            features = detector.prepare_transaction_features(transactions_df)

            # Train and detect anomalies
            detector.fit_transaction_anomalies(features)
            results = detector.detect_transaction_anomalies(features)

        elif request.detection_type == "customer":
            if not customers_file:
                raise HTTPException(status_code=400, detail="Customer file required for customer anomaly detection")

            customers_content = await customers_file.read()
            customers_df = pd.read_csv(io.StringIO(customers_content.decode('utf-8')))

            # Prepare customer features
            features = detector.prepare_customer_features(customers_df, transactions_df)

            # Train and detect anomalies
            detector.fit_customer_anomalies(features)
            results = detector.detect_customer_anomalies(features)

        else:
            raise HTTPException(status_code=400, detail="Invalid detection type")

        # Get anomaly summary
        summary = detector.get_anomaly_summary(results)

        # Store model globally
        models['anomaly_detection'] = detector

        return AnomalyDetectionResponse(
            detection_timestamp=datetime.now(),
            total_records=summary['total_records'],
            anomalies_detected=summary['total_anomalies'],
            anomaly_rate=summary['anomaly_rate'],
            top_anomaly_reasons=summary.get('top_anomaly_reasons', {})
        )

    except Exception as e:
        logger.error(f"Anomaly detection failed: {e}")
        raise HTTPException(status_code=500, detail=f"Anomaly detection failed: {str(e)}")

@app.post("/ml/recommendations", response_model=RecommendationResponse)
async def product_recommendations(
    request: RecommendationRequest,
    sales_file: UploadFile = File(...),
    products_file: UploadFile = File(...),
    current_user: Dict = Depends(get_current_user)
):
    """Generate product recommendations"""
    try:
        # Read data files
        sales_content = await sales_file.read()
        sales_df = pd.read_csv(io.StringIO(sales_content.decode('utf-8')))

        products_content = await products_file.read()
        products_df = pd.read_csv(io.StringIO(products_content.decode('utf-8')))

        # Initialize recommendation engine
        engine = RecommendationEngine(
            method=request.method,
            n_recommendations=request.n_recommendations
        )

        # Prepare data and train models
        engine.prepare_data(sales_df, products_df)
        engine.train_all_models()

        # Generate recommendations
        recommendations = engine.get_recommendations(
            request.customer_id, request.n_recommendations
        )

        # Format recommendations
        formatted_recs = [
            {"product_id": prod_id, "score": float(score), "rank": i+1}
            for i, (prod_id, score) in enumerate(recommendations)
        ]

        # Store model globally
        models['recommendation'] = engine

        return RecommendationResponse(
            customer_id=request.customer_id,
            recommendations=formatted_recs,
            method_used=request.method,
            generation_timestamp=datetime.now()
        )

    except Exception as e:
        logger.error(f"Product recommendations failed: {e}")
        raise HTTPException(status_code=500, detail=f"Product recommendations failed: {str(e)}")

@app.post("/ml/churn-prediction", response_model=ChurnPredictionResponse)
async def churn_prediction(
    request: ChurnPredictionRequest,
    sales_file: UploadFile = File(...),
    customers_file: UploadFile = File(...),
    current_user: Dict = Depends(get_current_user)
):
    """Predict customer churn"""
    try:
        # Read data files
        sales_content = await sales_file.read()
        sales_df = pd.read_csv(io.StringIO(sales_content.decode('utf-8')))

        customers_content = await customers_file.read()
        customers_df = pd.read_csv(io.StringIO(customers_content.decode('utf-8')))

        # Initialize churn predictor
        predictor = ChurnPredictor(
            model_type=request.model_type,
            churn_threshold_days=request.churn_threshold_days
        )

        # Prepare features
        churn_data = predictor.prepare_churn_features(sales_df, customers_df)

        # Train model
        predictor.train_model(churn_data, optimize_hyperparameters=False)

        # Generate predictions
        predictions = predictor.predict_churn_probability(churn_data)

        # Filter customers if specified
        if request.customer_ids:
            predictions = predictions[predictions['customer_id'].isin(request.customer_ids)]

        # Get high-risk customers
        high_risk = predictions[predictions['churn_risk_level'] == 'High']

        # Generate insights for high-risk customers (limit to top 10)
        churn_insights = []
        for _, row in high_risk.head(10).iterrows():
            insights = predictor.get_churn_insights(row['customer_id'], churn_data)
            churn_insights.append(insights)

        # Store model globally
        models['churn_prediction'] = predictor

        return ChurnPredictionResponse(
            prediction_timestamp=datetime.now(),
            customers_analyzed=len(predictions),
            high_risk_customers=len(high_risk),
            churn_insights=churn_insights
        )

    except Exception as e:
        logger.error(f"Churn prediction failed: {e}")
        raise HTTPException(status_code=500, detail=f"Churn prediction failed: {str(e)}")

# Model Management Endpoints
@app.get("/ml/models/status")
async def get_models_status(current_user: Dict = Depends(get_current_user)):
    """Get status of loaded ML models"""
    status = {}
    for model_name, model in models.items():
        status[model_name] = {
            "loaded": model is not None,
            "type": type(model).__name__ if model else None,
            "last_updated": datetime.now().isoformat() if model else None
        }

    return JSONResponse(content=status)

@app.delete("/ml/models/{model_name}")
async def unload_model(model_name: str, current_user: Dict = Depends(get_current_user)):
    """Unload a specific ML model"""
    if model_name in models:
        models[model_name] = None
        return {"message": f"Model {model_name} unloaded successfully"}
    else:
        raise HTTPException(status_code=404, detail="Model not found")

# System Management Endpoints
@app.get("/system/stats")
async def get_system_stats(current_user: Dict = Depends(get_current_user)):
    """Get system statistics"""
    try:
        import psutil

        stats = {
            "cpu_usage": psutil.cpu_percent(),
            "memory_usage": psutil.virtual_memory().percent,
            "disk_usage": psutil.disk_usage('/').percent,
            "uptime": datetime.now().isoformat(),
            "loaded_models": sum(1 for model in models.values() if model is not None)
        }

        return JSONResponse(content=stats)

    except ImportError:
        return {"message": "System stats not available (psutil not installed)"}
    except Exception as e:
        logger.error(f"System stats retrieval failed: {e}")
        raise HTTPException(status_code=500, detail="System stats retrieval failed")

# Error handlers
@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    return JSONResponse(
        status_code=exc.status_code,
        content={"detail": exc.detail, "timestamp": datetime.now().isoformat()}
    )

@app.exception_handler(Exception)
async def general_exception_handler(request, exc):
    logger.error(f"Unhandled exception: {exc}")
    return JSONResponse(
        status_code=500,
        content={
            "detail": "Internal server error",
            "timestamp": datetime.now().isoformat()
        }
    )

def get_app() -> FastAPI:
    """Get FastAPI application instance"""
    return app

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
