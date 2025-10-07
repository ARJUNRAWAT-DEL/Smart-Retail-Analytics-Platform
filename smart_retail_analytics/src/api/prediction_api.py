"""
FastAPI endpoints for ML model predictions and serving
"""

from fastapi import FastAPI, HTTPException, BackgroundTasks, Depends
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional
import pandas as pd
import numpy as np
from datetime import datetime, date
import asyncio
import uvicorn

from ..ml.customer_segmentation import CustomerSegmentation
from ..ml.demand_forecasting import DemandForecaster
from ..utils.logger import get_logger
from ..utils.config_loader import get_config
from ..utils.database import get_database_manager

logger = get_logger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Smart Retail Analytics API",
    description="AI/ML-powered retail analytics prediction API",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global model instances
customer_segmentation_model = CustomerSegmentation()
demand_forecaster = DemandForecaster()
db_manager = get_database_manager()

# ...existing code for Pydantic models...

class CustomerSegmentRequest(BaseModel):
    customer_id: str
    recency_days: Optional[int] = None
    frequency_count: Optional[int] = None
    monetary_total: Optional[float] = None

class CustomerSegmentResponse(BaseModel):
    customer_id: str
    segment_id: int
    segment_name: str
    confidence_score: float
    rfm_scores: Dict[str, float]
    prediction_date: date

class DemandForecastRequest(BaseModel):
    product_id: str
    horizon_days: int = Field(default=30, ge=1, le=365)
    start_date: Optional[str] = None
    end_date: Optional[str] = None

class DemandForecastResponse(BaseModel):
    product_id: str
    forecast_horizon: int
    forecast_data: List[Dict[str, Any]]
    models_used: List[str]
    ensemble_metrics: Dict[str, float]
    generated_at: datetime

class BatchPredictionRequest(BaseModel):
    customer_ids: List[str] = Field(max_items=1000)
    prediction_type: str = Field(regex="^(segmentation|churn)$")

class HealthResponse(BaseModel):
    status: str
    timestamp: datetime
    models_loaded: Dict[str, bool]
    database_connected: bool

class ModelTrainingRequest(BaseModel):
    model_type: str = Field(regex="^(customer_segmentation|demand_forecasting)$")
    parameters: Optional[Dict[str, Any]] = None
    force_retrain: bool = False

class ModelStatusResponse(BaseModel):
    model_type: str
    is_trained: bool
    training_date: Optional[datetime]
    model_version: str
    performance_metrics: Optional[Dict[str, float]]

# ...existing code for dependency functions and health check...

async def get_customer_segmentation_model():
    """Dependency to get customer segmentation model"""
    return customer_segmentation_model

async def get_demand_forecaster():
    """Dependency to get demand forecaster model"""
    return demand_forecaster

@app.get("/", response_model=HealthResponse)
@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    try:
        # Check database connection
        db_connected = True
        try:
            db_manager._test_connection()
        except Exception:
            db_connected = False
        
        return HealthResponse(
            status="healthy",
            timestamp=datetime.now(),
            models_loaded={
                "customer_segmentation": customer_segmentation_model.is_trained,
                "demand_forecasting": demand_forecaster.is_trained
            },
            database_connected=db_connected
        )
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        raise HTTPException(status_code=500, detail="Service unhealthy")

# ...existing code for customer segmentation endpoints...

@app.post("/predict/customer-segment", response_model=CustomerSegmentResponse)
async def predict_customer_segment(
    request: CustomerSegmentRequest,
    model: CustomerSegmentation = Depends(get_customer_segmentation_model)
):
    """Predict customer segment for a single customer"""
    try:
        # Prepare customer data
        if any([request.recency_days, request.frequency_count, request.monetary_total]):
            # Use provided RFM data
            customer_data = pd.DataFrame([{
                'customer_id': request.customer_id,
                'recency_days': request.recency_days or 0,
                'frequency_count': request.frequency_count or 0,
                'monetary_total': request.monetary_total or 0.0,
                'avg_order_value': (request.monetary_total or 0) / max(request.frequency_count or 1, 1),
                'total_quantity': request.frequency_count or 0
            }])
        else:
            # Load customer data from database
            query = """
            SELECT 
                c.customer_id,
                COALESCE(EXTRACT(DAYS FROM (CURRENT_DATE - MAX(s.transaction_date))), 9999) as recency_days,
                COUNT(DISTINCT s.transaction_id) as frequency_count,
                COALESCE(SUM(s.total_amount), 0) as monetary_total,
                COALESCE(AVG(s.total_amount), 0) as avg_order_value,
                COALESCE(SUM(s.quantity), 0) as total_quantity
            FROM retail_analytics.customers c
            LEFT JOIN retail_analytics.sales_transactions s ON c.customer_id = s.customer_id
            WHERE c.customer_id = %s
            GROUP BY c.customer_id
            """
            
            customer_data = db_manager.execute_query(query, {'customer_id': request.customer_id})
            
            if customer_data.empty:
                raise HTTPException(status_code=404, detail="Customer not found")
        
        # Make prediction
        if not model.is_trained:
            # Train model if not already trained
            model.fit_predict()
        
        predictions = model.predict(customer_data)
        segment_id = int(predictions[0])
        
        # Get segment information
        segment_info = model.segment_profiles.get(segment_id, {})
        
        # Calculate RFM scores
        rfm_scored = model.create_rfm_scores(customer_data)
        
        response = CustomerSegmentResponse(
            customer_id=request.customer_id,
            segment_id=segment_id,
            segment_name=segment_info.get('segment_name', f'Segment {segment_id}'),
            confidence_score=0.95,  # Placeholder - implement actual confidence scoring
            rfm_scores={
                'recency': float(rfm_scored.iloc[0]['recency_score']) if 'recency_score' in rfm_scored.columns else 0.0,
                'frequency': float(rfm_scored.iloc[0]['frequency_score']) if 'frequency_score' in rfm_scored.columns else 0.0,
                'monetary': float(rfm_scored.iloc[0]['monetary_score']) if 'monetary_score' in rfm_scored.columns else 0.0
            },
            prediction_date=date.today()
        )
        
        logger.info(f"Customer segmentation prediction completed for {request.customer_id}")
        return response
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Customer segmentation prediction failed: {e}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

# ...existing code for demand forecasting endpoints...

@app.post("/predict/demand-forecast", response_model=DemandForecastResponse)
async def predict_demand_forecast(
    request: DemandForecastRequest,
    forecaster: DemandForecaster = Depends(get_demand_forecaster)
):
    """Generate demand forecast for a product"""
    try:
        # Validate product exists
        product_query = "SELECT product_id, product_name FROM retail_analytics.products WHERE product_id = %s"
        product_info = db_manager.execute_query(product_query, {'product_id': request.product_id})
        
        if product_info.empty:
            raise HTTPException(status_code=404, detail="Product not found")
        
        # Generate forecast
        forecast_results = forecaster.forecast_product_demand(
            product_id=request.product_id,
            horizon=request.horizon_days
        )
        
        if not forecast_results:
            raise HTTPException(status_code=500, detail="No forecast models available")
        
        # Create ensemble forecast
        ensemble_forecast = forecaster.ensemble_forecast(forecast_results)
        
        # Prepare forecast data
        forecast_data = []
        for _, row in ensemble_forecast.iterrows():
            forecast_data.append({
                'date': row['ds'].isoformat(),
                'predicted_demand': float(row['ensemble_forecast']),
                'lower_bound': float(row['ensemble_lower']),
                'upper_bound': float(row['ensemble_upper'])
            })
        
        # Calculate ensemble metrics
        individual_forecasts = [df['forecast'].values for df in forecast_results.values()]
        if len(individual_forecasts) > 1:
            forecast_std = np.std([np.mean(f) for f in individual_forecasts])
            ensemble_metrics = {
                'model_agreement': max(0, 1 - (forecast_std / np.mean(ensemble_forecast['ensemble_forecast']))),
                'average_daily_demand': float(np.mean(ensemble_forecast['ensemble_forecast'])),
                'total_predicted_demand': float(np.sum(ensemble_forecast['ensemble_forecast']))
            }
        else:
            ensemble_metrics = {
                'model_agreement': 1.0,
                'average_daily_demand': float(np.mean(ensemble_forecast['ensemble_forecast'])),
                'total_predicted_demand': float(np.sum(ensemble_forecast['ensemble_forecast']))
            }
        
        response = DemandForecastResponse(
            product_id=request.product_id,
            forecast_horizon=request.horizon_days,
            forecast_data=forecast_data,
            models_used=list(forecast_results.keys()),
            ensemble_metrics=ensemble_metrics,
            generated_at=datetime.now()
        )
        
        logger.info(f"Demand forecast generated for {request.product_id}: {request.horizon_days} days")
        return response
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Demand forecast failed: {e}")
        raise HTTPException(status_code=500, detail=f"Forecast failed: {str(e)}")


# Model Management Endpoints
@app.post("/models/train/customer-segmentation")
async def train_customer_segmentation_model(background_tasks: BackgroundTasks):
    """Trigger customer segmentation model training"""
    def train_model():
        try:
            results = customer_segmentation_model.fit_predict()
            logger.info(f"Customer segmentation model trained successfully: {results['n_customers_segmented']} customers")
        except Exception as e:
            logger.error(f"Customer segmentation model training failed: {e}")
    
    background_tasks.add_task(train_model)
    
    return {
        'message': 'Customer segmentation model training started',
        'status': 'training_initiated',
        'timestamp': datetime.now()
    }


@app.post("/models/train/demand-forecasting/{product_id}")
async def train_demand_forecasting_model(product_id: str, background_tasks: BackgroundTasks):
    """Trigger demand forecasting model training for specific product"""
    def train_model():
        try:
            results = demand_forecaster.train_models(product_id)
            logger.info(f"Demand forecasting model trained for {product_id}: {results['success']}")
        except Exception as e:
            logger.error(f"Demand forecasting model training failed for {product_id}: {e}")
    
    background_tasks.add_task(train_model)
    
    return {
        'message': f'Demand forecasting model training started for product {product_id}',
        'status': 'training_initiated',
        'product_id': product_id,
        'timestamp': datetime.now()
    }


@app.get("/models/status", response_model=List[ModelStatusResponse])
async def get_models_status():
    """Get status of all ML models"""
    models_status = []
    
    # Customer segmentation model status
    models_status.append(ModelStatusResponse(
        model_type="customer_segmentation",
        is_trained=customer_segmentation_model.is_trained,
        training_date=customer_segmentation_model.training_date,
        model_version=customer_segmentation_model.model_version,
        performance_metrics={}  # Add actual metrics if available
    ))
    
    # Demand forecasting model status
    models_status.append(ModelStatusResponse(
        model_type="demand_forecasting",
        is_trained=demand_forecaster.is_trained,
        training_date=demand_forecaster.training_date,
        model_version=demand_forecaster.model_version,
        performance_metrics={}  # Add actual metrics if available
    ))
    
    return models_status


@app.get("/models/{model_type}/predictions/recent")
async def get_recent_predictions(model_type: str, limit: int = 100):
    """Get recent predictions from a specific model"""
    try:
        if model_type == "customer_segmentation":
            query = """
            SELECT customer_id, segment_name, confidence_score, analysis_date
            FROM retail_analytics.customer_segmentation
            ORDER BY created_at DESC
            LIMIT %s
            """
        elif model_type == "demand_forecasting":
            query = """
            SELECT product_id, forecast_date, predicted_demand, model_name
            FROM retail_analytics.demand_forecasts
            ORDER BY created_at DESC
            LIMIT %s
            """
        else:
            raise HTTPException(status_code=400, detail="Invalid model type")
        
        results = db_manager.execute_query(query, {'limit': limit})
        
        return {
            'model_type': model_type,
            'recent_predictions': results.to_dict('records'),
            'count': len(results),
            'retrieved_at': datetime.now()
        }
        
    except Exception as e:
        logger.error(f"Failed to get recent predictions for {model_type}: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to retrieve predictions: {str(e)}")


# Analytics and Reporting Endpoints
@app.get("/analytics/customer-segments/distribution")
async def get_customer_segment_distribution():
    """Get distribution of customers across segments"""
    try:
        query = """
        SELECT 
            segment_name,
            COUNT(*) as customer_count,
            ROUND(AVG(confidence_score), 3) as avg_confidence,
            COUNT(*) * 100.0 / SUM(COUNT(*)) OVER() as percentage
        FROM retail_analytics.customer_segmentation
        WHERE analysis_date = (SELECT MAX(analysis_date) FROM retail_analytics.customer_segmentation)
        GROUP BY segment_name
        ORDER BY customer_count DESC
        """
        
        results = db_manager.execute_query(query)
        
        return {
            'segment_distribution': results.to_dict('records'),
            'total_customers': int(results['customer_count'].sum()),
            'analysis_date': datetime.now().date()
        }
        
    except Exception as e:
        logger.error(f"Failed to get customer segment distribution: {e}")
        raise HTTPException(status_code=500, detail=f"Analytics query failed: {str(e)}")


@app.get("/analytics/demand-forecast/accuracy")
async def get_forecast_accuracy():
    """Get demand forecasting accuracy metrics"""
    try:
        query = """
        SELECT 
            model_name,
            COUNT(*) as forecast_count,
            AVG(accuracy_score) as avg_accuracy,
            AVG(predicted_demand) as avg_predicted_demand
        FROM retail_analytics.demand_forecasts
        WHERE created_at >= CURRENT_DATE - INTERVAL '30 days'
        GROUP BY model_name
        ORDER BY avg_accuracy DESC
        """
        
        results = db_manager.execute_query(query)
        
        return {
            'model_accuracy': results.to_dict('records'),
            'evaluation_period': '30 days',
            'retrieved_at': datetime.now()
        }
        
    except Exception as e:
        logger.error(f"Failed to get forecast accuracy: {e}")
        raise HTTPException(status_code=500, detail=f"Analytics query failed: {str(e)}")


# Batch Processing Endpoints
@app.post("/batch/customer-segments")
async def batch_predict_customer_segments(
    request: BatchPredictionRequest,
    background_tasks: BackgroundTasks
):
    """Batch prediction for customer segments"""
    try:
        if len(request.customer_ids) > 1000:
            raise HTTPException(status_code=400, detail="Maximum 1000 customers per batch")
        
        def process_batch():
            try:
                # Load customer data
                customer_ids_str = "','".join(request.customer_ids)
                query = f"""
                SELECT 
                    c.customer_id,
                    COALESCE(EXTRACT(DAYS FROM (CURRENT_DATE - MAX(s.transaction_date))), 9999) as recency_days,
                    COUNT(DISTINCT s.transaction_id) as frequency_count,
                    COALESCE(SUM(s.total_amount), 0) as monetary_total,
                    COALESCE(AVG(s.total_amount), 0) as avg_order_value,
                    COALESCE(SUM(s.quantity), 0) as total_quantity
                FROM retail_analytics.customers c
                LEFT JOIN retail_analytics.sales_transactions s ON c.customer_id = s.customer_id
                WHERE c.customer_id IN ('{customer_ids_str}')
                GROUP BY c.customer_id
                """
                
                customer_data = db_manager.execute_query(query)
                
                if customer_data.empty:
                    logger.error("No customers found for batch processing")
                    return
                
                # Make predictions
                if not customer_segmentation_model.is_trained:
                    customer_segmentation_model.fit_predict()
                
                predictions = customer_segmentation_model.predict(customer_data)
                
                # Save batch results
                batch_results = []
                for i, row in customer_data.iterrows():
                    segment_id = int(predictions[i])
                    segment_info = customer_segmentation_model.segment_profiles.get(segment_id, {})
                    
                    batch_results.append({
                        'customer_id': row['customer_id'],
                        'segment_id': segment_id,
                        'segment_name': segment_info.get('segment_name', f'Segment {segment_id}'),
                        'confidence_score': 0.95,
                        'analysis_date': datetime.now().date(),
                        'model_version': customer_segmentation_model.model_version
                    })
                
                # Insert results to database
                results_df = pd.DataFrame(batch_results)
                db_manager.insert_dataframe(
                    results_df, 'customer_segmentation',
                    schema='retail_analytics', if_exists='append'
                )
                
                logger.info(f"Batch customer segmentation completed for {len(batch_results)} customers")
                
            except Exception as e:
                logger.error(f"Batch processing failed: {e}")
        
        background_tasks.add_task(process_batch)
        
        return {
            'batch_id': f"batch_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            'status': 'processing',
            'customer_count': len(request.customer_ids),
            'started_at': datetime.now()
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Batch prediction request failed: {e}")
        raise HTTPException(status_code=500, detail=f"Batch processing failed: {str(e)}")


# Data Export Endpoints
@app.get("/export/customer-segments")
async def export_customer_segments(format: str = "csv"):
    """Export customer segmentation results"""
    try:
        query = """
        SELECT 
            cs.customer_id,
            c.first_name,
            c.last_name,
            c.email,
            cs.segment_name,
            cs.confidence_score,
            cs.analysis_date
        FROM retail_analytics.customer_segmentation cs
        JOIN retail_analytics.customers c ON cs.customer_id = c.customer_id
        WHERE cs.analysis_date = (SELECT MAX(analysis_date) FROM retail_analytics.customer_segmentation)
        ORDER BY cs.segment_name, c.customer_id
        """
        
        results = db_manager.execute_query(query)
        
        if format.lower() == 'json':
            return {
                'data': results.to_dict('records'),
                'count': len(results),
                'exported_at': datetime.now()
            }
        else:
            # For CSV, you might want to return a file download response
            return {
                'message': 'Export completed',
                'format': format,
                'record_count': len(results),
                'exported_at': datetime.now()
            }
            
    except Exception as e:
        logger.error(f"Export failed: {e}")
        raise HTTPException(status_code=500, detail=f"Export failed: {str(e)}")


# Application startup and shutdown events
@app.on_event("startup")
async def startup_event():
    """Initialize models and connections on startup"""
    logger.info("Starting Smart Retail Analytics API...")
    
    try:
        # Test database connection
        db_manager._test_connection()
        logger.info("Database connection established")
        
        # Initialize models (optional - can be done on first request)
        # This might take time, so consider doing it asynchronously
        
        logger.info("Smart Retail Analytics API started successfully")
        
    except Exception as e:
        logger.error(f"Startup failed: {e}")


@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup on shutdown"""
    logger.info("Shutting down Smart Retail Analytics API...")
    
    try:
        # Close database connections
        db_manager.close()
        logger.info("Database connections closed")
        
        logger.info("Smart Retail Analytics API shutdown complete")
        
    except Exception as e:
        logger.error(f"Shutdown error: {e}")


# Run the application
if __name__ == "__main__":
    # Get configuration
    api_config = get_config('api', {})
    host = api_config.get('host', 'localhost')
    port = api_config.get('port', 8000)
    workers = api_config.get('workers', 1)
    
    logger.info(f"Starting FastAPI server on {host}:{port}")
    
    uvicorn.run(
        "prediction_api:app",
        host=host,
        port=port,
        workers=workers,
        reload=True,  # Set to False in production
        log_level="info"
    )
