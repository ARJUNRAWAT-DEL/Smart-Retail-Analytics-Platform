"""
WebSocket Handler for Smart Retail Analytics Platform
Real-time data streaming and notifications
"""

from fastapi import WebSocket, WebSocketDisconnect
from typing import List, Dict, Any, Optional
import asyncio
import json
from datetime import datetime
import threading
from queue import Queue
import time

from ..utils.logger import get_logger
from ..utils.config_loader import get_config
from ..data_quality.quality_monitor import DataQualityMonitor

logger = get_logger(__name__)


class ConnectionManager:
    """Manages WebSocket connections and broadcasting"""

    def __init__(self):
        self.active_connections: List[WebSocket] = []
        self.connection_info: Dict[WebSocket, Dict[str, Any]] = {}

    async def connect(self, websocket: WebSocket, client_info: Dict[str, Any] = None):
        """Accept new WebSocket connection"""
        await websocket.accept()
        self.active_connections.append(websocket)
        self.connection_info[websocket] = client_info or {}
        logger.info(f"WebSocket connected: {len(self.active_connections)} active connections")

    def disconnect(self, websocket: WebSocket):
        """Remove WebSocket connection"""
        if websocket in self.active_connections:
            self.active_connections.remove(websocket)
            del self.connection_info[websocket]
            logger.info(f"WebSocket disconnected: {len(self.active_connections)} active connections")

    async def send_personal_message(self, message: str, websocket: WebSocket):
        """Send message to specific WebSocket"""
        try:
            await websocket.send_text(message)
        except Exception as e:
            logger.error(f"Failed to send personal message: {e}")
            self.disconnect(websocket)

    async def send_personal_json(self, data: Dict[str, Any], websocket: WebSocket):
        """Send JSON data to specific WebSocket"""
        try:
            await websocket.send_json(data)
        except Exception as e:
            logger.error(f"Failed to send personal JSON: {e}")
            self.disconnect(websocket)

    async def broadcast_message(self, message: str):
        """Broadcast message to all connected clients"""
        disconnected = []
        for connection in self.active_connections:
            try:
                await connection.send_text(message)
            except Exception as e:
                logger.error(f"Failed to broadcast message: {e}")
                disconnected.append(connection)

        # Clean up disconnected clients
        for connection in disconnected:
            self.disconnect(connection)

    async def broadcast_json(self, data: Dict[str, Any], filter_func=None):
        """Broadcast JSON data to all or filtered connections"""
        disconnected = []
        for connection in self.active_connections:
            try:
                # Apply filter if provided
                if filter_func and not filter_func(self.connection_info.get(connection, {})):
                    continue

                await connection.send_json(data)
            except Exception as e:
                logger.error(f"Failed to broadcast JSON: {e}")
                disconnected.append(connection)

        # Clean up disconnected clients
        for connection in disconnected:
            self.disconnect(connection)


class WebSocketManager:
    """Main WebSocket manager for the platform"""

    def __init__(self):
        self.manager = ConnectionManager()
        self.config = get_config()

        # Background tasks
        self.background_tasks = []
        self.is_running = False

        # Data streams
        self.data_streams = {}
        self.quality_monitor = DataQualityMonitor()

        # Message queue for async processing
        self.message_queue = Queue()

    async def connect_client(self, websocket: WebSocket, client_type: str = "dashboard",
                            user_id: str = None, subscriptions: List[str] = None):
        """Connect a new WebSocket client"""
        client_info = {
            "client_type": client_type,
            "user_id": user_id,
            "subscriptions": subscriptions or [],
            "connected_at": datetime.now(),
            "last_activity": datetime.now()
        }

        await self.manager.connect(websocket, client_info)

        # Send welcome message
        welcome_message = {
            "type": "connection",
            "status": "connected",
            "timestamp": datetime.now().isoformat(),
            "available_streams": list(self.data_streams.keys()),
            "client_info": {
                "client_type": client_type,
                "subscriptions": subscriptions
            }
        }

        await self.manager.send_personal_json(welcome_message, websocket)

    async def handle_client_message(self, websocket: WebSocket, message: Dict[str, Any]):
        """Handle incoming messages from WebSocket clients"""
        try:
            message_type = message.get("type")

            if message_type == "subscribe":
                await self._handle_subscription(websocket, message)
            elif message_type == "unsubscribe":
                await self._handle_unsubscription(websocket, message)
            elif message_type == "request_data":
                await self._handle_data_request(websocket, message)
            elif message_type == "ping":
                await self._handle_ping(websocket, message)
            else:
                await self._handle_unknown_message(websocket, message)

        except Exception as e:
            logger.error(f"Error handling WebSocket message: {e}")
            error_response = {
                "type": "error",
                "message": f"Failed to process message: {str(e)}",
                "timestamp": datetime.now().isoformat()
            }
            await self.manager.send_personal_json(error_response, websocket)

    async def _handle_subscription(self, websocket: WebSocket, message: Dict[str, Any]):
        """Handle stream subscription request"""
        streams = message.get("streams", [])
        client_info = self.manager.connection_info.get(websocket, {})

        # Add streams to client subscriptions
        current_subscriptions = set(client_info.get("subscriptions", []))
        new_subscriptions = current_subscriptions.union(set(streams))
        client_info["subscriptions"] = list(new_subscriptions)

        response = {
            "type": "subscription_response",
            "status": "success",
            "subscribed_streams": streams,
            "all_subscriptions": list(new_subscriptions),
            "timestamp": datetime.now().isoformat()
        }

        await self.manager.send_personal_json(response, websocket)
        logger.info(f"Client subscribed to streams: {streams}")

    async def _handle_unsubscription(self, websocket: WebSocket, message: Dict[str, Any]):
        """Handle stream unsubscription request"""
        streams = message.get("streams", [])
        client_info = self.manager.connection_info.get(websocket, {})

        # Remove streams from client subscriptions
        current_subscriptions = set(client_info.get("subscriptions", []))
        remaining_subscriptions = current_subscriptions - set(streams)
        client_info["subscriptions"] = list(remaining_subscriptions)

        response = {
            "type": "unsubscription_response",
            "status": "success",
            "unsubscribed_streams": streams,
            "remaining_subscriptions": list(remaining_subscriptions),
            "timestamp": datetime.now().isoformat()
        }

        await self.manager.send_personal_json(response, websocket)
        logger.info(f"Client unsubscribed from streams: {streams}")

    async def _handle_data_request(self, websocket: WebSocket, message: Dict[str, Any]):
        """Handle one-time data request"""
        request_type = message.get("request_type")

        if request_type == "quality_summary":
            # Get current quality metrics
            summary_data = self.quality_monitor.generate_quality_dashboard_data()

            response = {
                "type": "data_response",
                "request_type": request_type,
                "data": summary_data,
                "timestamp": datetime.now().isoformat()
            }

            await self.manager.send_personal_json(response, websocket)

        elif request_type == "system_status":
            # Get system status
            status_data = {
                "active_connections": len(self.manager.active_connections),
                "active_streams": len(self.data_streams),
                "uptime": (datetime.now() - datetime.now()).total_seconds(),  # Placeholder
                "memory_usage": "N/A"  # Would implement with psutil
            }

            response = {
                "type": "data_response",
                "request_type": request_type,
                "data": status_data,
                "timestamp": datetime.now().isoformat()
            }

            await self.manager.send_personal_json(response, websocket)

    async def _handle_ping(self, websocket: WebSocket, message: Dict[str, Any]):
        """Handle ping/pong for connection keep-alive"""
        client_info = self.manager.connection_info.get(websocket, {})
        client_info["last_activity"] = datetime.now()

        pong_response = {
            "type": "pong",
            "timestamp": datetime.now().isoformat()
        }

        await self.manager.send_personal_json(pong_response, websocket)

    async def _handle_unknown_message(self, websocket: WebSocket, message: Dict[str, Any]):
        """Handle unknown message types"""
        error_response = {
            "type": "error",
            "message": f"Unknown message type: {message.get('type')}",
            "timestamp": datetime.now().isoformat()
        }

        await self.manager.send_personal_json(error_response, websocket)

    async def start_data_streams(self):
        """Start background data streaming tasks"""
        if self.is_running:
            return

        self.is_running = True

        # Start different data streams
        tasks = [
            asyncio.create_task(self._quality_metrics_stream()),
            asyncio.create_task(self._system_metrics_stream()),
            asyncio.create_task(self._alerts_stream()),
            asyncio.create_task(self._cleanup_inactive_connections())
        ]

        self.background_tasks.extend(tasks)
        logger.info("Started WebSocket data streams")

    async def stop_data_streams(self):
        """Stop background data streaming tasks"""
        self.is_running = False

        # Cancel all background tasks
        for task in self.background_tasks:
            task.cancel()

        # Wait for tasks to complete
        await asyncio.gather(*self.background_tasks, return_exceptions=True)

        self.background_tasks.clear()
        logger.info("Stopped WebSocket data streams")

    async def _quality_metrics_stream(self):
        """Stream data quality metrics"""
        while self.is_running:
            try:
                # Generate quality metrics data
                quality_data = {
                    "type": "quality_metrics",
                    "timestamp": datetime.now().isoformat(),
                    "data": {
                        "active_alerts": len(self.quality_monitor.get_active_alerts()),
                        "quality_score": 95.5,  # Placeholder - would get from actual monitoring
                        "data_freshness": "2 minutes ago",
                        "validation_status": "passing"
                    }
                }

                # Broadcast to subscribers
                await self.manager.broadcast_json(
                    quality_data,
                    filter_func=lambda info: "quality_metrics" in info.get("subscriptions", [])
                )

                await asyncio.sleep(10)  # Update every 10 seconds

            except Exception as e:
                logger.error(f"Error in quality metrics stream: {e}")
                await asyncio.sleep(30)

    async def _system_metrics_stream(self):
        """Stream system performance metrics"""
        while self.is_running:
            try:
                # Generate system metrics
                system_data = {
                    "type": "system_metrics",
                    "timestamp": datetime.now().isoformat(),
                    "data": {
                        "cpu_usage": 45.2,  # Placeholder
                        "memory_usage": 67.8,
                        "active_connections": len(self.manager.active_connections),
                        "requests_per_minute": 150  # Placeholder
                    }
                }

                # Broadcast to subscribers
                await self.manager.broadcast_json(
                    system_data,
                    filter_func=lambda info: "system_metrics" in info.get("subscriptions", [])
                )

                await asyncio.sleep(5)  # Update every 5 seconds

            except Exception as e:
                logger.error(f"Error in system metrics stream: {e}")
                await asyncio.sleep(30)

    async def _alerts_stream(self):
        """Stream real-time alerts"""
        while self.is_running:
            try:
                # Check for new alerts
                active_alerts = self.quality_monitor.get_active_alerts()

                if active_alerts:
                    alert_data = {
                        "type": "alerts",
                        "timestamp": datetime.now().isoformat(),
                        "data": {
                            "alert_count": len(active_alerts),
                            "critical_alerts": len([a for a in active_alerts if a['severity'] == 'critical']),
                            "latest_alerts": active_alerts[:5]  # Send latest 5 alerts
                        }
                    }

                    # Broadcast to subscribers
                    await self.manager.broadcast_json(
                        alert_data,
                        filter_func=lambda info: "alerts" in info.get("subscriptions", [])
                    )

                await asyncio.sleep(15)  # Check every 15 seconds

            except Exception as e:
                logger.error(f"Error in alerts stream: {e}")
                await asyncio.sleep(30)

    async def _cleanup_inactive_connections(self):
        """Clean up inactive WebSocket connections"""
        while self.is_running:
            try:
                current_time = datetime.now()
                inactive_connections = []

                for websocket, info in self.manager.connection_info.items():
                    last_activity = info.get("last_activity")
                    if last_activity and (current_time - last_activity).total_seconds() > 300:  # 5 minutes
                        inactive_connections.append(websocket)

                # Disconnect inactive connections
                for websocket in inactive_connections:
                    try:
                        await websocket.close()
                    except:
                        pass
                    self.manager.disconnect(websocket)

                if inactive_connections:
                    logger.info(f"Cleaned up {len(inactive_connections)} inactive connections")

                await asyncio.sleep(60)  # Check every minute

            except Exception as e:
                logger.error(f"Error in cleanup task: {e}")
                await asyncio.sleep(60)

    async def send_notification(self, notification_type: str, message: str,
                                severity: str = "info", target_users: List[str] = None):
        """Send notification to connected clients"""
        notification_data = {
            "type": "notification",
            "notification_type": notification_type,
            "message": message,
            "severity": severity,
            "timestamp": datetime.now().isoformat()
        }

        if target_users:
            # Send to specific users
            for websocket, info in self.manager.connection_info.items():
                if info.get("user_id") in target_users:
                    await self.manager.send_personal_json(notification_data, websocket)
        else:
            # Broadcast to all
            await self.manager.broadcast_json(notification_data)

        logger.info(f"Sent {notification_type} notification: {message}")

    async def send_ml_result(self, model_type: str, result_data: Dict[str, Any],
                            user_id: str = None):
        """Send ML model results to clients"""
        ml_result = {
            "type": "ml_result",
            "model_type": model_type,
            "result": result_data,
            "timestamp": datetime.now().isoformat()
        }

        if user_id:
            # Send to specific user
            for websocket, info in self.manager.connection_info.items():
                if info.get("user_id") == user_id:
                    await self.manager.send_personal_json(ml_result, websocket)
        else:
            # Broadcast to subscribers
            await self.manager.broadcast_json(
                ml_result,
                filter_func=lambda info: "ml_results" in info.get("subscriptions", [])
            )

    def get_connection_stats(self) -> Dict[str, Any]:
        """Get WebSocket connection statistics"""
        stats = {
            "total_connections": len(self.manager.active_connections),
            "connection_types": {},
            "subscription_stats": {},
            "average_connection_time": 0
        }

        # Analyze connections
        connection_times = []
        for websocket, info in self.manager.connection_info.items():
            # Connection type stats
            client_type = info.get("client_type", "unknown")
            stats["connection_types"][client_type] = stats["connection_types"].get(client_type, 0) + 1

            # Subscription stats
            for subscription in info.get("subscriptions", []):
                stats["subscription_stats"][subscription] = stats["subscription_stats"].get(subscription, 0) + 1

            # Connection time
            connected_at = info.get("connected_at")
            if connected_at:
                connection_times.append((datetime.now() - connected_at).total_seconds())

        # Calculate average connection time
        if connection_times:
            stats["average_connection_time"] = sum(connection_times) / len(connection_times)

        return stats


# Global WebSocket manager instance
websocket_manager = WebSocketManager()
