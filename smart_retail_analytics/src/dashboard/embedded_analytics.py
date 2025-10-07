"""
Embedded Analytics for Smart Retail Analytics Platform
Embeddable widgets and iframe-based analytics components
"""

import json
from typing import Dict, List, Optional, Any, Union
from datetime import datetime, timedelta
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.offline import plot
import base64
from io import BytesIO
from pathlib import Path

from ..utils.logger import get_logger
from ..utils.config_loader import get_config
from ..ml.customer_segmentation import CustomerSegmentation
from ..ml.demand_forecasting import DemandForecaster

logger = get_logger(__name__)


class EmbeddedAnalytics:
    """
    Embedded analytics system for iframe and widget integration

    Features:
    - Standalone HTML widgets
    - Embeddable iframe components
    - Mobile-responsive charts
    - Real-time data binding
    - Custom theming support
    """

    def __init__(self, theme: str = "light", responsive: bool = True):
        """
        Initialize embedded analytics

        Args:
            theme: UI theme ('light', 'dark', 'custom')
            responsive: Enable responsive design
        """
        self.config = get_config()
        self.theme = theme
        self.responsive = responsive
        self.widget_cache = {}

        # Theme configurations
        self.themes = {
            'light': {
                'background': '#ffffff',
                'paper_bgcolor': '#ffffff',
                'font_color': '#2c3e50',
                'grid_color': '#ecf0f1',
                'primary_color': '#3498db',
                'secondary_color': '#2ecc71'
            },
            'dark': {
                'background': '#2c3e50',
                'paper_bgcolor': '#34495e',
                'font_color': '#ecf0f1',
                'grid_color': '#7f8c8d',
                'primary_color': '#3498db',
                'secondary_color': '#2ecc71'
            }
        }

        logger.info(f"Embedded analytics initialized with {theme} theme")

    def create_kpi_widget(self, title: str, value: Union[int, float],
                        previous_value: Optional[Union[int, float]] = None,
                        format_type: str = "number", width: int = 300,
                        height: int = 150) -> str:
        """
        Create embeddable KPI widget

        Args:
            title: KPI title
            value: Current value
            previous_value: Previous period value for comparison
            format_type: Value format ('number', 'currency', 'percentage')
            width: Widget width in pixels
            height: Widget height in pixels

        Returns:
            HTML string for embedding
        """
        try:
            # Calculate change percentage
            change_percent = 0
            change_direction = "neutral"
            if previous_value and previous_value != 0:
                change_percent = ((value - previous_value) / previous_value) * 100
                change_direction = "up" if change_percent > 0 else "down"

            # Format value based on type
            if format_type == "currency":
                formatted_value = f"${value:,.2f}"
                formatted_previous = f"${previous_value:,.2f}" if previous_value else ""
            elif format_type == "percentage":
                formatted_value = f"{value:.1f}%"
                formatted_previous = f"{previous_value:.1f}%" if previous_value else ""
            else:
                formatted_value = f"{value:,.0f}"
                formatted_previous = f"{previous_value:,.0f}" if previous_value else ""

            # Get theme colors
            theme_config = self.themes.get(self.theme, self.themes['light'])

            # Create HTML widget
            html_template = f"""
            <div class="kpi-widget" style="
                width: {width}px;
                height: {height}px;
                background: {theme_config['background']};
                border: 1px solid {theme_config['grid_color']};
                border-radius: 8px;
                padding: 16px;
                box-shadow: 0 2px 4px rgba(0,0,0,0.1);
                font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
                color: {theme_config['font_color']};
                display: flex;
                flex-direction: column;
                justify-content: center;
                text-align: center;
                box-sizing: border-box;
            ">
                <div style="font-size: 14px; font-weight: 500; margin-bottom: 8px;">
                    {title}
                </div>
                <div style="font-size: 28px; font-weight: bold; color: {theme_config['primary_color']}; margin-bottom: 8px;">
                    {formatted_value}
                </div>
                {f'''
                <div style="font-size: 12px; display: flex; align-items: center; justify-content: center;">
                    <span style="color: {'#27ae60' if change_direction == 'up' else '#e74c3c' if change_direction == 'down' else theme_config['font_color']};">
                        {'↗' if change_direction == 'up' else '↘' if change_direction == 'down' else '→'} {abs(change_percent):.1f}%
                    </span>
                    <span style="margin-left: 8px; color: {theme_config['grid_color']};">
                        vs {formatted_previous}
                    </span>
                </div>
                ''' if previous_value else ''}
            </div>
            """

            return html_template.strip()

        except Exception as e:
            logger.error(f"Failed to create KPI widget: {e}")
            return f"<div>Error: {str(e)}</div>"

    def create_chart_widget(self, chart_type: str, data: pd.DataFrame,
                            title: str, x_column: str, y_column: str,
                            width: int = 600, height: int = 400,
                            color_column: Optional[str] = None) -> str:
        """
        Create embeddable chart widget

        Args:
            chart_type: Type of chart ('line', 'bar', 'pie', 'scatter')
            data: DataFrame containing the data
            title: Chart title
            x_column: X-axis column name
            y_column: Y-axis column name
            width: Chart width
            height: Chart height
            color_column: Column for color grouping

        Returns:
            HTML string with embedded chart
        """
        try:
            # Create appropriate chart based on type
            if chart_type == 'line':
                fig = px.line(data, x=x_column, y=y_column,
                            color=color_column, title=title)
            elif chart_type == 'bar':
                fig = px.bar(data, x=x_column, y=y_column,
                            color=color_column, title=title)
            elif chart_type == 'pie':
                fig = px.pie(data, names=x_column, values=y_column, title=title)
            elif chart_type == 'scatter':
                fig = px.scatter(data, x=x_column, y=y_column,
                                color=color_column, title=title)
            else:
                raise ValueError(f"Unsupported chart type: {chart_type}")

            # Apply theme
            theme_config = self.themes.get(self.theme, self.themes['light'])

            fig.update_layout(
                width=width,
                height=height,
                plot_bgcolor=theme_config['background'],
                paper_bgcolor=theme_config['paper_bgcolor'],
                font_color=theme_config['font_color'],
                title_font_size=16,
                title_font_color=theme_config['font_color'],
                showlegend=True,
                margin=dict(l=40, r=40, t=60, b=40)
            )

            # Update axes colors
            fig.update_xaxes(gridcolor=theme_config['grid_color'])
            fig.update_yaxes(gridcolor=theme_config['grid_color'])

            # Generate HTML
            config = {
                'displayModeBar': False,
                'responsive': self.responsive
            }

            html_chart = plot(fig, output_type='div', include_plotlyjs='cdn',
                            config=config, div_id=f"chart_{datetime.now().timestamp()}")

            return html_chart

        except Exception as e:
            logger.error(f"Failed to create chart widget: {e}")
            return f"<div>Error creating chart: {str(e)}</div>"

    def create_dashboard_iframe(self, widgets: List[Dict[str, Any]],
                                title: str = "Analytics Dashboard",
                                width: str = "100%", height: str = "600px") -> str:
        """
        Create complete embeddable dashboard iframe

        Args:
            widgets: List of widget configurations
            title: Dashboard title
            width: Dashboard width
            height: Dashboard height

        Returns:
            Complete HTML page for iframe embedding
        """
        try:
            theme_config = self.themes.get(self.theme, self.themes['light'])

            # Generate widgets HTML
            widgets_html = ""
            for widget_config in widgets:
                widget_type = widget_config.get('type')

                if widget_type == 'kpi':
                    widget_html = self.create_kpi_widget(
                        title=widget_config.get('title', 'KPI'),
                        value=widget_config.get('value', 0),
                        previous_value=widget_config.get('previous_value'),
                        format_type=widget_config.get('format_type', 'number'),
                        width=widget_config.get('width', 300),
                        height=widget_config.get('height', 150)
                    )
                elif widget_type == 'chart':
                    widget_html = self.create_chart_widget(
                        chart_type=widget_config.get('chart_type', 'line'),
                        data=widget_config.get('data'),
                        title=widget_config.get('title', 'Chart'),
                        x_column=widget_config.get('x_column'),
                        y_column=widget_config.get('y_column'),
                        width=widget_config.get('width', 600),
                        height=widget_config.get('height', 400),
                        color_column=widget_config.get('color_column')
                    )
                else:
                    widget_html = f"<div>Unknown widget type: {widget_type}</div>"

                widgets_html += f"""
                <div class="widget-container" style="margin-bottom: 20px;">
                    {widget_html}
                </div>
                """

            # Complete HTML page
            html_page = f"""
            <!DOCTYPE html>
            <html lang="en">
            <head>
                <meta charset="UTF-8">
                <meta name="viewport" content="width=device-width, initial-scale=1.0">
                <title>{title}</title>
                <style>
                    body {{
                        margin: 0;
                        padding: 20px;
                        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
                        background-color: {theme_config['background']};
                        color: {theme_config['font_color']};
                    }}
                    .dashboard-header {{
                        text-align: center;
                        margin-bottom: 30px;
                        padding-bottom: 20px;
                        border-bottom: 2px solid {theme_config['grid_color']};
                    }}
                    .dashboard-title {{
                        font-size: 24px;
                        font-weight: bold;
                        color: {theme_config['primary_color']};
                        margin-bottom: 10px;
                    }}
                    .dashboard-subtitle {{
                        font-size: 14px;
                        color: {theme_config['grid_color']};
                    }}
                    .widgets-grid {{
                        display: grid;
                        grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
                        gap: 20px;
                        align-items: start;
                    }}
                    .widget-container {{
                        display: flex;
                        justify-content: center;
                    }}
                    @media (max-width: 768px) {{
                        .widgets-grid {{
                            grid-template-columns: 1fr;
                        }}
                        body {{
                            padding: 10px;
                        }}
                    }}
                </style>
            </head>
            <body>
                <div class="dashboard-header">
                    <div class="dashboard-title">{title}</div>
                    <div class="dashboard-subtitle">
                        Last updated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
                    </div>
                </div>
                <div class="widgets-grid">
                    {widgets_html}
                </div>
                <script>
                    // Auto-refresh functionality
                    setTimeout(function() {{
                        window.location.reload();
                    }}, 300000); // Refresh every 5 minutes
                </script>
            </body>
            </html>
            """

            return html_page

        except Exception as e:
            logger.error(f"Failed to create dashboard iframe: {e}")
            return f"<html><body>Error: {str(e)}</body></html>"

    def create_mobile_widget(self, widget_type: str, **kwargs) -> str:
        """
        Create mobile-optimized widget

        Args:
            widget_type: Type of widget ('kpi', 'chart', 'table')
            **kwargs: Widget-specific parameters

        Returns:
            Mobile-optimized HTML widget
        """
        try:
            # Mobile-specific styling
            mobile_styles = """
            <style>
                .mobile-widget {
                    width: 100%;
                    max-width: 100vw;
                    margin: 10px 0;
                    padding: 15px;
                    box-sizing: border-box;
                    border-radius: 12px;
                    box-shadow: 0 4px 8px rgba(0,0,0,0.1);
                    font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', system-ui, sans-serif;
                }
                .mobile-kpi {
                    text-align: center;
                    padding: 20px 15px;
                }
                .mobile-kpi-title {
                    font-size: 14px;
                    font-weight: 500;
                    margin-bottom: 10px;
                    opacity: 0.8;
                }
                .mobile-kpi-value {
                    font-size: 32px;
                    font-weight: 700;
                    margin-bottom: 8px;
                }
                .mobile-kpi-change {
                    font-size: 13px;
                    display: flex;
                    align-items: center;
                    justify-content: center;
                    gap: 5px;
                }
                @media (max-width: 480px) {
                    .mobile-kpi-value {
                        font-size: 28px;
                    }
                }
            </style>
            """

            if widget_type == 'kpi':
                return mobile_styles + self.create_kpi_widget(
                    width=kwargs.get('width', 320),
                    height=kwargs.get('height', 120),
                    **{k: v for k, v in kwargs.items() if k not in ['width', 'height']}
                ).replace('kpi-widget', 'mobile-widget mobile-kpi')

            elif widget_type == 'chart':
                return mobile_styles + self.create_chart_widget(
                    width=kwargs.get('width', 350),
                    height=kwargs.get('height', 250),
                    **{k: v for k, v in kwargs.items() if k not in ['width', 'height']}
                )

            else:
                return f"<div class='mobile-widget'>Unsupported mobile widget type: {widget_type}</div>"

        except Exception as e:
            logger.error(f"Failed to create mobile widget: {e}")
            return f"<div class='mobile-widget'>Error: {str(e)}</div>"

    def generate_widget_api_endpoint(self, widget_config: Dict[str, Any]) -> str:
        """
        Generate API endpoint URL for widget data

        Args:
            widget_config: Widget configuration

        Returns:
            API endpoint URL
        """
        base_url = self.config.dashboard.get('api_base_url', 'http://localhost:8000')
        widget_id = widget_config.get('id', 'default')

        return f"{base_url}/api/v1/widgets/{widget_id}/data"

    def create_real_time_widget(self, widget_config: Dict[str, Any],
                                update_interval: int = 30000) -> str:
        """
        Create real-time updating widget with WebSocket or polling

        Args:
            widget_config: Widget configuration
            update_interval: Update interval in milliseconds

        Returns:
            HTML with real-time update functionality
        """
        try:
            widget_id = widget_config.get('id', f"widget_{datetime.now().timestamp()}")
            api_endpoint = self.generate_widget_api_endpoint(widget_config)

            # Generate initial widget
            initial_widget = ""
            if widget_config.get('type') == 'kpi':
                initial_widget = self.create_kpi_widget(**widget_config)
            elif widget_config.get('type') == 'chart':
                initial_widget = self.create_chart_widget(**widget_config)

            # Real-time update script
            realtime_html = f"""
            <div id="{widget_id}" class="realtime-widget">
                {initial_widget}
            </div>

            <script>
                function updateWidget_{widget_id}() {{
                    fetch('{api_endpoint}')
                        .then(response => response.json())
                        .then(data => {{
                            // Update widget with new data
                            const widgetElement = document.getElementById('{widget_id}');

                            if (data.type === 'kpi') {{
                                // Update KPI value
                                const valueElement = widgetElement.querySelector('.kpi-value');
                                if (valueElement) {{
                                    valueElement.textContent = data.formatted_value;
                                }}
                            }} else if (data.type === 'chart') {{
                                // Recreate chart with new data
                                Plotly.react('{widget_id}_chart', data.chart_data, data.layout);
                            }}
                        }})
                        .catch(error => {{
                            console.error('Widget update failed:', error);
                        }});
                }}

                // Set up automatic updates
                setInterval(updateWidget_{widget_id}, {update_interval});

                // Update immediately
                updateWidget_{widget_id}();
            </script>
            """

            return realtime_html

        except Exception as e:
            logger.error(f"Failed to create real-time widget: {e}")
            return f"<div>Error: {str(e)}</div>"

    def export_widget_as_image(self, widget_html: str, width: int = 800,
                                height: int = 600) -> Optional[str]:
        """
        Export widget as image (requires additional dependencies)

        Args:
            widget_html: HTML widget content
            width: Image width
            height: Image height

        Returns:
            Base64 encoded image string
        """
        try:
            # This would require selenium + webdriver or similar
            # For now, return placeholder
            logger.warning("Image export not implemented - requires selenium/webdriver")
            return None

        except Exception as e:
            logger.error(f"Failed to export widget as image: {e}")
            return None

    def save_widget_template(self, widget_config: Dict[str, Any],
                            template_name: str) -> bool:
        """
        Save widget configuration as reusable template

        Args:
            widget_config: Widget configuration
            template_name: Template name

        Returns:
            True if saved successfully
        """
        try:
            templates_dir = Path("config/widget_templates")
            templates_dir.mkdir(exist_ok=True)

            template_path = templates_dir / f"{template_name}.json"

            with open(template_path, 'w') as f:
                json.dump(widget_config, f, indent=2, default=str)

            logger.info(f"Widget template saved: {template_name}")
            return True

        except Exception as e:
            logger.error(f"Failed to save widget template: {e}")
            return False

    def load_widget_template(self, template_name: str) -> Optional[Dict[str, Any]]:
        """
        Load widget template configuration

        Args:
            template_name: Template name

        Returns:
            Widget configuration if found
        """
        try:
            template_path = Path(f"config/widget_templates/{template_name}.json")

            if template_path.exists():
                with open(template_path, 'r') as f:
                    config = json.load(f)

                logger.info(f"Widget template loaded: {template_name}")
                return config
            else:
                logger.warning(f"Widget template not found: {template_name}")
                return None

        except Exception as e:
            logger.error(f"Failed to load widget template: {e}")
            return None


# Convenience functions
def create_embedded_kpi(title: str, value: Union[int, float], **kwargs) -> str:
    """Quick function to create embedded KPI widget"""
    analytics = EmbeddedAnalytics()
    return analytics.create_kpi_widget(title, value, **kwargs)

def create_embedded_chart(chart_type: str, data: pd.DataFrame,
                        title: str, x_column: str, y_column: str, **kwargs) -> str:
    """Quick function to create embedded chart widget"""
    analytics = EmbeddedAnalytics()
    return analytics.create_chart_widget(chart_type, data, title, x_column, y_column, **kwargs)

def create_mobile_dashboard(widgets: List[Dict[str, Any]], title: str = "Mobile Dashboard") -> str:
    """Quick function to create mobile-optimized dashboard"""
    analytics = EmbeddedAnalytics()

    mobile_widgets = []
    for widget in widgets:
        mobile_widget = analytics.create_mobile_widget(**widget)
        mobile_widgets.append(mobile_widget)

    return f"""
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0, user-scalable=no">
        <title>{title}</title>
        <style>
            body {{
                margin: 0;
                padding: 15px;
                font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', system-ui, sans-serif;
                background-color: #f8f9fa;
            }}
            .mobile-header {{
                text-align: center;
                margin-bottom: 20px;
                padding: 20px 0;
            }}
            .mobile-title {{
                font-size: 24px;
                font-weight: 700;
                color: #2c3e50;
                margin-bottom: 5px;
            }}
            .mobile-subtitle {{
                font-size: 14px;
                color: #7f8c8d;
            }}
        </style>
    </head>
    <body>
        <div class="mobile-header">
            <div class="mobile-title">{title}</div>
            <div class="mobile-subtitle">Tap to refresh</div>
        </div>
        {''.join(mobile_widgets)}
        <script>
            // Pull-to-refresh simulation
            let startY = 0;
            document.addEventListener('touchstart', e => startY = e.touches[0].clientY);
            document.addEventListener('touchend', e => {{
                const endY = e.changedTouches[0].clientY;
                if (startY < endY - 100 && window.scrollY === 0) {{
                    location.reload();
                }}
            }});
        </script>
    </body>
    </html>
    """
