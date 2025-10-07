"""
Power BI Connector for Smart Retail Analytics Platform
Integration with Power BI for enterprise dashboard deployment
"""

import requests
import json
import pandas as pd
from typing import Dict, List, Optional, Any, Union
from datetime import datetime
import base64
import io
from pathlib import Path

from ..utils.logger import get_logger
from ..utils.config_loader import get_config

logger = get_logger(__name__)


class PowerBIConnector:
    """
    Power BI integration for automated dashboard updates and data refresh

    Features:
    - Dataset creation and updates
    - Dashboard refresh automation
    - Report embedding
    - Row-level security configuration
    """

    def __init__(self, client_id: str = None, client_secret: str = None,
                tenant_id: str = None):
        """
        Initialize Power BI connector

        Args:
            client_id: Azure AD application client ID
            client_secret: Azure AD application client secret
            tenant_id: Azure AD tenant ID
        """
        self.config = get_config()

        # Power BI credentials
        self.client_id = client_id or self.config.dashboard.power_bi_client_id
        self.client_secret = client_secret or getattr(self.config.dashboard, 'power_bi_client_secret', None)
        self.tenant_id = tenant_id or getattr(self.config.dashboard, 'power_bi_tenant_id', None)

        # API endpoints
        self.authority = f"https://login.microsoftonline.com/{self.tenant_id}"
        self.power_bi_api = "https://api.powerbi.com/v1.0/myorg/"

        # Authentication
        self.access_token = None
        self.token_expires = None

        # Workspace and dataset info
        self.workspace_id = None
        self.datasets = {}
        self.reports = {}

        if self.client_id and self.client_secret and self.tenant_id:
            self._authenticate()

    def _authenticate(self):
        """Authenticate with Power BI using service principal"""
        try:
            token_url = f"{self.authority}/oauth2/v2.0/token"

            token_data = {
                'grant_type': 'client_credentials',
                'client_id': self.client_id,
                'client_secret': self.client_secret,
                'scope': 'https://analysis.windows.net/powerbi/api/.default'
            }

            response = requests.post(token_url, data=token_data)
            response.raise_for_status()

            token_response = response.json()
            self.access_token = token_response['access_token']
            self.token_expires = datetime.now().timestamp() + token_response['expires_in']

            logger.info("Successfully authenticated with Power BI")

        except Exception as e:
            logger.error(f"Power BI authentication failed: {e}")
            raise

    def _get_headers(self) -> Dict[str, str]:
        """Get authentication headers for API requests"""
        if not self.access_token or datetime.now().timestamp() >= self.token_expires:
            self._authenticate()

        return {
            'Authorization': f'Bearer {self.access_token}',
            'Content-Type': 'application/json'
        }

    def get_workspaces(self) -> List[Dict[str, Any]]:
        """Get list of available workspaces"""
        try:
            url = f"{self.power_bi_api}groups"
            response = requests.get(url, headers=self._get_headers())
            response.raise_for_status()

            workspaces = response.json().get('value', [])
            logger.info(f"Retrieved {len(workspaces)} workspaces")

            return workspaces

        except Exception as e:
            logger.error(f"Failed to get workspaces: {e}")
            return []

    def set_workspace(self, workspace_name: str) -> bool:
        """Set active workspace by name"""
        try:
            workspaces = self.get_workspaces()

            for workspace in workspaces:
                if workspace['name'] == workspace_name:
                    self.workspace_id = workspace['id']
                    logger.info(f"Set active workspace: {workspace_name}")
                    return True

            logger.warning(f"Workspace not found: {workspace_name}")
            return False

        except Exception as e:
            logger.error(f"Failed to set workspace: {e}")
            return False

    def create_dataset(self, dataset_name: str, tables: List[Dict[str, Any]]) -> str:
        """
        Create a new dataset in Power BI

        Args:
            dataset_name: Name for the dataset
            tables: List of table definitions

        Returns:
            Dataset ID if successful
        """
        try:
            if not self.workspace_id:
                raise ValueError("No workspace selected. Use set_workspace() first.")

            dataset_definition = {
                "name": dataset_name,
                "tables": tables,
                "defaultMode": "Push"
            }

            url = f"{self.power_bi_api}groups/{self.workspace_id}/datasets"
            response = requests.post(
                url,
                headers=self._get_headers(),
                json=dataset_definition
            )
            response.raise_for_status()

            dataset_info = response.json()
            dataset_id = dataset_info['id']

            self.datasets[dataset_name] = {
                'id': dataset_id,
                'tables': {table['name']: table for table in tables}
            }

            logger.info(f"Created dataset: {dataset_name} (ID: {dataset_id})")
            return dataset_id

        except Exception as e:
            logger.error(f"Failed to create dataset: {e}")
            raise

    def push_data_to_table(self, dataset_name: str, table_name: str,
                            data: pd.DataFrame) -> bool:
        """
        Push data to a Power BI table

        Args:
            dataset_name: Name of the dataset
            table_name: Name of the table
            data: DataFrame containing the data

        Returns:
            True if successful
        """
        try:
            if dataset_name not in self.datasets:
                raise ValueError(f"Dataset not found: {dataset_name}")

            dataset_id = self.datasets[dataset_name]['id']

            # Convert DataFrame to Power BI format
            rows = data.to_dict('records')

            url = f"{self.power_bi_api}groups/{self.workspace_id}/datasets/{dataset_id}/tables/{table_name}/rows"

            payload = {"rows": rows}

            response = requests.post(
                url,
                headers=self._get_headers(),
                json=payload
            )
            response.raise_for_status()

            logger.info(f"Pushed {len(rows)} rows to {dataset_name}.{table_name}")
            return True

        except Exception as e:
            logger.error(f"Failed to push data to table: {e}")
            return False

    def refresh_dataset(self, dataset_name: str) -> bool:
        """
        Trigger dataset refresh

        Args:
            dataset_name: Name of the dataset to refresh

        Returns:
            True if refresh was triggered successfully
        """
        try:
            if dataset_name not in self.datasets:
                logger.warning(f"Dataset not found in cache: {dataset_name}")
                # Try to find dataset by name
                datasets = self.get_datasets()
                dataset_id = None
                for ds in datasets:
                    if ds['name'] == dataset_name:
                        dataset_id = ds['id']
                        break

                if not dataset_id:
                    raise ValueError(f"Dataset not found: {dataset_name}")
            else:
                dataset_id = self.datasets[dataset_name]['id']

            url = f"{self.power_bi_api}groups/{self.workspace_id}/datasets/{dataset_id}/refreshes"

            response = requests.post(url, headers=self._get_headers())
            response.raise_for_status()

            logger.info(f"Triggered refresh for dataset: {dataset_name}")
            return True

        except Exception as e:
            logger.error(f"Failed to refresh dataset: {e}")
            return False

    def get_datasets(self) -> List[Dict[str, Any]]:
        """Get list of datasets in the workspace"""
        try:
            if not self.workspace_id:
                raise ValueError("No workspace selected")

            url = f"{self.power_bi_api}groups/{self.workspace_id}/datasets"
            response = requests.get(url, headers=self._get_headers())
            response.raise_for_status()

            datasets = response.json().get('value', [])
            logger.info(f"Retrieved {len(datasets)} datasets")

            return datasets

        except Exception as e:
            logger.error(f"Failed to get datasets: {e}")
            return []

    def get_reports(self) -> List[Dict[str, Any]]:
        """Get list of reports in the workspace"""
        try:
            if not self.workspace_id:
                raise ValueError("No workspace selected")

            url = f"{self.power_bi_api}groups/{self.workspace_id}/reports"
            response = requests.get(url, headers=self._get_headers())
            response.raise_for_status()

            reports = response.json().get('value', [])

            # Store reports for easy access
            for report in reports:
                self.reports[report['name']] = report

            logger.info(f"Retrieved {len(reports)} reports")
            return reports

        except Exception as e:
            logger.error(f"Failed to get reports: {e}")
            return []

    def export_report(self, report_name: str, format: str = "PDF",
                    output_path: str = None) -> Optional[str]:
        """
        Export a Power BI report

        Args:
            report_name: Name of the report
            format: Export format (PDF, PNG, PPTX)
            output_path: Path to save the exported file

        Returns:
            Path to exported file if successful
        """
        try:
            if report_name not in self.reports:
                reports = self.get_reports()
                report_info = None
                for report in reports:
                    if report['name'] == report_name:
                        report_info = report
                        break

                if not report_info:
                    raise ValueError(f"Report not found: {report_name}")
            else:
                report_info = self.reports[report_name]

            report_id = report_info['id']

            # Start export
            export_config = {
                "format": format,
                "powerBIReportConfiguration": {
                    "reportLevelFilters": []
                }
            }

            url = f"{self.power_bi_api}groups/{self.workspace_id}/reports/{report_id}/ExportTo"

            response = requests.post(
                url,
                headers=self._get_headers(),
                json=export_config
            )
            response.raise_for_status()

            export_info = response.json()
            export_id = export_info['id']

            # Poll for completion
            import time
            max_attempts = 30
            attempt = 0

            while attempt < max_attempts:
                status_url = f"{self.power_bi_api}groups/{self.workspace_id}/reports/{report_id}/exports/{export_id}"
                status_response = requests.get(status_url, headers=self._get_headers())
                status_response.raise_for_status()

                status_info = status_response.json()

                if status_info['status'] == 'Succeeded':
                    # Download the file
                    download_url = f"{status_url}/file"
                    download_response = requests.get(download_url, headers=self._get_headers())
                    download_response.raise_for_status()

                    # Save file
                    if not output_path:
                        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                        output_path = f"exports/{report_name}_{timestamp}.{format.lower()}"

                    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

                    with open(output_path, 'wb') as f:
                        f.write(download_response.content)

                    logger.info(f"Report exported to: {output_path}")
                    return output_path

                elif status_info['status'] == 'Failed':
                    raise Exception(f"Export failed: {status_info.get('error', 'Unknown error')}")

                time.sleep(2)
                attempt += 1

            raise TimeoutError("Export timeout")

        except Exception as e:
            logger.error(f"Failed to export report: {e}")
            return None

    def create_smart_retail_dataset(self) -> str:
        """Create standard Smart Retail Analytics dataset"""
        tables = [
            {
                "name": "Sales",
                "columns": [
                    {"name": "TransactionID", "dataType": "string"},
                    {"name": "CustomerID", "dataType": "string"},
                    {"name": "ProductID", "dataType": "string"},
                    {"name": "TransactionDate", "dataType": "dateTime"},
                    {"name": "Quantity", "dataType": "int64"},
                    {"name": "UnitPrice", "dataType": "double"},
                    {"name": "TotalAmount", "dataType": "double"},
                    {"name": "StoreID", "dataType": "string"},
                    {"name": "Category", "dataType": "string"}
                ]
            },
            {
                "name": "Customers",
                "columns": [
                    {"name": "CustomerID", "dataType": "string"},
                    {"name": "FirstName", "dataType": "string"},
                    {"name": "LastName", "dataType": "string"},
                    {"name": "Email", "dataType": "string"},
                    {"name": "RegistrationDate", "dataType": "dateTime"},
                    {"name": "CustomerSegment", "dataType": "string"},
                    {"name": "LoyaltyPoints", "dataType": "int64"}
                ]
            },
            {
                "name": "Products",
                "columns": [
                    {"name": "ProductID", "dataType": "string"},
                    {"name": "ProductName", "dataType": "string"},
                    {"name": "Category", "dataType": "string"},
                    {"name": "Brand", "dataType": "string"},
                    {"name": "UnitPrice", "dataType": "double"},
                    {"name": "UnitCost", "dataType": "double"}
                ]
            },
            {
                "name": "KPIMetrics",
                "columns": [
                    {"name": "Date", "dataType": "dateTime"},
                    {"name": "TotalRevenue", "dataType": "double"},
                    {"name": "TransactionCount", "dataType": "int64"},
                    {"name": "CustomerCount", "dataType": "int64"},
                    {"name": "AverageOrderValue", "dataType": "double"},
                    {"name": "QualityScore", "dataType": "double"}
                ]
            }
        ]

        return self.create_dataset("SmartRetailAnalytics", tables)

    def update_kpi_dashboard(self, kpi_data: Dict[str, Any]) -> bool:
        """Update KPI dashboard with latest metrics"""
        try:
            # Convert KPI data to DataFrame
            kpi_df = pd.DataFrame([{
                'Date': datetime.now(),
                'TotalRevenue': kpi_data.get('total_revenue', 0),
                'TransactionCount': kpi_data.get('transaction_count', 0),
                'CustomerCount': kpi_data.get('customer_count', 0),
                'AverageOrderValue': kpi_data.get('avg_order_value', 0),
                'QualityScore': kpi_data.get('quality_score', 0)
            }])

            # Push to Power BI
            success = self.push_data_to_table("SmartRetailAnalytics", "KPIMetrics", kpi_df)

            if success:
                # Trigger dataset refresh
                self.refresh_dataset("SmartRetailAnalytics")

            return success

        except Exception as e:
            logger.error(f"Failed to update KPI dashboard: {e}")
            return False

    def setup_automated_refresh(self, dataset_name: str,
                                schedule: Dict[str, Any]) -> bool:
        """
        Setup automated dataset refresh schedule

        Args:
            dataset_name: Name of the dataset
            schedule: Refresh schedule configuration

        Returns:
            True if schedule was set successfully
        """
        try:
            if dataset_name not in self.datasets:
                raise ValueError(f"Dataset not found: {dataset_name}")

            dataset_id = self.datasets[dataset_name]['id']

            url = f"{self.power_bi_api}groups/{self.workspace_id}/datasets/{dataset_id}/refreshSchedule"

            response = requests.patch(
                url,
                headers=self._get_headers(),
                json=schedule
            )
            response.raise_for_status()

            logger.info(f"Set refresh schedule for dataset: {dataset_name}")
            return True

        except Exception as e:
            logger.error(f"Failed to setup automated refresh: {e}")
            return False


# Convenience functions
def create_powerbi_connector(client_id: str = None, client_secret: str = None,
                            tenant_id: str = None) -> PowerBIConnector:
    """Create Power BI connector instance"""
    return PowerBIConnector(client_id, client_secret, tenant_id)

def update_powerbi_dashboard(kpi_data: Dict[str, Any],
                            workspace_name: str = "Smart Retail Analytics") -> bool:
    """Quick function to update Power BI dashboard"""
    try:
        connector = create_powerbi_connector()

        if connector.set_workspace(workspace_name):
            return connector.update_kpi_dashboard(kpi_data)

        return False

    except Exception as e:
        logger.error(f"Failed to update Power BI dashboard: {e}")
        return False
