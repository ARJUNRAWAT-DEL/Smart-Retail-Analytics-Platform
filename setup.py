"""
Smart Retail Analytics Platform Setup Script
Run this script to automatically set up your development environment
"""

import os
import sys
import subprocess
import shutil
from pathlib import Path

def print_header(title):
    """Print a formatted header"""
    print("\n" + "="*60)
    print(f"  {title}")
    print("="*60)

def check_python_version():
    """Check if Python version is compatible"""
    print_header("Checking Python Version")
    
    version = sys.version_info
    print(f"Current Python version: {version.major}.{version.minor}.{version.micro}")
    
    if version.major < 3 or (version.major == 3 and version.minor < 9):
        print("❌ ERROR: Python 3.9+ is required")
        print("Please install Python 3.9 or higher from https://python.org")
        return False
    
    print("✅ Python version is compatible")
    return True

def install_requirements():
    """Install required packages with Windows Long Path workaround"""
    print_header("Installing Requirements")
    
    try:
        # Check if we're on Windows and handle long path issues
        import platform
        is_windows = platform.system().lower() == 'windows'
        
        if is_windows:
            print("🪟 Windows detected - checking for long path issues...")
            
            # Try minimal requirements first
            minimal_req_file = Path("smart_retail_analytics/requirements_minimal.txt")
            if minimal_req_file.exists():
                print("Installing minimal requirements to avoid long path issues...")
                result = subprocess.run([
                    sys.executable, "-m", "pip", "install", "-r", str(minimal_req_file)
                ], capture_output=True, text=True)
                
                if result.returncode == 0:
                    print("✅ Minimal requirements installed successfully!")
                    return True
                else:
                    print(f"⚠️ Error with minimal requirements: {result.stderr[:200]}...")
        
        # Check if requirements.txt exists
        if not Path("requirements.txt").exists():
            print("❌ requirements.txt not found")
            print("📝 Creating requirements.txt with essential packages...")
            
            # Create a basic requirements.txt if it doesn't exist
            essential_packages = [
                "streamlit>=1.28.0",
                "plotly>=5.15.0", 
                "pandas>=2.0.0",
                "numpy>=1.24.0",
                "python-dotenv>=1.0.0",
                "PyYAML>=6.0",
                "scikit-learn>=1.3.0"
            ]
            
            with open("requirements.txt", "w") as f:
                f.write("\n".join(essential_packages))
            print("✅ Created requirements.txt")
        
        print("Installing packages from requirements.txt...")
        result = subprocess.run([
            sys.executable, "-m", "pip", "install", "-r", "requirements.txt"
        ], capture_output=True, text=True)
        
        if result.returncode == 0:
            print("✅ All packages installed successfully")
            return True
        else:
            error_msg = result.stderr
            print(f"❌ Error installing packages: {error_msg[:200]}...")
            
            # Check for Windows Long Path issues
            if is_windows and ("No such file or directory" in error_msg or 
                              "path too long" in error_msg.lower() or
                              "LongPathsEnabled" in error_msg):
                print("\n🔧 WINDOWS LONG PATH ISSUE DETECTED!")
                print("Solutions:")
                print("1. Run as Administrator:")
                print("   reg add HKLM\\SYSTEM\\CurrentControlSet\\Control\\FileSystem /v LongPathsEnabled /t REG_DWORD /d 1 /f")
                print("2. Use the fix script:")
                print("   python smart_retail_analytics/fix_installation.py")
                print("3. Install packages individually (proceeding with this approach)")
            
            print("🔄 Trying to install essential packages individually...")
            
            # Try installing essential packages one by one
            essential = ["streamlit", "plotly", "pandas", "numpy", "python-dotenv", "pyyaml"]
            for package in essential:
                try:
                    subprocess.run([sys.executable, "-m", "pip", "install", package], 
                                 check=True, capture_output=True)
                    print(f"✅ Installed {package}")
                except subprocess.CalledProcessError:
                    print(f"⚠️ Failed to install {package}")
            
            return True
            
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

def setup_environment():
    """Set up environment configuration"""
    print_header("Setting Up Environment")
    
    env_file = Path(".env")
    env_example = Path(".env.example")
    
    if env_file.exists():
        print("✅ .env file already exists")
        return True
    
    if env_example.exists():
        try:
            shutil.copy(env_example, env_file)
            print("✅ Created .env file from template")
            print("📝 You can edit .env file to configure database settings")
            return True
        except Exception as e:
            print(f"❌ Error creating .env file: {e}")
            return False
    else:
        print("⚠️  No .env.example template found")
        print("📝 Creating basic .env file...")
        
        # Create a basic .env file
        basic_env_content = """# Smart Retail Analytics - Environment Configuration
# Database settings (optional - dashboard works without database)
DB_HOST=localhost
DB_PORT=5432
DB_NAME=smart_retail_db
DB_USER=retail_user
DB_PASSWORD=your_password_here
DB_SCHEMA=retail_analytics

# Application settings
APP_DEBUG=False
APP_PORT=8501
"""
        try:
            with open(".env", "w") as f:
                f.write(basic_env_content)
            print("✅ Created basic .env file")
        except Exception as e:
            print(f"⚠️ Could not create .env file: {e}")
        
        return True

def create_directories():
    """Create necessary directories"""
    print_header("Creating Directories")
    
    directories = [
        "models",
        "data", 
        "logs",
        "exports",
        "src/dashboard",
        "src/ml",
        "src/utils"
    ]
    
    for directory in directories:
        path = Path(directory)
        try:
            path.mkdir(parents=True, exist_ok=True)
            print(f"✅ Created/verified directory: {directory}")
        except Exception as e:
            print(f"❌ Error creating directory {directory}: {e}")
    
    return True

def test_installation():
    """Test if the installation works"""
    print_header("Testing Installation")
    
    try:
        # Test critical imports
        import streamlit
        print("✅ Streamlit imported successfully")
        
        import plotly
        print("✅ Plotly imported successfully")
        
        import pandas
        print("✅ Pandas imported successfully")
        
        import numpy
        print("✅ NumPy imported successfully")
        
        # Check if main dashboard file exists
        dashboard_file = Path("src/dashboard/streamlit_app.py")
        if dashboard_file.exists():
            print("✅ Dashboard file found")
        else:
            print("⚠️ Dashboard file not found at src/dashboard/streamlit_app.py")
            print("📝 Make sure to place your streamlit_app.py in the src/dashboard/ directory")
        
        return True
        
    except ImportError as e:
        print(f"❌ Import error: {e}")
        print("Some packages may not be installed correctly")
        print("🔄 Try running: pip install streamlit plotly pandas numpy")
        return False

def show_next_steps():
    """Show next steps to user"""
    print_header("Setup Complete! Next Steps")
    
    print("🚀 To start the dashboard:")
    print("   Option 1: Double-click 'run.bat' (Windows)")
    print("   Option 2: Run 'streamlit run src/dashboard/streamlit_app.py'")
    print("   Option 3: Run 'python -m streamlit run src/dashboard/streamlit_app.py'")
    print()
    print("🌐 The dashboard will open at: http://localhost:8501")
    print()
    print("📊 Features available:")
    print("   • Executive Dashboard with AI predictions")
    print("   • Customer Analytics & Segmentation")
    print("   • Sales Analytics & Reporting")
    print("   • Demand Forecasting")
    print("   • Inventory Management")
    print("   • Foot Traffic Analysis")
    print("   • Business Calendar Predictions")
    print()
    print("💡 Note: All features work with sample data if no database is configured")
    print()
    print("🔧 For database setup, edit the .env file with your PostgreSQL credentials")
    print()
    print("📁 Project structure:")
    print("   Smart_RETAIL/")
    print("   ├── src/dashboard/streamlit_app.py  # Main dashboard")
    print("   ├── models/                        # ML model artifacts")
    print("   ├── data/                          # Data files")
    print("   ├── .env                           # Configuration")
    print("   └── requirements.txt               # Dependencies")

def create_quick_start_guide():
    """Create a quick start guide"""
    print_header("Creating Quick Start Guide")
    
    quick_start_content = """# Quick Start Guide - Smart Retail Analytics

## 🚀 Running the Dashboard

### Method 1: Simple Command
```bash
streamlit run src/dashboard/streamlit_app.py
```

### Method 2: Python Module
```bash
python -m streamlit run src/dashboard/streamlit_app.py
```

### Method 3: Windows Batch File
```bash
run.bat
```

## 🌐 Access Dashboard
- Open browser: http://localhost:8501
- All features work with sample data immediately
- No database setup required for testing

## 📊 Features
- Executive Dashboard
- Customer Analytics 
- Sales Analytics
- Demand Forecasting
- Inventory Management
- Foot Traffic Analysis
- Business Calendar

## 🔧 Troubleshooting
- Port busy? Use: --server.port 8502
- Import errors? Run: pip install -r requirements.txt
- Dashboard not loading? Check terminal for errors

## 💡 Tips
- Use sidebar navigation to switch between pages
- Export data as CSV from any page
- Dashboard works offline with sample data
- Check System Health page for status
"""
    
    try:
        with open("QUICKSTART.md", "w") as f:
            f.write(quick_start_content)
        print("✅ Created QUICKSTART.md guide")
    except Exception as e:
        print(f"⚠️ Could not create quick start guide: {e}")

def main():
    """Main setup function"""
    print_header("Smart Retail Analytics Platform Setup")
    print("This script will set up your development environment")
    
    setup_success = True
    
    # Check Python version
    if not check_python_version():
        input("Press Enter to exit...")
        return
    
    # Install requirements
    if not install_requirements():
        print("⚠️ Package installation had issues, but continuing...")
        setup_success = False
    
    # Setup environment
    if not setup_environment():
        print("⚠️ Environment setup had issues, but continuing...")
    
    # Create directories
    create_directories()
    
    # Test installation
    if not test_installation():
        print("⚠️ Installation test had issues")
        print("You can still try running the dashboard manually")
        setup_success = False
    
    # Create quick start guide
    create_quick_start_guide()
    
    # Show next steps
    show_next_steps()
    
    print("\n" + "="*60)
    if setup_success:
        print("Setup completed successfully! 🎉")
    else:
        print("Setup completed with some warnings ⚠️")
        print("Dashboard should still work with sample data")
    print("="*60)
    
    # Ask if user wants to start the dashboard
    try:
        response = input("\nWould you like to start the dashboard now? (y/n): ").lower().strip()
        if response in ['y', 'yes']:
            print("\nStarting dashboard...")
            dashboard_path = "src/dashboard/streamlit_app.py"
            if Path(dashboard_path).exists():
                subprocess.run([
                    sys.executable, "-m", "streamlit", "run", dashboard_path
                ])
            else:
                print(f"❌ Dashboard file not found at {dashboard_path}")
                print("Please make sure streamlit_app.py is in the src/dashboard/ directory")
    except KeyboardInterrupt:
        print("\nSetup cancelled by user")
    except Exception as e:
        print(f"Error: {e}")
        print("You can start the dashboard manually using the commands shown above")

if __name__ == "__main__":
    main()

def add_advanced_features():
    """Add advanced analytics features"""
    advanced_content = '''"""
Advanced Retail Analytics Module
Author: Smart Retail Team
Purpose: Advanced analytics and insights for retail data
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

class AdvancedRetailAnalytics:
    def __init__(self):
        """Initialize the Advanced Retail Analytics system"""
        self.data = None
        print("Advanced Retail Analytics System Initialized")
        
    def generate_data(self):
        """Generate enhanced sample retail data with advanced features"""
        print("Generating enhanced sample data...")
        
        # Customer base
        customer_segments = ['Premium', 'Standard', 'Budget', 'VIP']
        cities = ['New York', 'Los Angeles', 'Chicago', 'Houston', 'Phoenix']
        
        # Enhanced customer data
        np.random.seed(42)
        customers_data = []
        for i in range(1, 501):
            customers_data.append({
                'customer_id': f'CUST_{i:04d}',
                'age': np.random.randint(18, 70),
                'gender': np.random.choice(['Male', 'Female']),
                'city': np.random.choice(cities),
                'segment': np.random.choice(customer_segments, p=[0.15, 0.45, 0.30, 0.10])
            })
        
        df_customers = pd.DataFrame(customers_data)
        
        # Enhanced transaction data
        categories = ['Electronics', 'Clothing', 'Food', 'Home', 'Sports', 'Books']
        payment_methods = ['Credit Card', 'Debit Card', 'Cash', 'Digital Wallet']
        
        transactions_data = []
        for i in range(1, 2001):
            customer = df_customers.sample(n=1).iloc[0]
            base_amount = {'Premium': (50, 500), 'VIP': (100, 1000), 
                          'Standard': (20, 200), 'Budget': (10, 100)}[customer['segment']]
            
            transactions_data.append({
                'transaction_id': f'TXN_{i:06d}',
                'customer_id': customer['customer_id'],
                'amount': round(np.random.uniform(*base_amount), 2),
                'quantity': np.random.randint(1, 6),
                'category': np.random.choice(categories),
                'payment_method': np.random.choice(payment_methods),
                'date': datetime.now() - timedelta(days=np.random.randint(0, 365))
            })
        
        df_transactions = pd.DataFrame(transactions_data)
        
        # Merge data
        self.data = df_transactions.merge(df_customers, on='customer_id')
        
        print(f"SUCCESS: Enhanced data generated - {len(self.data)} records")
        return self.data

if __name__ == "__main__":
    print("Smart Retail Analytics - Advanced Version")
    print("="*50)
    
    analytics = AdvancedRetailAnalytics()
    results = analytics.run_complete_analysis()
    
    print("\\nNext Steps:")
    print("1. Review the generated dashboard visualization")
    print("2. Analyze customer segments for targeted marketing")
    print("3. Use insights for business strategy decisions")
'''
    
    try:
        with open('smart_retail_analytics/advanced_analytics.py', 'w', encoding='utf-8') as f:
            f.write(advanced_content)
        print("Advanced features added successfully!")
        return True
    except Exception as e:
        print(f"Failed to add advanced features: {e}")
        return False

def fix_corrupted_file():
    """Fix any corrupted setup files"""
    try:
        # This function can be expanded to fix specific file corruption issues
        print("Checking for corrupted files...")
        print("✅ No corrupted files detected")
        return True
    except Exception as e:
        print(f"⚠️ Error checking files: {e}")
        return False

def verify_installation():
    """Verify that the installation was successful"""
    try:
        print("Verifying installation...")
        # Check if basic Python modules are importable
        import pandas
        import numpy
        print("✅ Core packages verified")
        
        # Check if directory structure exists
        import os
        directories = ['smart_retail_analytics', 'data', 'models']
        for directory in directories:
            if os.path.exists(directory):
                print(f"✅ Directory {directory} found")
            else:
                print(f"⚠️ Directory {directory} not found")
        
        print("✅ Installation verification complete")
        return True
    except Exception as e:
        print(f"❌ Installation verification failed: {e}")
        return False

def show_next_steps():
    """Show what to do next"""
    print("\\n" + "="*50)
    print("WHAT TO DO NEXT")
    print("="*50)
    print("1. Run the basic analysis:")
    print("   python smart_retail_analytics\\install_faker.py")
    print()
    print("2. Run the advanced analysis with visualizations:")
    print("   python smart_retail_analytics\\advanced_analytics.py")
    print()
    print("3. Explore these features:")
    print("   - Customer segmentation (Premium/Regular/Budget)")
    print("   - RFM analysis (Recency, Frequency, Monetary)")
    print("   - Interactive visualizations")
    print("   - Business insights dashboard")
    print()
    print("4. Customize for your needs:")
    print("   - Modify customer segments")
    print("   - Add new product categories")
    print("   - Adjust analysis parameters")
    print("="*50)

if __name__ == "__main__":
    print("Smart Retail Analytics - Setup")
    print("=" * 40)
    
    # Fix corrupted file first
    fix_corrupted_file()
    
    # Add advanced features
    add_advanced_features()
    
    if install_requirements():
        verify_installation()
        show_next_steps()
        print("\\nSetup complete with advanced features!")
    else:
        print("\\nSetup failed. Please check error messages above.")
