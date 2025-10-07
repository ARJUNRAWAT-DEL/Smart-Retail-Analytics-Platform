"""
Project setup script to initialize Smart Retail Analytics Platform
"""

import os
import sys
from pathlib import Path
import subprocess

def create_directories():
    """Create necessary project directories"""
    
    project_root = Path(__file__).parent.parent
    
    directories = [
        "src/dashboard",
        "src/utils", 
        "src/ml",
        "src/etl", 
        "src/api",
        "data/raw",
        "data/processed", 
        "data/models",
        "config",
        "docs",
        "tests",
        "logs",
        "notebooks",
        "scripts"
    ]
    
    print("📁 Creating project directories...")
    
    for directory in directories:
        dir_path = project_root / directory
        dir_path.mkdir(parents=True, exist_ok=True)
        
        # Create __init__.py files for Python packages
        if directory.startswith("src/"):
            init_file = dir_path / "__init__.py"
            if not init_file.exists():
                init_file.touch()
    
    print("✅ Project directories created")

def install_dependencies():
    """Install required Python packages"""
    
    print("📦 Installing dependencies...")
    
    # Core packages
    packages = [
        "streamlit",
        "plotly", 
        "pandas",
        "numpy",
        "scikit-learn",
        "matplotlib",
        "seaborn"
    ]
    
    for package in packages:
        try:
            __import__(package.replace("-", "_"))
            print(f"✅ {package} already installed")
        except ImportError:
            try:
                subprocess.check_call([sys.executable, "-m", "pip", "install", package])
                print(f"✅ {package} installed")
            except subprocess.CalledProcessError:
                print(f"⚠️ Failed to install {package}")

def create_init_files():
    """Create __init__.py files for proper Python package structure"""
    
    project_root = Path(__file__).parent.parent
    
    # Create main package __init__.py
    main_init = project_root / "smart_retail_analytics" / "__init__.py"
    main_init.parent.mkdir(exist_ok=True)
    
    if not main_init.exists():
        main_init.write_text('"""Smart Retail Analytics Platform"""')
    
    # Create src package structure
    src_init = project_root / "smart_retail_analytics" / "src" / "__init__.py" 
    src_init.parent.mkdir(parents=True, exist_ok=True)
    
    if not src_init.exists():
        src_init.write_text("")
    
    print("✅ Package structure initialized")

def check_environment():
    """Check Python environment and requirements"""
    
    print("🔍 Checking environment...")
    
    # Check Python version
    python_version = sys.version_info
    if python_version < (3, 8):
        print(f"⚠️ Python {python_version.major}.{python_version.minor} detected. Python 3.8+ recommended")
    else:
        print(f"✅ Python {python_version.major}.{python_version.minor}.{python_version.micro}")
    
    # Check if in virtual environment
    if hasattr(sys, 'real_prefix') or (hasattr(sys, 'base_prefix') and sys.base_prefix != sys.prefix):
        print("✅ Virtual environment detected")
    else:
        print("⚠️ Not in virtual environment. Consider using: python -m venv venv")

def main():
    """Main setup function"""
    
    print("🚀 Smart Retail Analytics - Project Setup")
    print("=" * 50)
    
    try:
        check_environment()
        create_directories()
        create_init_files()
        install_dependencies()
        
        print("\n" + "=" * 50)
        print("✅ Project setup completed successfully!")
        print("\n🎯 Next steps:")
        print("1. Run: python scripts/run_dashboard.py")
        print("2. Or: streamlit run src/dashboard/streamlit_app.py")
        print("3. Visit: http://localhost:8501")
        
    except Exception as e:
        print(f"\n❌ Setup failed: {e}")
        return False
    
    return True

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
