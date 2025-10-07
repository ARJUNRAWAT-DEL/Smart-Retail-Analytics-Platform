"""
Dashboard Setup and Launch Script
"""

import subprocess
import sys
import os
from pathlib import Path

def install_requirements():
    """Install required packages for the dashboard"""
    print("📦 Installing dashboard dependencies...")
    
    packages = [
        "streamlit>=1.28.0",
        "plotly>=5.15.0", 
        "python-dotenv>=1.0.0",
        "pyyaml>=6.0",
        "pandas>=1.5.0",
        "numpy>=1.24.0"
    ]
    
    for package in packages:
        try:
            print(f"Installing {package}...")
            subprocess.check_call([sys.executable, "-m", "pip", "install", package])
        except subprocess.CalledProcessError as e:
            print(f"❌ Failed to install {package}: {e}")
            return False
    
    print("✅ All dependencies installed successfully!")
    return True

def launch_dashboard():
    """Launch the Streamlit dashboard"""
    print("🚀 Launching Smart Retail Analytics Dashboard...")
    
    project_root = Path(__file__).parent.parent
    dashboard_path = project_root / "src" / "dashboard" / "streamlit_app.py"
    
    if not dashboard_path.exists():
        print(f"❌ Dashboard file not found: {dashboard_path}")
        return False
    
    try:
        # Change to project directory
        os.chdir(project_root)
        
        # Launch Streamlit
        subprocess.run([
            sys.executable, "-m", "streamlit", "run", 
            str(dashboard_path),
            "--server.port=8501",
            "--server.address=localhost"
        ])
        
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed to launch dashboard: {e}")
        return False
    except KeyboardInterrupt:
        print("\n🛑 Dashboard stopped by user")
        return True

def main():
    """Main setup and launch function"""
    print("🛒 Smart Retail Analytics Dashboard Setup")
    print("=" * 50)
    
    # Install dependencies
    if not install_requirements():
        print("❌ Setup failed during package installation")
        return
    
    print("\n" + "=" * 50)
    print("🎊 Setup completed successfully!")
    print("🔗 Dashboard will open at: http://localhost:8501")
    print("🛑 Press Ctrl+C to stop the dashboard")
    print("=" * 50)
    
    # Launch dashboard
    launch_dashboard()

if __name__ == "__main__":
    main()
