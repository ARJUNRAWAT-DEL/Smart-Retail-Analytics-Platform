"""
Script to run the Streamlit dashboard for Smart Retail Analytics Platform
"""

import subprocess
import sys
import os
from pathlib import Path

def run_dashboard():
    """Run the Streamlit dashboard"""
    
    # Get the project root directory
    project_root = Path(__file__).parent.parent
    dashboard_path = project_root / "src" / "dashboard" / "streamlit_app.py"
    
    print("🚀 Smart Retail Analytics Dashboard Launcher")
    print("=" * 50)
    
    if not dashboard_path.exists():
        print(f"❌ Dashboard file not found: {dashboard_path}")
        print("💡 Make sure you're in the project root directory")
        return False
    
    print(f"📁 Project root: {project_root}")
    print(f"📊 Dashboard file: {dashboard_path}")
    print("🌐 Dashboard will open at: http://localhost:8501")
    print("⏹️  Press Ctrl+C to stop the dashboard")
    print()
    
    try:
        print("🔄 Installing required packages...")
        
        # Install streamlit if not available
        try:
            import streamlit
            print("✅ Streamlit is already installed")
        except ImportError:
            print("📦 Installing Streamlit...")
            subprocess.check_call([sys.executable, "-m", "pip", "install", "streamlit", "plotly"])
            print("✅ Streamlit installed successfully")
        
        # Install other required packages
        required_packages = ["plotly", "pandas", "numpy"]
        for package in required_packages:
            try:
                __import__(package)
            except ImportError:
                print(f"📦 Installing {package}...")
                subprocess.check_call([sys.executable, "-m", "pip", "install", package])
        
        print("✅ All dependencies ready")
        print("🚀 Starting dashboard...")
        print()
        
        # Run streamlit
        cmd = [sys.executable, "-m", "streamlit", "run", str(dashboard_path), "--server.port", "8501"]
        
        # Set environment variable for proper module loading
        env = os.environ.copy()
        env["PYTHONPATH"] = str(project_root)
        
        subprocess.run(cmd, cwd=str(project_root), env=env)
        
    except KeyboardInterrupt:
        print("\n⏹️  Dashboard stopped by user")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Error installing dependencies: {e}")
        return False
    except Exception as e:
        print(f"❌ Error running dashboard: {e}")
        print("\n🔧 Troubleshooting:")
        print("1. Make sure you're in the virtual environment")
        print("2. Check that all dependencies are installed")
        print("3. Verify the project structure is correct")
        return False

if __name__ == "__main__":
    success = run_dashboard()
    if not success:
        sys.exit(1)
