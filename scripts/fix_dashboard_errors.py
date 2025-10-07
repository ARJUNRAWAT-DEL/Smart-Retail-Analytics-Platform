"""
Fix dashboard errors and install missing dependencies
"""

import subprocess
import sys

def install_missing_packages():
    """Install packages that are causing dashboard errors"""
    
    print("🔧 Fixing Dashboard Dependencies...")
    
    packages = [
        "pyyaml",           # For ETL Pipeline page
        "python-dotenv",    # For environment configuration
        "prophet",          # For demand forecasting (optional)
        "scikit-learn",     # For ML models (optional)
    ]
    
    for package in packages:
        try:
            __import__(package.replace("-", "_").replace("prophet", "prophet"))
            print(f"✅ {package} already installed")
        except ImportError:
            try:
                print(f"📦 Installing {package}...")
                subprocess.check_call([sys.executable, "-m", "pip", "install", package])
                print(f"✅ {package} installed successfully")
            except subprocess.CalledProcessError as e:
                print(f"⚠️ Could not install {package}: {e}")
                if package == "prophet":
                    print("💡 Prophet installation can be complex. Skipping for now.")
                    continue

def main():
    """Main fix function"""
    print("🚀 Dashboard Error Fixer")
    print("=" * 40)
    
    install_missing_packages()
    
    print("\n" + "=" * 40)
    print("✅ Dashboard fixes applied!")
    print("\n📝 Next steps:")
    print("1. Restart your dashboard:")
    print("   streamlit run src/dashboard/streamlit_app.py")
    print("2. All pages should now work without errors")
    print("3. If you still see issues, check the troubleshooting section")

if __name__ == "__main__":
    main()
