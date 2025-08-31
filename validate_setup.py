#!/usr/bin/env python3
"""
Validate ArXiv Collector Setup
Checks that all components can be imported and basic configuration is valid
"""

import sys
from pathlib import Path

def check_imports():
    """Check if all required modules can be imported"""
    print("🔍 Checking imports...")
    
    try:
        import config
        print("✅ config.py")
    except ImportError as e:
        print(f"❌ config.py: {e}")
        return False
    
    try:
        import arxiv_client
        print("✅ arxiv_client.py")
    except ImportError as e:
        print(f"❌ arxiv_client.py: {e}")
        return False
    
    try:
        import pdf_processor
        print("✅ pdf_processor.py")
    except ImportError as e:
        print(f"❌ pdf_processor.py: {e}")
        return False
    
    try:
        import qdrant_manager
        print("✅ qdrant_manager.py")
    except ImportError as e:
        print(f"❌ qdrant_manager.py: {e}")
        return False
    
    # Check sentence-transformers (may not be installed yet)
    try:
        import sentence_transformers
        print("✅ sentence_transformers")
    except ImportError:
        print("⚠️  sentence_transformers not installed (will be installed with requirements.txt)")
    
    return True

def check_config():
    """Check basic configuration"""
    print("\n🔧 Checking configuration...")
    
    try:
        import config
        
        # Check directories
        print(f"📁 Base directory: {config.BASE_DIR}")
        print(f"📁 Downloads directory: {config.DOWNLOADS_DIR}")
        print(f"📁 Logs directory: {config.LOGS_DIR}")
        
        # Check categories
        print(f"🗂️  ArXiv categories: {len(config.ARXIV_CATEGORIES)} configured")
        for cat in config.ARXIV_CATEGORIES:
            print(f"   - {cat}")
        
        # Check environment file
        env_file = config.BASE_DIR / ".env"
        if env_file.exists():
            print("✅ .env file found")
        else:
            print("⚠️  .env file not found - you'll need to create it with Qdrant credentials")
        
        return True
        
    except Exception as e:
        print(f"❌ Configuration error: {e}")
        return False

def check_files():
    """Check if all required files exist"""
    print("\n📄 Checking required files...")
    
    required_files = [
        "main.py",
        "arxiv_client.py", 
        "pdf_processor.py",
        "qdrant_manager.py",
        "config.py",
        "requirements.txt",
        "run_test.sh",
        "run_full.sh"
    ]
    
    missing_files = []
    for file in required_files:
        if Path(file).exists():
            print(f"✅ {file}")
        else:
            print(f"❌ {file}")
            missing_files.append(file)
    
    return len(missing_files) == 0

def check_requirements():
    """Check requirements.txt content"""
    print("\n📦 Checking requirements.txt...")
    
    try:
        with open("requirements.txt") as f:
            requirements = f.read().strip().split('\n')
        
        expected_packages = [
            "sentence-transformers",
            "qdrant-client", 
            "requests",
            "PyPDF2",
            "pdfplumber",
            "tqdm",
            "numpy"
        ]
        
        for pkg in expected_packages:
            found = any(pkg.lower() in req.lower() for req in requirements)
            if found:
                print(f"✅ {pkg}")
            else:
                print(f"❌ {pkg} missing")
        
        return True
        
    except FileNotFoundError:
        print("❌ requirements.txt not found")
        return False

def main():
    """Main validation function"""
    print("🧪 ArXiv Collector Setup Validation")
    print("=" * 40)
    
    checks = [
        ("Files", check_files),
        ("Imports", check_imports),
        ("Configuration", check_config),
        ("Requirements", check_requirements)
    ]
    
    all_passed = True
    
    for check_name, check_func in checks:
        try:
            result = check_func()
            if not result:
                all_passed = False
        except Exception as e:
            print(f"❌ {check_name} check failed: {e}")
            all_passed = False
    
    print("\n" + "=" * 40)
    
    if all_passed:
        print("🎉 All checks passed! Setup looks good.")
        print("\nNext steps:")
        print("1. Create .env file with Qdrant credentials")
        print("2. Install dependencies: pip install -r requirements.txt")
        print("3. Run test: ./run_test.sh")
    else:
        print("❌ Some checks failed. Please fix the issues above.")
    
    print("\n📚 For detailed usage instructions, see:")
    print("   - README.md")
    print("   - PIPELINE_USAGE.md")
    
    return 0 if all_passed else 1

if __name__ == "__main__":
    sys.exit(main())