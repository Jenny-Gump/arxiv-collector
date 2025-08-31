#!/usr/bin/env python3
"""
Validation Script for Incremental Updates System
Validates the structure and basic functionality without requiring external dependencies.
This is a lightweight check to ensure the modules are correctly implemented.
"""

import ast
import inspect
import importlib.util
from pathlib import Path


def validate_module_structure(module_path: Path, expected_classes: list, expected_functions: list = None):
    """Validate that a module has the expected structure"""
    print(f"📁 Validating {module_path.name}...")
    
    if not module_path.exists():
        print(f"❌ Module file not found: {module_path}")
        return False
    
    try:
        # Parse the module to check structure
        with open(module_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        tree = ast.parse(content)
        
        # Find classes and functions
        found_classes = []
        found_functions = []
        
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                found_classes.append(node.name)
            elif isinstance(node, ast.FunctionDef) and not node.name.startswith('_'):
                found_functions.append(node.name)
        
        # Check expected classes
        missing_classes = []
        for expected_class in expected_classes:
            if expected_class not in found_classes:
                missing_classes.append(expected_class)
        
        if missing_classes:
            print(f"❌ Missing classes: {missing_classes}")
            return False
        
        # Check expected functions if provided
        if expected_functions:
            missing_functions = []
            for expected_func in expected_functions:
                if expected_func not in found_functions:
                    missing_functions.append(expected_func)
            
            if missing_functions:
                print(f"❌ Missing functions: {missing_functions}")
                return False
        
        print(f"✅ Found classes: {found_classes}")
        if expected_functions:
            print(f"✅ Found functions: {found_functions}")
        
        # Check for main execution
        has_main = 'if __name__ == "__main__":' in content
        if has_main:
            print(f"✅ Has main execution block")
        
        return True
        
    except Exception as e:
        print(f"❌ Error validating module: {e}")
        return False


def validate_incremental_updater():
    """Validate IncrementalUpdater module"""
    module_path = Path("incremental_updater.py")
    expected_classes = [
        "UpdateMetrics",
        "PaperVersion", 
        "IncrementalUpdater"
    ]
    expected_functions = ["main"]
    
    return validate_module_structure(module_path, expected_classes, expected_functions)


def validate_scheduler():
    """Validate UpdateScheduler module"""
    module_path = Path("scheduler.py")
    expected_classes = [
        "TaskStatus",
        "TaskPriority",
        "ScheduledTask",
        "ResourceLimits",
        "SchedulerConfig",
        "UpdateScheduler"
    ]
    expected_functions = ["create_default_schedules", "main"]
    
    return validate_module_structure(module_path, expected_classes, expected_functions)


def validate_version_manager():
    """Validate VersionManager module"""
    module_path = Path("version_manager.py")
    expected_classes = [
        "ChangeType",
        "ChangeSeverity", 
        "VersionDiff",
        "PaperVersionRecord",
        "VersionManager"
    ]
    expected_functions = ["main"]
    
    return validate_module_structure(module_path, expected_classes, expected_functions)


def validate_demo_script():
    """Validate the demo script"""
    module_path = Path("incremental_demo.py")
    expected_classes = ["IncrementalUpdateDemo"]
    expected_functions = ["main"]
    
    return validate_module_structure(module_path, expected_classes, expected_functions)


def validate_file_structure():
    """Validate that all required files exist"""
    print(f"\n📋 Validating File Structure...")
    
    required_files = [
        "incremental_updater.py",
        "scheduler.py", 
        "version_manager.py",
        "incremental_demo.py",
        "test_incremental_system.py",
        "INCREMENTAL_UPDATES_DOCUMENTATION.md",
        "requirements.txt"
    ]
    
    missing_files = []
    for file_name in required_files:
        file_path = Path(file_name)
        if file_path.exists():
            print(f"✅ {file_name}")
        else:
            print(f"❌ {file_name} - Missing")
            missing_files.append(file_name)
    
    if missing_files:
        print(f"\n❌ Missing required files: {missing_files}")
        return False
    
    return True


def validate_documentation():
    """Validate documentation exists and has content"""
    print(f"\n📚 Validating Documentation...")
    
    doc_path = Path("INCREMENTAL_UPDATES_DOCUMENTATION.md")
    if not doc_path.exists():
        print(f"❌ Documentation file missing")
        return False
    
    try:
        content = doc_path.read_text(encoding='utf-8')
        
        # Check for key sections
        required_sections = [
            "Overview",
            "System Architecture", 
            "Installation",
            "Usage",
            "Integration",
            "Monitoring",
            "Troubleshooting"
        ]
        
        missing_sections = []
        for section in required_sections:
            if section not in content:
                missing_sections.append(section)
        
        if missing_sections:
            print(f"❌ Missing documentation sections: {missing_sections}")
            return False
        
        # Check length
        if len(content) < 1000:
            print(f"❌ Documentation seems too short ({len(content)} chars)")
            return False
        
        print(f"✅ Documentation complete ({len(content)} chars)")
        print(f"✅ All required sections present")
        return True
        
    except Exception as e:
        print(f"❌ Error validating documentation: {e}")
        return False


def validate_requirements():
    """Validate requirements.txt has the needed dependencies"""
    print(f"\n📦 Validating Requirements...")
    
    req_path = Path("requirements.txt")
    if not req_path.exists():
        print(f"❌ requirements.txt missing")
        return False
    
    try:
        content = req_path.read_text()
        
        required_deps = [
            "croniter",
            "schedule", 
            "psutil",
            "qdrant-client",
            "requests"
        ]
        
        missing_deps = []
        for dep in required_deps:
            if dep not in content:
                missing_deps.append(dep)
        
        if missing_deps:
            print(f"❌ Missing dependencies: {missing_deps}")
            return False
        
        print(f"✅ All required dependencies present")
        return True
        
    except Exception as e:
        print(f"❌ Error validating requirements: {e}")
        return False


def check_import_syntax():
    """Check that all modules have valid Python syntax"""
    print(f"\n🔍 Checking Syntax...")
    
    python_files = [
        "incremental_updater.py",
        "scheduler.py",
        "version_manager.py", 
        "incremental_demo.py",
        "test_incremental_system.py"
    ]
    
    all_valid = True
    
    for file_name in python_files:
        file_path = Path(file_name)
        if not file_path.exists():
            continue
        
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
            
            # Try to parse the AST
            ast.parse(content)
            print(f"✅ {file_name} - Syntax OK")
            
        except SyntaxError as e:
            print(f"❌ {file_name} - Syntax Error: {e}")
            all_valid = False
        except Exception as e:
            print(f"❌ {file_name} - Error: {e}")
            all_valid = False
    
    return all_valid


def main():
    """Run all validation checks"""
    print("🔬 INCREMENTAL UPDATES SYSTEM - VALIDATION SUITE")
    print("=" * 60)
    
    checks = [
        ("File Structure", validate_file_structure),
        ("Syntax Check", check_import_syntax),
        ("IncrementalUpdater", validate_incremental_updater),
        ("Scheduler", validate_scheduler), 
        ("VersionManager", validate_version_manager),
        ("Demo Script", validate_demo_script),
        ("Documentation", validate_documentation),
        ("Requirements", validate_requirements)
    ]
    
    passed = 0
    failed = 0
    
    for check_name, check_func in checks:
        print(f"\n{'-' * 50}")
        try:
            if check_func():
                passed += 1
                print(f"✅ {check_name} - PASSED")
            else:
                failed += 1
                print(f"❌ {check_name} - FAILED")
        except Exception as e:
            failed += 1
            print(f"❌ {check_name} - ERROR: {e}")
    
    print(f"\n{'=' * 60}")
    print("VALIDATION SUMMARY")
    print(f"{'=' * 60}")
    print(f"✅ Checks Passed: {passed}")
    print(f"❌ Checks Failed: {failed}")
    print(f"📊 Success Rate: {(passed/(passed + failed)*100):.1f}%")
    
    if failed == 0:
        print(f"\n🎉 ALL VALIDATIONS PASSED!")
        print(f"The incremental update system is structurally sound.")
        print(f"\n💡 Next Steps:")
        print(f"1. Install dependencies: pip install -r requirements.txt")
        print(f"2. Configure .env file with API keys")  
        print(f"3. Run demo: python incremental_demo.py --full-demo")
        return True
    else:
        print(f"\n⚠️  Some validations failed.")
        print(f"Please fix the issues above before proceeding.")
        return False


if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)