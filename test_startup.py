#!/usr/bin/env python3
"""
Startup tests for PhotoBook Service
Tests basic functionality and dependencies before starting the main application.
"""

import sys
import os
import importlib
import traceback
from typing import List, Tuple


def test_imports() -> Tuple[bool, List[str]]:
    """Test that all required modules can be imported."""
    errors = []
    
    # Required modules for the application
    required_modules = [
        'fastapi',
        'pydantic', 
        'requests',
        'PIL',
        'numpy',
        'cv2',
        'sklearn',
        'imagehash',
        'dotenv',
        'google.generativeai',
        'uvicorn',
        'matplotlib',
        'skimage'
    ]
    
    # Optional modules (with fallback handling in code)
    optional_modules = [
        'torch',
        'sentence_transformers'
    ]
    
    print("Testing required module imports...")
    for module in required_modules:
        try:
            importlib.import_module(module)
            print(f"  ✓ {module}")
        except ImportError as e:
            error_msg = f"  ✗ {module}: {str(e)}"
            print(error_msg)
            errors.append(error_msg)
    
    print("\nTesting optional module imports...")
    for module in optional_modules:
        try:
            importlib.import_module(module)
            print(f"  ✓ {module}")
        except ImportError:
            print(f"  ~ {module}: Optional module not available (will use fallback)")
    
    return len(errors) == 0, errors


def test_environment() -> Tuple[bool, List[str]]:
    """Test environment variables and configuration."""
    errors = []
    
    print("\nTesting environment configuration...")
    
    # Check Python version
    if sys.version_info < (3, 8):
        error_msg = f"Python 3.8+ required, found {sys.version_info.major}.{sys.version_info.minor}"
        print(f"  ✗ {error_msg}")
        errors.append(error_msg)
    else:
        print(f"  ✓ Python version: {sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}")
    
    # Check working directory and key files
    required_files = [
        'Photobook_service.py',
        'Image_filter.py',
        'new_image_clustering.py',
        'TreeMap_collage_creation.py',
        'saliency_image_crop.py'
    ]
    
    for file in required_files:
        if os.path.exists(file):
            print(f"  ✓ {file}")
        else:
            error_msg = f"Required file missing: {file}"
            print(f"  ✗ {error_msg}")
            errors.append(error_msg)
    
    # Check environment variables (these are optional but good to report)
    env_vars = ['PORT', 'GEMINI_API_KEY', 'IMGBB_API_KEY']
    for var in env_vars:
        value = os.getenv(var)
        if value:
            print(f"  ✓ {var}: {'*' * min(len(value), 8)}...")
        else:
            print(f"  ~ {var}: Not set (optional)")
    
    return len(errors) == 0, errors


def test_basic_functionality() -> Tuple[bool, List[str]]:
    """Test basic functionality of core modules."""
    errors = []
    
    print("\nTesting basic functionality...")
    
    try:
        # Test PIL
        from PIL import Image
        test_img = Image.new('RGB', (100, 100), color='red')
        print("  ✓ PIL image creation")
    except Exception as e:
        error_msg = f"PIL test failed: {str(e)}"
        print(f"  ✗ {error_msg}")
        errors.append(error_msg)
    
    try:
        # Test numpy
        import numpy as np
        arr = np.array([1, 2, 3])
        print("  ✓ NumPy array creation")
    except Exception as e:
        error_msg = f"NumPy test failed: {str(e)}"
        print(f"  ✗ {error_msg}")
        errors.append(error_msg)
    
    try:
        # Test OpenCV
        import cv2
        print(f"  ✓ OpenCV version: {cv2.__version__}")
    except Exception as e:
        error_msg = f"OpenCV test failed: {str(e)}"
        print(f"  ✗ {error_msg}")
        errors.append(error_msg)
    
    try:
        # Test FastAPI import
        from fastapi import FastAPI
        app = FastAPI()
        print("  ✓ FastAPI app creation")
    except Exception as e:
        error_msg = f"FastAPI test failed: {str(e)}"
        print(f"  ✗ {error_msg}")
        errors.append(error_msg)
    
    return len(errors) == 0, errors


def main():
    """Run all startup tests."""
    print("=== PhotoBook Service Startup Tests ===")
    print(f"Python executable: {sys.executable}")
    print(f"Working directory: {os.getcwd()}")
    print(f"Python path: {sys.path[0]}")
    
    all_passed = True
    all_errors = []
    
    # Run all tests
    tests = [
        ("Import Tests", test_imports),
        ("Environment Tests", test_environment),
        ("Basic Functionality Tests", test_basic_functionality)
    ]
    
    for test_name, test_func in tests:
        try:
            passed, errors = test_func()
            if not passed:
                all_passed = False
                all_errors.extend(errors)
        except Exception as e:
            error_msg = f"{test_name} crashed: {str(e)}"
            print(f"  ✗ {error_msg}")
            all_passed = False
            all_errors.append(error_msg)
            traceback.print_exc()
    
    print("\n=== Test Summary ===")
    if all_passed:
        print("✓ All startup tests passed!")
        sys.exit(0)
    else:
        print(f"✗ {len(all_errors)} test(s) failed:")
        for error in all_errors:
            print(f"  - {error}")
        print("\nThe application may still start but some features might not work correctly.")
        sys.exit(1)


if __name__ == "__main__":
    main()