#!/usr/bin/env python3

import sys
import os
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def test_imports():
    """Test if all required modules can be imported"""
    logger.info("Testing imports...")
    
    try:
        import fastapi
        logger.info("✓ FastAPI imported successfully")
    except ImportError as e:
        logger.error(f"✗ FastAPI import failed: {e}")
        return False
    
    try:
        from PIL import Image
        logger.info("✓ PIL imported successfully")
    except ImportError as e:
        logger.error(f"✗ PIL import failed: {e}")
        return False
    
    try:
        import cv2
        logger.info("✓ OpenCV imported successfully")
    except ImportError as e:
        logger.error(f"✗ OpenCV import failed: {e}")
        return False
    
    try:
        import numpy as np
        logger.info("✓ NumPy imported successfully")
    except ImportError as e:
        logger.error(f"✗ NumPy import failed: {e}")
        return False
    
    try:
        from Image_filter import ImageFilterService
        logger.info("✓ ImageFilterService imported successfully")
    except ImportError as e:
        logger.error(f"✗ ImageFilterService import failed: {e}")
        return False
    
    try:
        from new_image_clustering import ImageClusteringService
        logger.info("✓ ImageClusteringService imported successfully")
    except ImportError as e:
        logger.error(f"✗ ImageClusteringService import failed: {e}")
        return False
    
    try:
        from TreeMap_collage_creation import TreemapCollageGenerator
        logger.info("✓ TreemapCollageGenerator imported successfully")
    except ImportError as e:
        logger.error(f"✗ TreemapCollageGenerator import failed: {e}")
        return False
    
    return True

def test_service_initialization():
    """Test if the PhotobookService can be initialized"""
    logger.info("Testing service initialization...")
    
    try:
        # Set working directory to the script's directory
        script_dir = os.path.dirname(os.path.abspath(__file__))
        os.chdir(script_dir)
        
        from Photobook_service import PhotobookService
        logger.info("✓ PhotobookService imported successfully")
        
        service = PhotobookService()
        logger.info("✓ PhotobookService initialized successfully")
        return True
        
    except Exception as e:
        logger.error(f"✗ PhotobookService initialization failed: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return False

def main():
    """Run all tests"""
    logger.info("=== PhotoBook Service Startup Test ===")
    
    # Test imports
    if not test_imports():
        logger.error("Import tests failed")
        sys.exit(1)
    
    # Test service initialization
    if not test_service_initialization():
        logger.error("Service initialization tests failed")
        sys.exit(1)
    
    logger.info("=== All tests passed! ===")
    logger.info("Service should start successfully")

if __name__ == "__main__":
    main()
