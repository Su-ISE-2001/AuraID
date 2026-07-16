"""
SU8600 automated trajectory acquisition script for powder sample
"""
import argparse
import os
import time
from pathlib import Path

import su8600.function_modules

import logging
from logging.handlers import RotatingFileHandler
# Create logs directory if it doesn't exist
os.makedirs('logs', exist_ok=True)
# Configure logging
log_format_8600power = logging.Formatter('%(asctime)s - %(levelname)s - [%(filename)s:%(lineno)d]: %(message)s')
# File handler with rotation
file_handler = RotatingFileHandler(
    f'logs/{Path(__file__).stem}.log',
    maxBytes=10*1024*1024,  # 10MB
    backupCount=5
)
file_handler.setFormatter(log_format_8600power)
# Console handler
console_handler = logging.StreamHandler()
console_handler.setFormatter(log_format_8600power)
# Setup root logger
logger = logging.getLogger()
logger.setLevel(logging.INFO)
logger.addHandler(file_handler)
logger.addHandler(console_handler)


# ==================== Main ====================
if __name__ == "__main__":
    logger.info(f"{'=' * 50}")
    logger.info("Start statistics: SU8600 on powder sample")
    logger.info(f"{'=' * 50}\n")
    
    diameters = su8600.function_modules.read_diameters()
    if diameters:
        time.sleep(3)
        su8600.function_modules.measure_and_statis(diameters, logger=logger)
    else:
        logger.error("No diameters data found. Please run the scan first.")
