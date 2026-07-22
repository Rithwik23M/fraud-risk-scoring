"""
Shared logger for the fraud risk scoring pipeline.

Every module imports this logger rather than using print statements.
This ensures consistent, structured output across the entire pipeline.
"""

import logging
import os
from dotenv import load_dotenv

load_dotenv()

LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()

logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.INFO),

format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)


def get_logger(name: str) -> logging.Logger:
    """
    Return a named logger for the calling module.

    Usage:
        from src.utils.logger import get_logger
        logger = get_logger(__name__)
        logger.info("Pipeline started")
    """
    return logging.getLogger(name)
