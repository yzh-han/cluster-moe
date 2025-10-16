"""Configuration management module for myproj package."""

import tomllib
import logging
import sys
from pathlib import Path
from typing import Any, Optional, Dict
from datetime import datetime


class Config:
    """Configuration class to hold project settings.
    
    This class loads configuration from pyproject.toml file and provides
    convenient access to configuration values.
    """
    
    def __init__(self) -> None:
        """Initialize configuration by loading from pyproject.toml.
        
        Raises:
            FileNotFoundError: If pyproject.toml is not found in the current directory.
        """
        self.root: Path = Path.cwd()
        if not self.root.joinpath("pyproject.toml").is_file():
            raise FileNotFoundError("pyproject.toml not found in current directory.")
        
        self.config: Dict[str, Any] = tomllib.loads(
            (self.root / "pyproject.toml").read_text(encoding="utf-8")
        ).get("tool", {})

    def get(self, key: str, default: Any = None) -> Any:
        """Get a configuration value by key (safe method).
        
        Args:
            key: Configuration key to retrieve
            default: Default value if key is not found
            
        Returns:
            Configuration value or default
        """
        return self.config.get(key, default)
    

# Global configuration instances
my_config: Dict[str, Any] = Config().get("myproj", {}).get("config", {})
my_config["log_level"] = getattr(logging, my_config.get("log_level", "INFO").upper(), logging.INFO)
flwr_config: Dict[str, Any] = Config().get("flwr", {})


def setup_logger(
    name: str = "training",
    log_dir: Optional[Path] = None,
    log_file: Optional[str] = None,
    level: int = logging.INFO,
    format_string: Optional[str] = None
) -> logging.Logger:
    """Setup logger with both file and console handlers.
    
    Args:
        name: Logger name
        log_dir: Directory to save log files (optional)
        log_file: Log file name (optional, auto-generated if not provided)
        level: Logging level
        format_string: Custom format string for log messages
        
    Returns:
        Configured logger instance
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False  # Prevent propagation to root logger
    
    # Avoid adding handlers multiple times
    if logger.handlers:
        return logger
    
    # Default format
    if format_string is None:
        format_string = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    
    formatter = logging.Formatter(format_string)
    
    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # File handler (optional)
    if log_dir is not None:
        log_dir = Path(log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        
        if log_file is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            log_file = f"training_{timestamp}.log"
        
        file_handler = logging.FileHandler(log_dir / log_file)
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    return logger



