"""
MORBIUS logging: timestamped log files in the outputs directory.

Use setup_morbius_logging() at script start so all logging during the run
goes to a single file named with date and time (e.g. morbius_2025-03-11_14-30-00.log).
"""

from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path
from typing import Optional


def _default_output_dir() -> Path:
    """Output directory: project root / outputs."""
    return Path(__file__).resolve().parent.parent / "outputs"


class MorbiusLogger:
    """
    Sets up logging to a timestamped file in the outputs directory.
    All log records from the root logger (and child loggers) are written to that file.
    """

    def __init__(
        self,
        output_dir: Optional[Path] = None,
        log_filename_prefix: str = "morbius",
        also_console: bool = True,
        level: int = logging.DEBUG,
    ):
        """
        Args:
            output_dir: Directory for the log file. Default: repo outputs/.
            log_filename_prefix: Prefix for the log file name.
            also_console: If True, also emit log messages to the console.
            level: Logging level (e.g. logging.DEBUG, logging.INFO).
        """
        self.output_dir = output_dir or _default_output_dir()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.log_filename_prefix = log_filename_prefix
        self.also_console = also_console
        self.level = level
        self._file_handler: Optional[logging.FileHandler] = None
        self._console_handler: Optional[logging.StreamHandler] = None
        self._log_path: Optional[Path] = None

    def _timestamp_str(self) -> str:
        return datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

    @property
    def log_path(self) -> Optional[Path]:
        """Path to the current log file (set after start())."""
        return self._log_path

    def start(self) -> Path:
        """
        Create the log file and attach it to the root logger.
        Call this once at the beginning of your script.
        Returns the path to the log file.
        """
        log_path = self.output_dir / f"{self.log_filename_prefix}_{self._timestamp_str()}.log"
        self._log_path = log_path
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )

        self._file_handler = logging.FileHandler(log_path, encoding="utf-8")
        self._file_handler.setLevel(self.level)
        self._file_handler.setFormatter(formatter)

        root = logging.getLogger()
        root.setLevel(self.level)
        root.addHandler(self._file_handler)

        if self.also_console:
            self._console_handler = logging.StreamHandler()
            self._console_handler.setLevel(self.level)
            self._console_handler.setFormatter(formatter)
            root.addHandler(self._console_handler)

        return log_path

    def stop(self) -> None:
        """Remove handlers from the root logger. Call at script end if you want to detach."""
        root = logging.getLogger()
        if self._file_handler:
            root.removeHandler(self._file_handler)
            self._file_handler.close()
            self._file_handler = None
        if self._console_handler:
            root.removeHandler(self._console_handler)
            self._console_handler = None


def setup_morbius_logging(
    output_dir: Optional[Path] = None,
    log_filename_prefix: str = "morbius",
    also_console: bool = True,
    level: int = logging.INFO,
) -> tuple[logging.Logger, Path]:
    """
    One-shot setup: create a timestamped log file in outputs/ and configure the root logger.

    Use in scripts:

        from src.morbius_logging import setup_morbius_logging

        logger, log_path = setup_morbius_logging()
        logger.info("Simulation started.")
        # ... all logging (from this script and from src.*) goes to log_path

    Returns:
        (root_logger, path_to_log_file)
    """
    morbius_logger = MorbiusLogger(
        output_dir=output_dir,
        log_filename_prefix=log_filename_prefix,
        also_console=also_console,
        level=level,
    )
    log_path = morbius_logger.start()
    return logging.getLogger(), log_path
