"""
Premium console logging utilizing the rich library.
"""
from rich.console import Console
from rich.logging import RichHandler
import logging

# Initialize a rich console
console = Console()

# Configure Python logging to use rich
logging.basicConfig(
    level=logging.INFO,
    format="%(message)s",
    datefmt="[%X]",
    handlers=[RichHandler(rich_tracebacks=True)]
)

logger = logging.getLogger("rich")

def log_info(message: str) -> None:
    """Logs an informational message."""
    logger.info(message)

def log_warning(message: str) -> None:
    """Logs a warning message."""
    logger.warning(message)

def log_error(message: str) -> None:
    """Logs an error message."""
    logger.error(message)

def log_success(message: str) -> None:
    """Logs a success message with green color via rich console."""
    console.print(f"[bold green]✓[/bold green] {message}")
