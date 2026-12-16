"""Official lightweight Python SDK for OpenPIT by Ridire Research."""

from openpit_client.client import DEFAULT_BASE_URL, OpenPIT, OpenPITError

__version__ = "0.1.0"

__all__ = [
    "DEFAULT_BASE_URL",
    "OpenPIT",
    "OpenPITError",
    "__version__",
]
