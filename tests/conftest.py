"""Test configuration for HyperClovaX SDK tests."""

import os
import pytest
from dotenv import load_dotenv

# Load environment variables
load_dotenv()


@pytest.fixture
def api_key():
    """Get API key from environment."""
    key = os.getenv("HYPERCLOVAX_API_KEY")
    if not key:
        pytest.skip("HYPERCLOVAX_API_KEY not set")
    return key


@pytest.fixture
def client(api_key):
    """Create HyperClovaX client with extended timeout for tests."""
    from hyperclovax import HyperClovaX
    # Use longer timeout for tests to handle thinking operations
    return HyperClovaX(api_key=api_key, timeout=300.0)