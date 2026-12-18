import os
import sys
import jax
import jax.numpy as jnp
import pytest
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)


@pytest.fixture
def rng_key():
    return jax.random.PRNGKey(42)
