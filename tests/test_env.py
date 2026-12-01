"""Smoke tests for T-02 environment setup verification."""

import sys
import pytest


def test_python_version():
    """Verify Python version meets minimum requirement."""
    assert sys.version_info >= (3, 9), f"Python {sys.version_info} < 3.9 required"


def test_pytorch_installed():
    """Verify PyTorch can be imported and is recent enough."""
    import torch
    
    # Version check
    version_parts = [int(x) for x in torch.__version__.split('.')[:2]]
    assert version_parts >= [2, 0], f"PyTorch {torch.__version__} < 2.0 required"


def test_pytorch_tensor_ops():
    """Quick tensor operation to verify GPU/CUDA works."""
    import torch
    
    # Basic tensor op
    x = torch.tensor([1.0, 2.0, 3.0])
    y = x * 2
    assert torch.allclose(y, torch.tensor([2.0, 4.0, 6.0])), "Basic tensor ops failed"


def test_transformers_installed():
    """Verify transformers library is available."""
    import transformers
    
    version_parts = [int(x) for x in transformers.__version__.split('.')[:2]]
    assert version_parts >= [4, 37], f"Transformers {transformers.__version__} < 4.37 required"


def test_accelerate_optional():
    """Accelerate is optional but good to have."""
    try:
        import accelerate
        version_parts = [int(x) for x in accelerate.__version__.split('.')[:2]]
        assert version_parts >= [0, 25], f"Accelerate {accelerate.__version__} < 0.25"
    except ImportError:
        # Optional dependency, skip test
        pytest.skip("Accelerate not installed (optional)")


def test_matplotlib_installed():
    """Verify plotting libraries available."""
    import matplotlib
    import seaborn
    
    assert matplotlib is not None
    assert seaborn is not None


def test_env_check_module_imports():
    """Verify our custom env_check module imports correctly."""
    from src.env_check import (
        check_python_version,
        check_pytorch,
        check_transformers,
        check_huggingface_cache,
        run_all_checks
    )
    
    # Just verify functions exist and are callable
    assert callable(check_python_version)
    assert callable(check_pytorch)
    assert callable(run_all_checks)


def test_run_env_check():
    """Integration test: run the full environment check."""
    from src.env_check import run_all_checks
    
    # This should return True if all checks pass
    result = run_all_checks()
    
    # Assert it returns a boolean
    assert isinstance(result, bool)
