"""Test suite for LocalVehicleGovernor (Florence-2 model)."""

import numpy as np
import torch
import pytest
from src.local_vlm.florence import LocalVehicleGovernor


def test_florence_model_loading():
    """Test that Florence-2 model loads correctly in float16 precision."""
    governor = LocalVehicleGovernor()
    
    # Verify model is available
    assert governor.available, "Florence-2 model should be available"
    assert governor.model is not None, "Model should be loaded"
    assert governor.processor is not None, "Processor should be loaded"
    
    # Verify model is in float16
    if torch.cuda.is_available():
        assert governor.device.type == "cuda", "Model should be on CUDA"
        # Check that model parameters are float16
        first_param = next(governor.model.parameters())
        assert first_param.dtype == torch.float16, "Model should be in float16 precision"
    
    print("✓ Model loaded successfully")


def test_florence_analyze_crop():
    """Test analyze_crop with a dummy black image."""
    governor = LocalVehicleGovernor()
    
    if not governor.available:
        pytest.skip("Florence-2 model not available")
    
    # Create a dummy black image (640x360, BGR format)
    dummy_image = np.zeros((360, 640, 3), dtype=np.uint8)
    
    # Analyze the crop
    result = governor.analyze_crop(dummy_image)
    
    # Verify result structure
    assert isinstance(result, dict), "Result should be a dictionary"
    assert "color" in result, "Result should have 'color' key"
    assert "type" in result, "Result should have 'type' key"
    assert "distinctive_marks" in result, "Result should have 'distinctive_marks' key"
    
    # Verify types
    assert isinstance(result["color"], str), "Color should be a string"
    assert isinstance(result["type"], str), "Type should be a string"
    assert isinstance(result["distinctive_marks"], list), "Distinctive marks should be a list"
    
    print(f"✓ Analysis completed: {result}")


def test_vram_usage():
    """Test VRAM usage to ensure it fits within 4GB constraint."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available, cannot test VRAM usage")
    
    # Clear CUDA cache before measurement
    torch.cuda.empty_cache()
    
    # Measure baseline VRAM (before loading model)
    baseline_mb = torch.cuda.memory_allocated() / (1024 ** 2)
    
    # Load model
    governor = LocalVehicleGovernor()
    
    if not governor.available:
        pytest.skip("Florence-2 model not available")
    
    # Measure VRAM after loading
    vram_mb = torch.cuda.memory_allocated() / (1024 ** 2)
    vram_used_mb = vram_mb - baseline_mb
    
    print(f"\n{'='*50}")
    print(f"VRAM Memory Usage Report:")
    print(f"{'='*50}")
    print(f"Baseline VRAM:     {baseline_mb:.2f} MB")
    print(f"Total VRAM Used:   {vram_mb:.2f} MB")
    print(f"Model VRAM Used:   {vram_used_mb:.2f} MB")
    print(f"{'='*50}")
    
    # Verify we're under 3GB (safety margin for YOLO)
    max_vram_mb = 3 * 1024  # 3GB
    assert vram_mb < max_vram_mb, (
        f"VRAM usage ({vram_mb:.2f} MB) exceeds safety limit ({max_vram_mb:.2f} MB). "
        f"Need to ensure YOLO can also fit in 4GB total VRAM."
    )
    
    print(f"✓ VRAM usage is safe (< {max_vram_mb:.2f} MB)")
    print(f"{'='*50}\n")


if __name__ == "__main__":
    print("Running Florence-2 tests...\n")
    
    try:
        test_florence_model_loading()
        test_florence_analyze_crop()
        test_vram_usage()
        
        print("\n" + "="*50)
        print("All tests passed! ✓")
        print("="*50)
    except Exception as e:
        print(f"\n❌ Test failed: {e}")
        raise









