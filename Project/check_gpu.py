"""Verify PyTorch Apple Silicon MPS availability for Brain Tumor Detection."""

import sys
import torch


def main() -> int:
    """Check MPS build/availability and verify a tensor operation on device='mps'."""
    mps_built = torch.backends.mps.is_built()
    mps_available = torch.backends.mps.is_available()
    device = "mps" if mps_available else "cpu"

    print(f"Python version: {sys.version.split()[0]}")
    print(f"PyTorch version: {torch.__version__}")
    print(f"torch.backends.mps.is_built(): {mps_built}")
    print(f"torch.backends.mps.is_available(): {mps_available}")
    print(f"Selected device: {device}")

    if not mps_available:
        print("Apple MPS is not available in this execution environment.")
        return 1

    tensor = torch.ones((2, 2), device="mps")
    result = (tensor * 2).sum().item()
    print(f"MPS test tensor sum on device='mps': {result}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
