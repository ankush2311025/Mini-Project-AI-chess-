# test_install.py
try:
    import fastapi
    import torch
    import chess
    import numpy as np
    print("✅ All imports successful!")
    print(f"FastAPI version: {fastapi.__version__}")
    print(f"PyTorch version: {torch.__version__}")
    print(f"Chess version: {chess.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
except ImportError as e:
    print(f"❌ Import error: {e}")