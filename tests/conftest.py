import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

os.environ.setdefault("ADAPTER_API_KEY", "public-token")
os.environ.setdefault("PROVIDER_providera_BASE_URL", "https://provider-a.example.com/v1")
os.environ.setdefault("PROVIDER_providera_API_KEY", "provider-a-key")
os.environ.setdefault("PROVIDER_providera_MODELS", "image-model-a")
