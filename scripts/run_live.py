"""Start the live DZ-Parking-ANPR Guard Dashboard & RTSP processing server."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_config


def main() -> int:
    parser = argparse.ArgumentParser(description="Run live DZ-Parking-ANPR server and Guard Dashboard.")
    parser.add_argument("--config", default="configs/config.yaml", help="Path to config.yaml")
    parser.add_argument("--host", default=None, help="Bind host (defaults to API_HOST or 0.0.0.0)")
    parser.add_argument("--port", type=int, default=None, help="Bind port (defaults to API_PORT or 8001)")
    args = parser.parse_args()

    # Load .env via config loader so API_HOST/API_PORT are available
    load_config(args.config)
    os.environ["DZ_ANPR_CONFIG"] = args.config

    host = args.host or os.environ.get("API_HOST", "0.0.0.0")
    port = args.port or int(os.environ.get("API_PORT", "8001"))

    import uvicorn

    print(f"[DZ-Parking-ANPR] Starting Guard Dashboard at http://127.0.0.1:{port}/")
    uvicorn.run("api.app:app", host=host, port=port, reload=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
