import argparse
import logging
from pathlib import Path

import uvicorn

from app.config import settings


def main():
    parser = argparse.ArgumentParser(description="Run xf-maas-proxy server")
    parser.add_argument("--reload", action="store_true", default=False, help="Enable auto-reload")
    args = parser.parse_args()

    # Sync application loggers with config.yaml log_level
    level = logging.getLevelName(settings.server.log_level.upper())
    if isinstance(level, int):
        logging.basicConfig(level=level)

    # Use absolute paths for reload_excludes to work around a uvicorn bug
    # where relative exclude_dirs fail to match absolute paths from watchfiles.
    reload_excludes = [
        str(Path(p).resolve()) for p in (".git", ".claude")
    ]

    uvicorn.run(
        "app.main:app",
        host=settings.server.host,
        port=settings.server.port,
        log_level=settings.server.log_level,
        reload=args.reload,
        reload_excludes=reload_excludes,
    )


if __name__ == "__main__":
    main()
