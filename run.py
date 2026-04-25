import argparse
import logging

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

    # Restrict reload to the app/ directory only.
    # Uvicorn's default reload_dirs is Path.cwd(), which includes .git and
    # other directories. Its reload_dirs_excludes logic only removes dirs that
    # are *parents* of the watched dir, not subdirs — so .git is never excluded.
    # Limiting reload_dirs to app/ prevents watchfiles from watching .git at all.
    uvicorn.run(
        "app.main:app",
        host=settings.server.host,
        port=settings.server.port,
        log_level=settings.server.log_level,
        reload=args.reload,
        reload_dirs=["app"],
    )


if __name__ == "__main__":
    main()
