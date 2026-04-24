import argparse

import uvicorn

from app.config import settings


def main():
    parser = argparse.ArgumentParser(description="Run xf-maas-proxy server")
    parser.add_argument("--reload", action="store_true", default=False, help="Enable auto-reload")
    args = parser.parse_args()

    uvicorn.run(
        "app.main:app",
        host=settings.server.host,
        port=settings.server.port,
        log_level=settings.server.log_level,
        reload=args.reload,
    )


if __name__ == "__main__":
    main()
