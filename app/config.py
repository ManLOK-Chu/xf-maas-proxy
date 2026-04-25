from pathlib import Path
from typing import Dict, Optional

import yaml
from pydantic import BaseModel


class MaasConfig(BaseModel):
    api_base: str
    default_model: str
    lora_id: str = "0"


class AnthropicConfig(BaseModel):
    api_base: str = ""
    api_key: str = ""


class ServerConfig(BaseModel):
    host: str = "0.0.0.0"
    port: int = 8000
    log_level: str = "info"


class Settings(BaseModel):
    maas: MaasConfig
    anthropic: Optional[AnthropicConfig] = None
    models: Dict[str, str]
    server: ServerConfig = ServerConfig()


def load_config(config_path: str = "config.yaml") -> Settings:
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    return Settings(**data)


# Singleton instance, loaded on import
settings = load_config()
