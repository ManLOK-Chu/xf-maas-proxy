import os
import tempfile
import pytest
from app.config import Settings, load_config


class TestLoadConfig:
    def test_load_config_from_yaml(self):
        yaml_content = """
maas:
  api_base: "https://example.com/v2"
  default_model: "test-model"
  lora_id: "1"

models:
  gpt-4o: "test-model"
  gpt-3.5-turbo: "another-model"

server:
  host: "127.0.0.1"
  port: 9000
  log_level: "debug"
"""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            f.write(yaml_content)
            temp_path = f.name

        try:
            settings = load_config(temp_path)
            assert settings.maas.api_base == "https://example.com/v2"
            assert settings.maas.default_model == "test-model"
            assert settings.maas.lora_id == "1"
            assert settings.models["gpt-4o"] == "test-model"
            assert settings.models["gpt-3.5-turbo"] == "another-model"
            assert settings.server.host == "127.0.0.1"
            assert settings.server.port == 9000
            assert settings.server.log_level == "debug"
        finally:
            os.unlink(temp_path)

    def test_default_config_path(self):
        # Should load from default "config.yaml" in current directory
        settings = load_config("config.yaml")
        assert (
            settings.maas.api_base
            == "https://maas-coding-api.cn-huabei-1.xf-yun.com/v2"
        )
        assert "glm-5" in settings.models
