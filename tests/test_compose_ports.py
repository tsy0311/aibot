"""
Checks that docker-compose publishes ports on localhost by default
"""

from pathlib import Path

import yaml

COMPOSE_FILE = Path(__file__).parent.parent / "docker-compose.yml"


def test_published_ports_default_to_localhost():
    """Every published port uses the INFRA_BIND_HOST override, defaulting to 127.0.0.1"""
    services = yaml.safe_load(COMPOSE_FILE.read_text())["services"]
    ports = {name: s["ports"] for name, s in services.items() if "ports" in s}

    assert ports == {
        "influxdb": ["${INFRA_BIND_HOST:-127.0.0.1}:8086:8086"],
        "redis": ["${INFRA_BIND_HOST:-127.0.0.1}:6379:6379"],
        "grafana": ["${INFRA_BIND_HOST:-127.0.0.1}:3000:3000"],
    }
