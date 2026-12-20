"""真实容器需显式启用，避免在无 Docker 的训练节点伪报通过。"""

import os

import pytest

from eval.sandbox_check import check
from exp_agent.runtime.runner_docker import DockerSandboxRunner


def test_docker_missing_fails_closed(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(FileNotFoundError):
        DockerSandboxRunner(tmp_path).run("print('ok')", {})


@pytest.mark.skipif(os.getenv("REA_DOCKER") != "1", reason="需独立 Docker 主机")
def test_container(tmp_path):
    assert check(tmp_path)["timeout"] == "TimeoutExpired"
