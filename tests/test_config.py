"""S0 配置加载与 API Key 脱敏防泄露单元测试。"""

from pathlib import Path

from exp_agent.config import load_config


def test_load_config_resolves_paths_under_root(tmp_path: Path, monkeypatch) -> None:
    """验证所有数据与运行目录均严格解析在 project_root 之下。"""
    monkeypatch.setenv("LLM_API_KEY", "sk-test-secret-value-12345")
    monkeypatch.setenv("LLM_MODEL_ID", "deepseek-chat")

    cfg = load_config(project_root=tmp_path, load_env_file=False)
    cfg.ensure_runtime_dirs()

    assert cfg.project_root == tmp_path.resolve()
    assert cfg.db_path == tmp_path.resolve() / "runs" / "runtime.db"
    assert cfg.data_raw_dir.is_dir()
    assert cfg.experiments_dir.is_dir()
    assert cfg.sandbox_artifacts_dir.is_dir()


def test_safe_summary_never_leaks_api_key(tmp_path: Path, monkeypatch) -> None:
    """验证 safe_summary() 只返回是否已配置布尔值，绝不包含明文密钥。"""
    secret = "dummy-test-value"
    monkeypatch.setenv("LLM_API_KEY", secret)

    cfg = load_config(project_root=tmp_path, load_env_file=False)
    summary = cfg.safe_summary()

    assert summary["llm_api_key_configured"] is True
    assert secret not in str(summary)
