"""项目路径与运行期配置集中管理模块。

设计说明：
- 所有目录路径均相对于 `PROJECT_ROOT` 解析，避免随终端当前工作目录（CWD）变化而跑偏。
- 自动加载项目根目录 `.env`（若存在），但绝不在日志或摘要中暴露原始 API Key。
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - 依赖尚未安装时的兼容兜底
    load_dotenv = None


PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class ProjectConfig:
    """不可变的项目路径、LLM 接口与默认预算配置快照。"""

    project_root: Path
    data_raw_dir: Path
    data_splits_dir: Path
    runs_dir: Path
    db_path: Path
    exports_dir: Path
    experiments_dir: Path
    sandbox_artifacts_dir: Path

    llm_api_key: str | None
    llm_base_url: str
    llm_model_id: str
    llm_timeout: int

    max_experiments_per_session: int
    max_agent_steps: int

    def ensure_runtime_dirs(self) -> None:
        """若本地原始数据或运行产物目录不存在则自动创建。"""
        for directory in (
            self.data_raw_dir,
            self.data_splits_dir,
            self.runs_dir,
            self.exports_dir,
            self.experiments_dir,
            self.sandbox_artifacts_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)

    def safe_summary(self) -> dict[str, Any]:
        """返回可安全打印/落盘的脱敏配置摘要（不输出真实 API Key）。"""
        return {
            "project_root": str(self.project_root),
            "data_raw_dir": str(self.data_raw_dir),
            "data_splits_dir": str(self.data_splits_dir),
            "runs_dir": str(self.runs_dir),
            "db_path": str(self.db_path),
            "llm_base_url": self.llm_base_url,
            "llm_model_id": self.llm_model_id,
            "llm_timeout": self.llm_timeout,
            "llm_api_key_configured": bool(
                self.llm_api_key and self.llm_api_key != "your_api_key_here"
            ),
            "max_experiments_per_session": self.max_experiments_per_session,
            "max_agent_steps": self.max_agent_steps,
        }


def load_config(project_root: Path | None = None, load_env_file: bool = True) -> ProjectConfig:
    """从环境变量（及可选的 `<root>/.env`）加载项目配置。"""
    root = (project_root or PROJECT_ROOT).resolve()
    env_path = root / ".env"
    if load_env_file and load_dotenv is not None and env_path.exists():
        load_dotenv(dotenv_path=env_path, override=False)

    data_dir = root / "data"
    runs_dir = root / "runs"

    return ProjectConfig(
        project_root=root,
        data_raw_dir=data_dir / "raw" / "bidmc",
        data_splits_dir=data_dir / "splits",
        runs_dir=runs_dir,
        db_path=runs_dir / "runtime.db",
        exports_dir=runs_dir / "exports",
        experiments_dir=runs_dir / "experiments",
        sandbox_artifacts_dir=runs_dir / "sandbox_artifacts",
        llm_api_key=os.getenv("LLM_API_KEY"),
        llm_base_url=os.getenv("LLM_BASE_URL", "https://api.deepseek.com"),
        llm_model_id=os.getenv("LLM_MODEL_ID", "deepseek-chat"),
        llm_timeout=int(os.getenv("LLM_TIMEOUT", "60")),
        max_experiments_per_session=int(os.getenv("MAX_EXPERIMENTS_PER_SESSION", "5")),
        max_agent_steps=int(os.getenv("MAX_AGENT_STEPS", "20")),
    )
