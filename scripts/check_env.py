"""项目环境自检 CLI。

用法：
    python scripts/check_env.py
    python scripts/check_env.py --check-llm
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from exp_agent.config import load_config

REQUIRED_S0_DIRS = [
    "docs",
    "worker",
    "exp_agent/harness",
    "exp_agent/runtime",
    "exp_agent/api",
    "sandbox",
    "eval/reports",
    "tests",
    "data/raw/bidmc",
    "data/splits",
    "runs/exports",
    "runs/experiments",
    "runs/sandbox_artifacts",
]

PACKAGES_TO_CHECK = [
    ("openai", "S2"),
    ("pydantic", "S2"),
    ("dotenv", "S0"),
    ("numpy", "S1"),
    ("pandas", "S1"),
    ("torch", "S1"),
    ("psutil", "S3"),
    ("pytest", "S0"),
    ("docker", "S4"),
    ("optuna", "S5"),
    ("fastapi", "S6"),
]


def check_packages() -> None:
    """检查各阶段所需 Python 依赖包及 PyTorch CUDA 可用状态。"""
    print("\n[依赖包检查]")
    for mod_name, stage in PACKAGES_TO_CHECK:
        spec = importlib.util.find_spec(mod_name)
        if spec is None:
            print(f"  - {mod_name:<10} 未安装     (计划在 {stage} 使用)")
            continue
        mod = importlib.import_module(mod_name)
        version = getattr(mod, "__version__", "已安装")
        extra = ""
        if mod_name == "torch":
            cuda_ok = bool(mod.cuda.is_available())
            gpu_name = mod.cuda.get_device_name(0) if cuda_ok else "仅 CPU"
            extra = f" | cuda={cuda_ok} ({gpu_name})"
        print(f"  - {mod_name:<10} {version:<12} ({stage}){extra}")


def check_llm_connectivity() -> int:
    """发送一条最小探测请求，验证 `.env` 中的 LLM 接口是否连通。"""
    cfg = load_config()
    summary = cfg.safe_summary()
    print("\n[LLM 接口连通测试]")
    if not summary["llm_api_key_configured"]:
        print("  失败：.env 中未配置有效 LLM_API_KEY（或仍为占位符）")
        return 1
    try:
        from openai import OpenAI
    except ImportError:
        print("  失败：尚未安装 openai 包")
        return 1

    client = OpenAI(
        api_key=cfg.llm_api_key,
        base_url=cfg.llm_base_url,
        timeout=cfg.llm_timeout,
    )
    try:
        resp = client.chat.completions.create(
            model=cfg.llm_model_id,
            messages=[{"role": "user", "content": "Reply with OK only."}],
            max_tokens=16,
            temperature=0,
        )
        text = (resp.choices[0].message.content or "").strip() if resp.choices else ""
        print(f"  成功：model={cfg.llm_model_id} 返回={text!r}")
        return 0
    except Exception as exc:  # noqa: BLE001 - CLI 连通探测统一兜底打印
        print(f"  失败：{type(exc).__name__}: {exc}")
        return 1


def main() -> int:
    parser = argparse.ArgumentParser(description="检查项目运行环境、目录结构与依赖状态。")
    parser.add_argument(
        "--check-llm",
        action="store_true",
        help="使用 .env 凭证发送一次最小请求验证 LLM 连通性。",
    )
    args = parser.parse_args()

    cfg = load_config()
    print("[Python 环境]")
    print(f"  解释器路径 : {sys.executable}")
    print(f"  版本号     : {sys.version.split()[0]}")

    print("\n[目录完整性]")
    missing_dirs = 0
    for rel in REQUIRED_S0_DIRS:
        exists = (cfg.project_root / rel).is_dir()
        status = "OK" if exists else "缺失"
        if not exists:
            missing_dirs += 1
        print(f"  - {rel:<26} {status}")

    print("\n[配置摘要（密钥已脱敏）]")
    for k, v in cfg.safe_summary().items():
        print(f"  - {k:<28} {v}")

    print("\n[系统工具]")
    print(f"  - git    : {shutil.which('git') or '未检测到'}")
    print(f"  - docker : {shutil.which('docker') or '未检测到（S4 沙箱阶段再安装即可）'}")

    check_packages()

    rc = 1 if missing_dirs else 0
    if args.check_llm:
        rc = max(rc, check_llm_connectivity())
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
