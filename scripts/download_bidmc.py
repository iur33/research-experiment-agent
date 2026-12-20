"""PhysioNet BIDMC CSV 数据集（v1.0.0）下载与 SHA256 校验脚本。

仅下载 `bidmc_csv/` 下的 159 个 CSV/元数据文件（53 条记录 × {Signals.csv, Numerics.csv, Fix.txt}）
到 `data/raw/bidmc/`，并逐个核对官方 `SHA256SUMS.txt`；已通过校验的文件自动跳过。

用法：
    python scripts/download_bidmc.py
    python scripts/download_bidmc.py --workers 6
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from exp_agent.config import load_config

BASE_URL = "https://physionet.org/files/bidmc/1.0.0"
USER_AGENT = "research-experiment-agent/0.1"


def sha256_file(path: Path) -> str:
    """分块计算文件 SHA256 哈希值。"""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_manifest(dest_dir: Path, timeout: int = 30) -> list[tuple[str, str]]:
    """拉取官方 `SHA256SUMS.txt`，筛选出 `bidmc_csv/` 下需要下载的条目。"""
    manifest_path = dest_dir / "SHA256SUMS.txt"
    url = f"{BASE_URL}/SHA256SUMS.txt"
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw_text = resp.read().decode("utf-8")
    manifest_path.write_text(raw_text, encoding="utf-8", newline="\n")

    entries: list[tuple[str, str]] = []
    for line in raw_text.splitlines():
        parts = line.strip().split()
        if len(parts) != 2:
            continue
        expected_hash, rel_path = parts
        if rel_path.startswith("bidmc_csv/") and rel_path.endswith(
            ("_Signals.csv", "_Numerics.csv", "_Fix.txt")
        ):
            entries.append((expected_hash, rel_path))
    entries.sort(key=lambda item: item[1])
    return entries


def download_one(
    expected_hash: str,
    rel_path: str,
    dest_dir: Path,
    retries: int = 3,
    timeout: int = 60,
) -> tuple[str, str]:
    """原子下载单个文件并校验 SHA256（先写 `.part` 临时文件，校验通过再改名）。"""
    filename = Path(rel_path).name
    target = dest_dir / filename
    if target.exists() and sha256_file(target) == expected_hash:
        return filename, "skipped"

    url = f"{BASE_URL}/{rel_path}"
    tmp_path = dest_dir / f"{filename}.part"

    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as resp, tmp_path.open("wb") as out:
                while True:
                    chunk = resp.read(256 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)
            actual = sha256_file(tmp_path)
            if actual != expected_hash:
                raise ValueError(f"{filename} SHA256 校验不匹配：{actual} != {expected_hash}")
            tmp_path.replace(target)
            return filename, "downloaded"
        except Exception as exc:  # noqa: BLE001 - 网络抖动或校验异常时重试
            last_err = exc
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            if attempt < retries:
                time.sleep(1.5 * attempt)

    raise RuntimeError(f"下载 {filename} 连续重试 {retries} 次失败：{last_err}")


def main() -> int:
    parser = argparse.ArgumentParser(description="从 PhysioNet 下载并校验 BIDMC CSV 数据集。")
    parser.add_argument("--workers", type=int, default=6, help="并发下载线程数。")
    parser.add_argument("--retries", type=int, default=3, help="单文件最大重试次数。")
    args = parser.parse_args()

    cfg = load_config()
    dest_dir = cfg.data_raw_dir
    dest_dir.mkdir(parents=True, exist_ok=True)

    print(f"目标下载目录：{dest_dir}")
    entries = fetch_manifest(dest_dir)
    print(f"待核对文件数（bidmc_csv）：{len(entries)}")
    if not entries:
        print("错误：SHA256SUMS.txt 中未找到 bidmc_csv 条目")
        return 1

    downloaded = 0
    skipped = 0
    failed = 0
    t0 = time.time()

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(download_one, h, rel, dest_dir, args.retries): rel
            for h, rel in entries
        }
        for done_count, fut in enumerate(as_completed(futures), start=1):
            rel = futures[fut]
            try:
                _, status = fut.result()
                if status == "downloaded":
                    downloaded += 1
                else:
                    skipped += 1
                if done_count % 25 == 0 or done_count == len(entries):
                    elapsed = time.time() - t0
                    print(
                        f"  进度：{done_count}/{len(entries)} "
                        f"（新下载={downloaded}，已校验跳过={skipped}，耗时={elapsed:.1f}s）",
                        flush=True,
                    )
            except Exception as exc:  # noqa: BLE001 - 汇总记录单个文件失败信息
                failed += 1
                print(f"  失败 [{rel}]：{exc}", flush=True)

    total_bytes = sum(p.stat().st_size for p in dest_dir.glob("bidmc_*") if p.is_file())
    print(
        f"下载任务结束（耗时 {time.time() - t0:.1f}s）| 新下载={downloaded} 跳过={skipped} "
        f"失败={failed} | 总大小={total_bytes / (1024 * 1024):.1f} MB"
    )
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
