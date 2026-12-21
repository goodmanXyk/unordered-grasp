"""Remove old files directly inside the Fusion service's logs directory.

定期清理过期运行日志。
"""

from __future__ import annotations

import os
import stat
import time
from pathlib import Path


RETENTION_DAYS = 7
CLEANUP_INTERVAL_SECONDS = 24 * 60 * 60


def prune_logs(log_dir: Path, *, now: float | None = None,
               retention_days: int = RETENTION_DAYS) -> tuple[list[str], list[str]]:
    if retention_days < 1:
        raise ValueError('日志保留天数必须至少为 1')
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    cutoff = (time.time() if now is None else now) - retention_days * 86400
    removed, errors = [], []
    with os.scandir(log_dir) as entries:
        for entry in entries:
            try:
                info = entry.stat(follow_symlinks=False)
                if (entry.name == '.gitkeep' or not stat.S_ISREG(info.st_mode)
                        or info.st_mtime >= cutoff):
                    continue
                Path(entry.path).unlink()
                removed.append(entry.name)
            except OSError as exc:
                # Windows refuses deletion while stdout/stderr is still open.
                errors.append(f'{entry.name}: {exc}')
    return removed, errors


def cleanup_forever(log_dir: Path) -> None:
    while True:
        try:
            removed, errors = prune_logs(log_dir)
            if removed:
                print(f'[日志清理] 删除 {len(removed)} 个超过 {RETENTION_DAYS} 天的文件: {", ".join(removed)}', flush=True)
            for error in errors:
                print(f'[日志清理] 暂时无法删除 {error}', flush=True)
        except OSError as exc:
            print(f'[日志清理] 本轮失败: {exc}', flush=True)
        time.sleep(CLEANUP_INTERVAL_SECONDS)
