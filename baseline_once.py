"""Run exactly one original v1.0 grasp cycle after on-site authorization.

This launcher does not modify or replace v1.0's perception or motion code.
It must only be used after the Fusion service has released the D435 camera.

仅在显式请求时运行独立 v1 基线单轮。
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import socket
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DEFAULT_V1_ROOT = Path(r'D:\qyyz_xyk\disgrasp\UnorderPick-main - v1.0')


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def port_open(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as connection:
        connection.settimeout(1.0)
        return connection.connect_ex((host, port)) == 0


def main() -> None:
    parser = argparse.ArgumentParser(description='独立 v1.0 单轮 Baseline 抓放')
    parser.add_argument('--v1-root', type=Path, default=DEFAULT_V1_ROOT)
    parser.add_argument('--execute', action='store_true', help='现场确认后才允许导入并运行 v1.0')
    args = parser.parse_args()
    v1_root = args.v1_root.resolve()
    run_source = v1_root / 'Run.py'
    detect_source = v1_root / 'detect.py'
    if not run_source.is_file() or not detect_source.is_file():
        parser.error(f'找不到 v1.0 的 Run.py / detect.py：{v1_root}')
    if not args.execute:
        print('仅检查文件；未连接机器人，也未调用抓取。')
        print(json.dumps({'v1_root': str(v1_root),
                          'run_py_sha256': sha256(run_source),
                          'detect_py_sha256': sha256(detect_source)},
                         ensure_ascii=False, indent=2))
        return
    if port_open('127.0.0.1', 1234):
        raise RuntimeError('Fusion 1234 仍在运行；先确认空闲并释放相机')
    if not port_open('192.168.2.128', 1233):
        raise RuntimeError('v1.0 的 1233 服务未就绪；不会连接机器人')

    run_id = uuid.uuid4().hex
    record = {'run_id': run_id, 'system': 'v1.0 Baseline',
              'v1_root': str(v1_root), 'run_py_sha256': sha256(run_source),
              'detect_py_sha256': sha256(detect_source),
              'requested_at_utc': utc_now(), 'outcome': 'RUNNING',
              'visual_confirmation': 'PENDING'}
    record_dir = ROOT / 'baseline_runs'
    record_dir.mkdir(exist_ok=True)
    record_path = record_dir / f'{run_id}.json'
    v1_run = None
    try:
        os.chdir(v1_root)
        sys.path.insert(0, str(v1_root))
        spec = importlib.util.spec_from_file_location('v1_baseline_run', run_source)
        if spec is None or spec.loader is None:
            raise RuntimeError('无法加载 v1.0 Run.py')
        v1_run = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(v1_run)  # v1.0 原代码在导入时连接并启动机器人。
        if not v1_run.is_connected:
            raise ConnectionError('v1.0 未成功连接机械臂')
        record['cycle_started_at_utc'] = utc_now()
        record['software_success'] = bool(v1_run.execute_grasp())
        record['outcome'] = 'SOFTWARE_COMPLETED' if record['software_success'] else 'SOFTWARE_FAILED'
    except Exception as exc:
        record.update(outcome='ERROR', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        record['cycle_completed_at_utc'] = utc_now()
        if v1_run is not None:
            try:
                v1_run.disconnect_robot()  # 与 v1.0 原入口的 finally 行为一致。
            except Exception as exc:
                record['disconnect_error'] = f'{type(exc).__name__}: {exc}'
        record['recorded_at_utc'] = utc_now()
        record_path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding='utf-8')
        print(f'单轮 Baseline 记录：{record_path}', flush=True)


if __name__ == '__main__':
    main()
