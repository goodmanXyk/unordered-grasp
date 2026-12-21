"""Operator labels for grasp learning, kept separate from immutable executions.

保存操作者确认的抓取结果。
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path


LABELS = {'SUCCESS', 'FAILURE', 'UNCERTAIN'}


def feedback_path(root: Path, task_id: str, instance_id: str) -> Path:
    if not re.fullmatch(r'[0-9a-f]{32}', task_id) or not re.fullmatch(r'I[1-9][0-9]*', instance_id):
        raise ValueError('无效任务或实例 ID')
    return Path(root) / 'tasks' / task_id / 'execution' / f'feedback_{instance_id}.json'


def save_feedback(root: Path, task_id: str, instance_id: str, label: str) -> dict:
    if label not in LABELS:
        raise ValueError('反馈只能是 SUCCESS、FAILURE 或 UNCERTAIN')
    path = feedback_path(root, task_id, instance_id)
    execution = path.parent / f'fusion_cycle_{instance_id}.json'
    if not execution.is_file():
        raise FileNotFoundError('该实例没有抓取执行记录')
    result = {'task_id': task_id, 'instance_id': instance_id, 'label': label,
              'label_source': 'operator',
              'labeled_at_utc': datetime.now(timezone.utc).isoformat()}
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    temp.replace(path)
    return result


def read_feedback(root: Path, task_id: str, instance_id: str) -> dict | None:
    path = feedback_path(root, task_id, instance_id)
    return json.loads(path.read_text(encoding='utf-8')) if path.is_file() else None
