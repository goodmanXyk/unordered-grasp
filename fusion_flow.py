"""Single/All scheduling for one Fusion start request.

调度 Single 与 All 抓取流程。
"""


class MissedGraspError(RuntimeError):
    """The robot returned to photo pose and reopened after an empty grasp."""


def run_cycles(mode, plan_once, grasp_one, should_stop, report,
               max_cycles=20, max_misses=3):
    if mode not in ('Single', 'All'):
        raise ValueError('未知识别模式')
    completed = 0
    misses = 0
    plan = plan_once(mode)
    for cycle_index in range(max_cycles):
        if should_stop():
            break
        eligible = [item for item in plan['items'] if item['can_execute']]
        if not eligible:
            report('没有可执行的 Fusion PASS + IK 候选，任务结束')
            break
        stacked = mode == 'All' and any(item.get('occluded_by') for item in eligible)
        # Once an upper object is removed, the lower object's former mask and
        # point cloud are stale. Rephotograph that layer before using its pose.
        batch = ([item for item in eligible if not item.get('occluded_by')]
                 if stacked else eligible if mode == 'All' else eligible[:1])
        if not batch:
            report('堆叠物体没有可先抓取的上层候选，任务结束')
            break
        missed = False
        for item in batch:
            if should_stop():
                break
            try:
                grasp_one(plan['task_id'], item['instance_id'], mode)
            except MissedGraspError:
                misses += 1
                report(f"{item['instance_id']} 漏抓（{misses}/{max_misses}），回拍照位重新识别")
                if misses >= max_misses:
                    raise RuntimeError(f'本任务累计 {max_misses} 次漏抓，停止自动重试并等待检查')
                missed = True
                break
            completed += 1
        if should_stop():
            break
        if mode == 'All' and not missed and not stacked:
            break
        if cycle_index + 1 == max_cycles:
            break
        # Single 每件重识别；All 仅在漏抓或移除上层堆叠物体后重新识别。
        plan = plan_once(mode)
    else:
        report(f'达到单次任务最多 {max_cycles} 件，任务结束')
    return completed
