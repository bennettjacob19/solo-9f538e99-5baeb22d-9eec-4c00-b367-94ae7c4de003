"""暂停协调：写检查点前让各 rank 在一致的位置停稳。

语义：
- 各 rank 已发起 issued 次调用（含未完成的），这些调用都必须收尾才能停稳。
- 一致停稳（闭包）：凡有成员须执行某次集合调用，全组都须完成同一次调用；
  为此须先完成的跨组调用也连带纳入。目标取满足闭包的最小值（最小不动点）。
- 目标 = 各 rank 停稳时已完成的调用总数（停在清单下标 target 之前），
  且不得越过该 rank 的 max_total。
- 必需调用无法完成（成员漏调 / 参数不符 / 跨组互等）或某 rank 须越过上限时，
  整批不给暂停目标，并指出阻碍的 rank、组和调用位置。
- 单进程内同时只协调一个进行中的批次；各 rank 凭批次号报告停稳位置，
  同批每个 rank 恰好停在各自目标才可写检查点；有人越过目标即作废本批，
  重新申请后旧报告不计。
"""
from __future__ import annotations

import threading
from collections import defaultdict

from fastapi import HTTPException

from .checker import run_precheck
from .models import Call, PauseRequest, PrecheckRequest, RankTrace, ReportRequest


def compute_pause_plan(req: PauseRequest) -> dict:
    """计算各 rank 的最小暂停目标；不可行时给出阻碍清单（纯函数，无副作用）。"""
    groups: dict[str, list[int]] = {g.group_id: list(g.ranks) for g in req.groups}
    traces: dict[int, list[Call]] = {rt.rank: list(rt.calls) for rt in req.ranks}
    issued = {rt.rank: rt.issued for rt in req.ranks}
    max_total = {rt.rank: rt.max_total for rt in req.ranks}
    all_ranks = sorted(set(traces) | {r for members in groups.values() for r in members})
    for r in all_ranks:
        traces.setdefault(r, [])  # 未提交清单的组成员：空清单、0 已发起、上限 0
        issued.setdefault(r, 0)
        max_total.setdefault(r, 0)

    # pos_in_group[r][g]：rank r 对组 g 的各次调用在清单中的位置（按序）
    pos_in_group: dict[int, dict[str, list[int]]] = {}
    ordinal: dict[int, list[int]] = {}
    for r, calls in traces.items():
        counter: dict[str, int] = defaultdict(int)
        pos_in_group[r] = defaultdict(list)
        ordinal[r] = []
        for i, c in enumerate(calls):
            ordinal[r].append(counter[c.group_id])
            pos_in_group[r][c.group_id].append(i)
            counter[c.group_id] += 1

    # ---------- 1. 最小闭包：从已发起数出发，按“全组完成同一次调用”反复推进 ----------
    target = {r: issued[r] for r in all_ranks}
    blockers: list[dict] = []
    seen_missing: set[tuple[int, str, int]] = set()
    changed = True
    while changed:
        changed = False
        for r in all_ranks:
            for p in range(target[r]):
                c = traces[r][p]
                g, k = c.group_id, ordinal[r][p]
                for m in groups[g]:
                    lst = pos_in_group[m].get(g, [])
                    if k >= len(lst):
                        # 成员清单里根本没有这次调用 => 永远无法会合
                        key = (m, g, k)
                        if key not in seen_missing:
                            seen_missing.add(key)
                            blockers.append({
                                "reason": "missing_member_call",
                                "ranks": [m],
                                "group_id": g,
                                "group_call_index": k,
                                "positions": {},
                                "detail": {
                                    "required_by": {"rank": r, "position": p},
                                    "submitted_calls_to_group": len(lst),
                                },
                            })
                        continue
                    if target[m] < lst[k] + 1:
                        target[m] = lst[k] + 1
                        changed = True
    if blockers:
        return _rejected(all_ranks, blockers)

    # ---------- 2. 上限：目标不得越过 max_total ----------
    for r in all_ranks:
        if target[r] > max_total[r]:
            p = max_total[r]  # 第一个越过上限的调用（target <= 清单长度，故存在）
            c = traces[r][p]
            blockers.append({
                "reason": "limit_exceeded",
                "ranks": [r],
                "group_id": c.group_id,
                "group_call_index": ordinal[r][p],
                "positions": {str(r): p},
                "detail": {
                    "issued": issued[r],
                    "required_total": target[r],
                    "max_total": max_total[r],
                },
            })
    if blockers:
        return _rejected(all_ranks, blockers)

    # ---------- 3. 可完成性：截断到目标后模拟执行（闭包保证不会缺成员） ----------
    sim = run_precheck(PrecheckRequest(
        groups=req.groups,
        ranks=[RankTrace(rank=r, calls=traces[r][: target[r]]) for r in all_ranks],
    ))
    if not sim["ok"]:
        for pm in sim["issues"]["param_mismatch"]:
            blockers.append({
                "reason": "param_mismatch",
                "ranks": pm["ranks"],
                "group_id": pm["group_id"],
                "group_call_index": pm["group_call_index"],
                "positions": pm["positions"],
                "detail": {"mismatched_fields": pm["mismatched_fields"]},
            })
        for cyc in sim["issues"]["deadlock_cycles"]:
            blockers.append({
                "reason": "deadlock_cycle",
                "ranks": cyc["ranks_in_cycle"],
                "group_id": None,
                "group_call_index": None,
                "positions": {str(s["rank"]): s["position"] for s in cyc["cycle"]},
                "detail": {"cycle": cyc["cycle"]},
            })
        return _rejected(all_ranks, blockers)

    targets = [
        {
            "rank": r,
            "issued": issued[r],
            "target": target[r],
            "additional": target[r] - issued[r],
            "max_total": max_total[r],
        }
        for r in all_ranks
    ]
    return {
        "ok": True,
        "batch_id": None,  # 由协调器建立批次后回填
        "status": "awaiting_reports",
        "targets": targets,
        "blockers": [],
        "execution_plan": sim["completed_calls"],
        "summary": {
            "ranks": len(all_ranks),
            "rendezvous_to_complete": len(sim["completed_calls"]),
            "issued_total": sum(issued.values()),
            "target_total": sum(target.values()),
        },
    }


def _rejected(all_ranks: list[int], blockers: list[dict]) -> dict:
    """整批不给暂停目标。"""
    return {
        "ok": False,
        "batch_id": None,
        "status": "rejected",
        "targets": [],
        "blockers": blockers,
        "execution_plan": [],
        "summary": {"ranks": len(all_ranks), "blockers": len(blockers)},
    }


class PauseCoordinator:
    """批次状态机：单进程内同时只协调一个进行中的批次。"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._next_id = 1
        self._batches: dict[int, dict] = {}
        self._active_id: int | None = None

    def reset(self) -> None:
        """清空全部批次（供测试/演示复位用）。"""
        with self._lock:
            self._next_id = 1
            self._batches.clear()
            self._active_id = None

    # ---------- 申请暂停 ----------
    def request(self, req: PauseRequest) -> dict:
        with self._lock:
            if self._active_id is not None:
                raise HTTPException(
                    409,
                    f"批次 {self._active_id} 仍在协调中：单进程同时只协调一个进行中的批次",
                )
            plan = compute_pause_plan(req)
            if not plan["ok"]:
                return plan  # 整批被拒，不占用批次
            batch_id = self._next_id
            self._next_id += 1
            self._batches[batch_id] = {
                "batch_id": batch_id,
                "status": "awaiting_reports",
                "targets": {t["rank"]: t["target"] for t in plan["targets"]},
                "target_view": plan["targets"],
                "reports": {},
                "invalidated_by": None,
            }
            self._active_id = batch_id
            plan["batch_id"] = batch_id
            return plan

    # ---------- rank 回报停稳位置 ----------
    def report(self, req: ReportRequest) -> dict:
        with self._lock:
            batch = self._batches.get(req.batch_id)
            if batch is None:
                raise HTTPException(404, f"批次 {req.batch_id} 不存在")
            if batch["status"] == "invalidated":
                raise HTTPException(
                    409, f"批次 {req.batch_id} 已作废，旧报告不计；请重新申请暂停"
                )
            if batch["status"] == "ready":
                raise HTTPException(
                    409, f"批次 {req.batch_id} 已可写检查点，不再接受报告"
                )
            if req.rank not in batch["targets"]:
                raise HTTPException(400, f"rank {req.rank} 不在批次 {req.batch_id} 内")
            tgt = batch["targets"][req.rank]
            if req.position > tgt:
                # 有人越过目标 => 作废本批，重新申请后旧报告不计
                batch["status"] = "invalidated"
                batch["invalidated_by"] = {
                    "rank": req.rank,
                    "position": req.position,
                    "target": tgt,
                }
                self._active_id = None
                return self._report_view(batch, accepted=False)
            if req.position < tgt:
                raise HTTPException(
                    409,
                    f"rank {req.rank} 报告位置 {req.position} 未达目标 {tgt}，报告无效",
                )
            batch["reports"][req.rank] = req.position
            if len(batch["reports"]) == len(batch["targets"]):
                batch["status"] = "ready"  # 同批每个 rank 恰好停在各自目标
                self._active_id = None
            return self._report_view(batch, accepted=True)

    # ---------- 状态查询 ----------
    def status(self) -> dict:
        with self._lock:
            batch = None
            if self._active_id is not None:
                batch = self._batches[self._active_id]
            elif self._batches:
                batch = self._batches[max(self._batches)]
            if batch is None:
                return {"active": False, "batch": None}
            return {
                "active": batch["status"] == "awaiting_reports",
                "batch": self._batch_view(batch),
            }

    @staticmethod
    def _report_view(batch: dict, accepted: bool) -> dict:
        view = PauseCoordinator._batch_view(batch)
        return {
            "batch_id": view["batch_id"],
            "accepted": accepted,
            "status": view["status"],
            "checkpoint_ready": view["checkpoint_ready"],
            "reports": view["reports"],
            "pending_ranks": view["pending_ranks"],
            "invalidated_by": view["invalidated_by"],
        }

    @staticmethod
    def _batch_view(batch: dict) -> dict:
        return {
            "batch_id": batch["batch_id"],
            "status": batch["status"],
            "targets": batch["target_view"],
            "reports": {str(r): p for r, p in sorted(batch["reports"].items())},
            "pending_ranks": [
                r for r in sorted(batch["targets"]) if r not in batch["reports"]
            ],
            "checkpoint_ready": batch["status"] == "ready",
            "invalidated_by": batch["invalidated_by"],
        }
