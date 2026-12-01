"""请求/响应模型。

预检范围：仅 SUM 语义的 all_reduce 与 broadcast 两种阻塞集合调用。
"""
from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator


# ---------------------------------------------------------------- 请求模型

class Call(BaseModel):
    """单个阻塞集合通信调用（在各 rank 的清单中按执行顺序排列）。"""

    group_id: str = Field(description="该调用所属的进程组")
    op: Literal["all_reduce", "broadcast"] = Field(
        description="集合原语；all_reduce 仅覆盖 SUM 语义"
    )
    dtype: str = Field(min_length=1, description="数据类型，如 float32 / float16 / int64")
    numel: int = Field(gt=0, description="元素个数")
    src: Optional[int] = Field(
        default=None,
        description="broadcast 的源 rank（须为组成员，且全组一致）；all_reduce 不得填写",
    )

    @model_validator(mode="after")
    def _check_src(self) -> "Call":
        if self.op == "broadcast" and self.src is None:
            raise ValueError("broadcast 必须填写 src")
        if self.op == "all_reduce" and self.src is not None:
            raise ValueError("all_reduce 不接受 src 字段")
        return self


class ProcessGroup(BaseModel):
    """一个进程组及其成员 rank。"""

    group_id: str = Field(description="进程组标识，请求内唯一")
    ranks: list[int] = Field(min_length=1, description="成员 rank 列表")

    @model_validator(mode="after")
    def _check_unique(self) -> "ProcessGroup":
        if len(set(self.ranks)) != len(self.ranks):
            raise ValueError("组成员 rank 重复")
        return self


class RankTrace(BaseModel):
    """单个 rank 按执行顺序排列的阻塞调用清单。"""

    rank: int
    calls: list[Call] = Field(default_factory=list, description="按执行顺序排列")


# ---- /docs 中可直接选用的请求样例 ----

NORMAL_INTERLEAVE = {
    "groups": [
        {"group_id": "G1", "ranks": [0, 1]},
        {"group_id": "G2", "ranks": [1, 2]},
    ],
    "ranks": [
        {"rank": 0, "calls": [
            {"group_id": "G1", "op": "all_reduce", "dtype": "float32", "numel": 1024},
        ]},
        {"rank": 1, "calls": [
            {"group_id": "G2", "op": "broadcast", "dtype": "float32", "numel": 512, "src": 1},
            {"group_id": "G1", "op": "all_reduce", "dtype": "float32", "numel": 1024},
        ]},
        {"rank": 2, "calls": [
            {"group_id": "G2", "op": "broadcast", "dtype": "float32", "numel": 512, "src": 1},
        ]},
    ],
}

PARAM_MISMATCH = {
    "groups": [{"group_id": "G1", "ranks": [0, 1]}],
    "ranks": [
        {"rank": 0, "calls": [
            {"group_id": "G1", "op": "all_reduce", "dtype": "float32", "numel": 1024},
        ]},
        {"rank": 1, "calls": [
            {"group_id": "G1", "op": "all_reduce", "dtype": "float32", "numel": 2048},
        ]},
    ],
}

MISSING_MEMBER = {
    "groups": [{"group_id": "G1", "ranks": [0, 1, 2]}],
    "ranks": [
        {"rank": 0, "calls": [
            {"group_id": "G1", "op": "all_reduce", "dtype": "float32", "numel": 1024},
        ]},
        {"rank": 1, "calls": [
            {"group_id": "G1", "op": "all_reduce", "dtype": "float32", "numel": 1024},
        ]},
        {"rank": 2, "calls": []},
    ],
}

CROSS_GROUP_DEADLOCK = {
    "groups": [
        {"group_id": "G1", "ranks": [0, 1]},
        {"group_id": "G2", "ranks": [1, 2]},
        {"group_id": "G3", "ranks": [0, 2]},
        {"group_id": "G4", "ranks": [3, 4]},
    ],
    "ranks": [
        {"rank": 0, "calls": [
            {"group_id": "G1", "op": "all_reduce", "dtype": "float32", "numel": 1024},
            {"group_id": "G3", "op": "broadcast", "dtype": "float32", "numel": 256, "src": 0},
        ]},
        {"rank": 1, "calls": [
            {"group_id": "G2", "op": "broadcast", "dtype": "float32", "numel": 512, "src": 1},
            {"group_id": "G1", "op": "all_reduce", "dtype": "float32", "numel": 1024},
        ]},
        {"rank": 2, "calls": [
            {"group_id": "G3", "op": "broadcast", "dtype": "float32", "numel": 256, "src": 0},
            {"group_id": "G2", "op": "broadcast", "dtype": "float32", "numel": 512, "src": 1},
        ]},
        {"rank": 3, "calls": [
            {"group_id": "G4", "op": "all_reduce", "dtype": "float16", "numel": 128},
        ]},
        {"rank": 4, "calls": [
            {"group_id": "G4", "op": "all_reduce", "dtype": "float16", "numel": 128},
        ]},
    ],
}


class PrecheckRequest(BaseModel):
    """预检请求：各进程组成员 + 各 rank 按执行顺序排列的阻塞调用清单。"""

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {"summary": "正常交错：两组交错，全部完成", "value": NORMAL_INTERLEAVE},
                {"summary": "参数不符：numel 不一致", "value": PARAM_MISMATCH},
                {"summary": "成员漏调：rank 2 未调用 G1", "value": MISSING_MEMBER},
                {"summary": "跨组互等：0→1→2→0 等待环，G4 照常完成", "value": CROSS_GROUP_DEADLOCK},
            ]
        }
    )

    groups: list[ProcessGroup] = Field(min_length=1, description="进程组及成员")
    ranks: list[RankTrace] = Field(
        default_factory=list,
        description="各 rank 的阻塞调用清单；未提交的组成员按空清单处理",
    )


# ---------------------------------------------------------------- 响应模型

class CompletedCall(BaseModel):
    """一次成功会合的调用。"""

    round: int = Field(description="第几轮完成的（同一轮内互不依赖）")
    group_id: str
    group_call_index: int = Field(description="组内第几次调用（按各成员对该组的调用次序配对，从 0 计）")
    op: str
    dtype: str
    numel: int
    src: Optional[int]
    ranks: list[int]
    positions: dict[str, int] = Field(description="各成员该次调用在各自清单中的位置（key 为 rank 的字符串形式）")


class ParamMismatchIssue(BaseModel):
    """参数不符：全员到齐但 op/dtype/numel/src 不一致。"""

    group_id: str
    group_call_index: int
    ranks: list[int]
    positions: dict[str, int]
    mismatched_fields: dict[str, dict[str, Any]] = Field(
        description="不一致的字段 -> {rank: 该 rank 提交的取值}"
    )


class ArrivedRank(BaseModel):
    rank: int
    position: int


class MissingRank(BaseModel):
    rank: int
    submitted_calls_to_group: int = Field(description="该 rank 对此组实际提交的调用次数")


class MissingMemberIssue(BaseModel):
    """成员漏调：有成员到齐等待，但某成员提交的清单里根本没有这次调用。"""

    group_id: str
    group_call_index: int
    arrived: list[ArrivedRank]
    missing_ranks: list[MissingRank]


class CycleStep(BaseModel):
    """等待环上的一步：rank 卡在某次调用上，等待下一个 rank。"""

    rank: int
    group_id: str
    position: int = Field(description="该调用在此 rank 清单中的位置")
    group_call_index: int
    op: str
    waits_for: int


class DeadlockCycle(BaseModel):
    """跨组互等：完整的等待环。"""

    ranks_in_cycle: list[int]
    cycle: list[CycleStep]


class StuckRank(BaseModel):
    """一个被卡住的 rank 及其当前调用。"""

    rank: int
    position: int
    group_id: str
    group_call_index: int
    reason: Literal["param_mismatch", "deadlock_cycle", "waiting_for_member", "missing_member_call"]
    waits_for: list[int] = Field(description="正在等待的 rank（对方被卡在更早的调用上）")
    missing_calls: list[int] = Field(description="清单中根本没有本次调用的成员 rank")


class Issues(BaseModel):
    param_mismatch: list[ParamMismatchIssue]
    missing_member_calls: list[MissingMemberIssue]
    deadlock_cycles: list[DeadlockCycle]


class PrecheckResponse(BaseModel):
    ok: bool = Field(description="全部调用都能完成时为 true")
    summary: dict[str, int]
    completed_calls: list[CompletedCall]
    issues: Issues
    stuck_ranks: list[StuckRank]


# ---------------------------------------------------------------- 暂停协调

class PauseRankTrace(RankTrace):
    """暂停协调中单个 rank 的调用清单与进度。"""

    issued: int = Field(
        ge=0,
        description="已发起的调用数（含未完成的）；这些调用都必须收尾，不得超过清单长度",
    )
    max_total: int = Field(
        ge=0,
        description="本次允许完成的调用总数上限：停稳位置（已完成调用总数）不得越过它",
    )

    @model_validator(mode="after")
    def _check_issued(self) -> "PauseRankTrace":
        if self.issued > len(self.calls):
            raise ValueError(
                f"issued={self.issued} 超过清单长度 {len(self.calls)}"
            )
        return self


# ---- /docs 中可直接选用的暂停申请样例 ----

PAUSE_CROSS_GROUP = {
    "groups": [
        {"group_id": "G1", "ranks": [0, 1]},
        {"group_id": "G2", "ranks": [1, 2]},
    ],
    "ranks": [
        {"rank": 0, "issued": 1, "max_total": 8, "calls": [
            {"group_id": "G1", "op": "all_reduce", "dtype": "float32", "numel": 1024},
        ]},
        {"rank": 1, "issued": 0, "max_total": 8, "calls": [
            {"group_id": "G2", "op": "broadcast", "dtype": "float32", "numel": 512, "src": 1},
            {"group_id": "G1", "op": "all_reduce", "dtype": "float32", "numel": 1024},
        ]},
        {"rank": 2, "issued": 0, "max_total": 8, "calls": [
            {"group_id": "G2", "op": "broadcast", "dtype": "float32", "numel": 512, "src": 1},
        ]},
    ],
}

PAUSE_LIMIT_EXCEEDED = {
    "groups": [
        {"group_id": "G1", "ranks": [0, 1]},
        {"group_id": "G2", "ranks": [1, 2]},
    ],
    "ranks": [
        {"rank": 0, "issued": 1, "max_total": 8, "calls": [
            {"group_id": "G1", "op": "all_reduce", "dtype": "float32", "numel": 1024},
        ]},
        {"rank": 1, "issued": 0, "max_total": 8, "calls": [
            {"group_id": "G2", "op": "broadcast", "dtype": "float32", "numel": 512, "src": 1},
            {"group_id": "G1", "op": "all_reduce", "dtype": "float32", "numel": 1024},
        ]},
        {"rank": 2, "issued": 0, "max_total": 0, "calls": [
            {"group_id": "G2", "op": "broadcast", "dtype": "float32", "numel": 512, "src": 1},
        ]},
    ],
}

PAUSE_DEADLOCK = {
    "groups": [
        {"group_id": "G1", "ranks": [0, 1]},
        {"group_id": "G2", "ranks": [0, 1]},
    ],
    "ranks": [
        {"rank": 0, "issued": 1, "max_total": 4, "calls": [
            {"group_id": "G1", "op": "all_reduce", "dtype": "float32", "numel": 8},
            {"group_id": "G2", "op": "all_reduce", "dtype": "float32", "numel": 8},
        ]},
        {"rank": 1, "issued": 1, "max_total": 4, "calls": [
            {"group_id": "G2", "op": "all_reduce", "dtype": "float32", "numel": 8},
            {"group_id": "G1", "op": "all_reduce", "dtype": "float32", "numel": 8},
        ]},
    ],
}

PAUSE_PARAM_MISMATCH = {
    "groups": [{"group_id": "G1", "ranks": [0, 1]}],
    "ranks": [
        {"rank": 0, "issued": 1, "max_total": 4, "calls": [
            {"group_id": "G1", "op": "all_reduce", "dtype": "float32", "numel": 1024},
        ]},
        {"rank": 1, "issued": 1, "max_total": 4, "calls": [
            {"group_id": "G1", "op": "all_reduce", "dtype": "float32", "numel": 2048},
        ]},
    ],
}


class PauseRequest(BaseModel):
    """暂停申请：/precheck 的调用清单 + 各 rank 已发起数与本次总数上限。"""

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {"summary": "跨组推进：rank0 的 G1 在途，连带 G2 先收尾", "value": PAUSE_CROSS_GROUP},
                {"summary": "上限受阻：rank2 不允许再执行，整批不给目标", "value": PAUSE_LIMIT_EXCEEDED},
                {"summary": "跨组互等：在途调用构成等待环，无法收尾", "value": PAUSE_DEADLOCK},
                {"summary": "参数不符：在途会合 numel 不一致，无法收尾", "value": PAUSE_PARAM_MISMATCH},
            ]
        }
    )

    groups: list[ProcessGroup] = Field(min_length=1, description="进程组及成员")
    ranks: list[PauseRankTrace] = Field(
        default_factory=list,
        description="各 rank 的调用清单 + issued/max_total；未提交的组成员按空清单、"
                    "issued=0、max_total=0 处理",
    )


class PauseTarget(BaseModel):
    """一个 rank 的暂停目标。"""

    rank: int
    issued: int = Field(description="申请时填报的已发起调用数")
    target: int = Field(description="最少须完成的调用总数：停在清单下标 target 之前，不得越过")
    additional: int = Field(description="在已发起之外还须发起并完成的调用数（target - issued）")
    max_total: int = Field(description="本次允许完成的调用总数上限")


class PauseBlocker(BaseModel):
    """一个导致整批不给暂停目标的阻碍。"""

    reason: Literal["missing_member_call", "limit_exceeded", "param_mismatch", "deadlock_cycle"]
    ranks: list[int] = Field(description="受阻/阻碍的 rank")
    group_id: Optional[str] = Field(
        default=None, description="阻碍所在的组；等待环跨组时为空，见 detail.cycle"
    )
    group_call_index: Optional[int] = Field(
        default=None, description="组内第几次调用（从 0 计）"
    )
    positions: dict[str, int] = Field(
        default_factory=dict, description="相关 rank 的清单调用位置（key 为 rank 的字符串形式）"
    )
    detail: dict[str, Any] = Field(
        default_factory=dict,
        description="补充信息：漏调的来源调用 / 上限与所需总数 / 不一致字段 / 完整等待环",
    )


class PauseResponse(BaseModel):
    ok: bool = Field(description="给出了暂停目标（批次建立）时为 true")
    batch_id: Optional[int] = Field(description="进行中的批次号；整批被拒时为 null")
    status: Literal["awaiting_reports", "rejected"]
    targets: list[PauseTarget] = Field(description="各 rank 的暂停目标；被拒时为空")
    blockers: list[PauseBlocker] = Field(description="整批被拒时的阻碍清单")
    execution_plan: list[CompletedCall] = Field(
        description="停稳前须完成的会合（按轮模拟，含连带跨组调用）"
    )
    summary: dict[str, int]


class ReportRequest(BaseModel):
    """rank 凭批次号报告停稳位置。"""

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {"summary": "rank 0 停在目标位置 1", "value": {"batch_id": 1, "rank": 0, "position": 1}},
            ]
        }
    )

    batch_id: int = Field(description="暂停申请返回的批次号")
    rank: int = Field(description="报告自己的 rank")
    position: int = Field(ge=0, description="已完成的调用总数（停稳位置），须恰好等于目标")


class Invalidation(BaseModel):
    """作废原因：某 rank 越过了自己的目标。"""

    rank: int
    position: int = Field(description="该 rank 报告的位置")
    target: int = Field(description="该 rank 的目标位置")


class ReportResponse(BaseModel):
    batch_id: int
    accepted: bool = Field(description="报告被接受（恰好停在目标）时为 true")
    status: Literal["awaiting_reports", "ready", "invalidated"]
    checkpoint_ready: bool = Field(
        description="同批每个 rank 都恰好停在各自目标时为 true，此时才可写检查点"
    )
    reports: dict[str, int] = Field(description="已收到的报告：rank -> 位置")
    pending_ranks: list[int] = Field(description="尚未报告的 rank")
    invalidated_by: Optional[Invalidation] = Field(description="批次作废原因")


class BatchView(BaseModel):
    """一个批次的完整状态。"""

    batch_id: int
    status: Literal["awaiting_reports", "ready", "invalidated"]
    targets: list[PauseTarget]
    reports: dict[str, int]
    pending_ranks: list[int]
    checkpoint_ready: bool
    invalidated_by: Optional[Invalidation]


class PauseStatusResponse(BaseModel):
    active: bool = Field(description="是否有进行中的批次")
    batch: Optional[BatchView] = Field(description="进行中的批次；没有则回最近一个批次")
