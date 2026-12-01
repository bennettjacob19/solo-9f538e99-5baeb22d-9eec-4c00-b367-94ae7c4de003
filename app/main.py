"""FastAPI 入口：POST /precheck 做开跑前预检，/pause/* 做写检查点前的暂停协调，/docs 里可直接试跑样例。"""
from __future__ import annotations

from fastapi import FastAPI, HTTPException

from .checker import run_precheck
from .models import (
    PauseRequest,
    PauseResponse,
    PauseStatusResponse,
    PrecheckRequest,
    PrecheckResponse,
    ReportRequest,
    ReportResponse,
)
from .pause import PauseCoordinator

app = FastAPI(
    title="多卡训练集合通信预检与暂停协调",
    description=(
        "开跑前预检：提交各进程组成员、各 rank 按执行顺序排列的阻塞调用清单，"
        "模拟同组按调用次序配对（成员到齐且 op/dtype/numel 一致、broadcast 的 src 一致才完成，"
        "每个 rank 完成当前调用才能继续），找出会卡住的调用："
        "参数不符、成员漏调、跨组互等（给出完整等待环）。"
        "仅覆盖 SUM 的 all_reduce 与 broadcast。"
        "暂停协调：写检查点前，沿用同一份调用清单，另报各 rank 已发起的调用数（含未完成的）"
        "与本次允许完成的总数上限，算出各 rank 一起停稳的最少完成次数"
        "（凡有成员须执行某次集合调用，全组都须完成同一次调用，连带跨组调用也计入）；"
        "必需调用无法完成或须越过上限时指出阻碍，整批不给目标。"
        "单进程同时只协调一个进行中的批次；各 rank 凭批次号报告停稳位置，"
        "全部恰好停在各自目标才可写检查点；有人越过目标即作废本批，重新申请后旧报告不计。"
    ),
    version="1.1.0",
)

coordinator = PauseCoordinator()


@app.get("/healthz", summary="健康检查")
def healthz() -> dict:
    return {"status": "ok"}


@app.post("/precheck", response_model=PrecheckResponse, summary="预检阻塞调用")
def precheck(req: PrecheckRequest) -> dict:
    _validate(req)
    return run_precheck(req)


@app.post("/pause/request", response_model=PauseResponse, summary="申请暂停协调（写检查点前）")
def pause_request(req: PauseRequest) -> dict:
    _validate(req)
    return coordinator.request(req)


@app.post("/pause/report", response_model=ReportResponse, summary="rank 凭批次号报告停稳位置")
def pause_report(req: ReportRequest) -> dict:
    return coordinator.report(req)


@app.get("/pause/status", response_model=PauseStatusResponse, summary="查看暂停协调状态")
def pause_status() -> dict:
    return coordinator.status()


def _validate(req: PrecheckRequest | PauseRequest) -> None:
    """业务规则校验（模式校验之外的部分）。"""
    ids = [g.group_id for g in req.groups]
    dup = sorted({i for i in ids if ids.count(i) > 1})
    if dup:
        raise HTTPException(400, f"group_id 重复: {dup}")
    members = {g.group_id: set(g.ranks) for g in req.groups}
    seen: set[int] = set()
    for rt in req.ranks:
        if rt.rank in seen:
            raise HTTPException(400, f"rank {rt.rank} 的调用清单重复提交")
        seen.add(rt.rank)
        for i, c in enumerate(rt.calls):
            if c.group_id not in members:
                raise HTTPException(
                    400, f"rank {rt.rank} 第 {i} 个调用引用了未定义的组 '{c.group_id}'"
                )
            if rt.rank not in members[c.group_id]:
                raise HTTPException(
                    400, f"rank {rt.rank} 不是组 '{c.group_id}' 的成员，不能发起该组调用"
                )
            if c.op == "broadcast" and c.src not in members[c.group_id]:
                raise HTTPException(
                    400,
                    f"rank {rt.rank} 第 {i} 个调用的 src={c.src} 不在组 '{c.group_id}' 内",
                )
