"""暂停协调的端到端测试（TestClient 直接打 API）。"""
from __future__ import annotations

import copy

import pytest
from fastapi.testclient import TestClient

from app.main import app, coordinator
from app.models import (
    PAUSE_CROSS_GROUP,
    PAUSE_DEADLOCK,
    PAUSE_LIMIT_EXCEEDED,
    PAUSE_PARAM_MISMATCH,
)

client = TestClient(app)


@pytest.fixture(autouse=True)
def reset_coordinator():
    coordinator.reset()
    yield


def post_request(payload: dict):
    return client.post("/pause/request", json=payload)


def post_report(payload: dict):
    return client.post("/pause/report", json=payload)


def request_ok(payload: dict) -> dict:
    resp = post_request(payload)
    assert resp.status_code == 200
    body = resp.json()
    assert body["ok"] is True
    return body


# ------------------------------------------------------------- 目标计算

def test_cross_group_closure_targets():
    """rank0 的 G1 在途 => rank1 须先做 G2 再做 G1，连带 rank2 完成 G2。"""
    body = request_ok(PAUSE_CROSS_GROUP)
    assert body["status"] == "awaiting_reports"
    assert body["batch_id"] == 1
    targets = {t["rank"]: t for t in body["targets"]}
    assert targets[0]["target"] == 1 and targets[0]["additional"] == 0
    assert targets[1]["target"] == 2 and targets[1]["additional"] == 2
    assert targets[2]["target"] == 1 and targets[2]["additional"] == 1
    # 执行计划：G2 先会合，G1 后会合（跨组连带推进）
    plan = body["execution_plan"]
    assert [c["group_id"] for c in plan] == ["G2", "G1"]
    assert plan[0]["positions"] == {"1": 0, "2": 0}
    assert plan[1]["positions"] == {"0": 0, "1": 1}
    assert body["blockers"] == []


def test_all_zero_issued_pause_immediately():
    """没有在途调用：目标全为 0，直接停稳。"""
    payload = copy.deepcopy(PAUSE_CROSS_GROUP)
    for rt in payload["ranks"]:
        rt["issued"] = 0
    body = request_ok(payload)
    assert all(t["target"] == 0 for t in body["targets"])
    assert body["execution_plan"] == []
    for r in (0, 1, 2):
        resp = post_report({"batch_id": body["batch_id"], "rank": r, "position": 0})
        assert resp.json()["accepted"] is True
    assert resp.json()["checkpoint_ready"] is True


def test_issued_beyond_list_rejected():
    payload = {
        "groups": [{"group_id": "G1", "ranks": [0]}],
        "ranks": [{"rank": 0, "issued": 2, "max_total": 4, "calls": [
            {"group_id": "G1", "op": "all_reduce", "dtype": "float32", "numel": 8},
        ]}],
    }
    assert post_request(payload).status_code == 422


# ------------------------------------------------------------- 整批被拒（不给目标）

def test_limit_exceeded_blocker():
    """rank2 上限 0，但 G2 第 0 次调用必须完成 => 指出阻碍，整批不给目标。"""
    body = post_request(PAUSE_LIMIT_EXCEEDED).json()
    assert body["ok"] is False
    assert body["batch_id"] is None
    assert body["targets"] == []
    blockers = body["blockers"]
    assert len(blockers) == 1
    b = blockers[0]
    assert b["reason"] == "limit_exceeded"
    assert b["ranks"] == [2]
    assert b["group_id"] == "G2"
    assert b["group_call_index"] == 0
    assert b["positions"] == {"2": 0}
    assert b["detail"]["required_total"] == 1
    assert b["detail"]["max_total"] == 0
    # 被拒不占批次：随后可立即重新申请
    assert client.get("/pause/status").json()["active"] is False
    assert request_ok(PAUSE_CROSS_GROUP)["batch_id"] == 1


def test_missing_member_blocker():
    """成员清单里根本没有这次调用 => 必需调用无法完成。"""
    payload = {
        "groups": [{"group_id": "G1", "ranks": [0, 1, 2]}],
        "ranks": [
            {"rank": 0, "issued": 1, "max_total": 4, "calls": [
                {"group_id": "G1", "op": "all_reduce", "dtype": "float32", "numel": 8},
            ]},
            {"rank": 1, "issued": 0, "max_total": 4, "calls": [
                {"group_id": "G1", "op": "all_reduce", "dtype": "float32", "numel": 8},
            ]},
            {"rank": 2, "issued": 0, "max_total": 4, "calls": []},
        ],
    }
    body = post_request(payload).json()
    assert body["ok"] is False
    b = body["blockers"][0]
    assert b["reason"] == "missing_member_call"
    assert b["ranks"] == [2]
    assert b["group_id"] == "G1"
    assert b["group_call_index"] == 0
    assert b["detail"]["required_by"] == {"rank": 0, "position": 0}
    assert b["detail"]["submitted_calls_to_group"] == 0


def test_unsubmitted_member_counts_as_empty():
    """组成员未提交清单按空清单处理：被需要时同样构成漏调阻碍。"""
    payload = {
        "groups": [{"group_id": "G1", "ranks": [0, 1]}],
        "ranks": [
            {"rank": 0, "issued": 1, "max_total": 4, "calls": [
                {"group_id": "G1", "op": "all_reduce", "dtype": "float32", "numel": 8},
            ]},
        ],
    }
    body = post_request(payload).json()
    assert body["ok"] is False
    assert body["blockers"][0]["reason"] == "missing_member_call"
    assert body["blockers"][0]["ranks"] == [1]


def test_param_mismatch_blocker():
    """在途会合参数不符 => 无法收尾。"""
    body = post_request(PAUSE_PARAM_MISMATCH).json()
    assert body["ok"] is False
    b = body["blockers"][0]
    assert b["reason"] == "param_mismatch"
    assert b["ranks"] == [0, 1]
    assert b["group_id"] == "G1"
    assert b["positions"] == {"0": 0, "1": 0}
    assert set(b["detail"]["mismatched_fields"]) == {"numel"}


def test_deadlock_cycle_blocker():
    """在途调用构成跨组等待环 => 无法收尾，给出完整等待环。"""
    body = post_request(PAUSE_DEADLOCK).json()
    assert body["ok"] is False
    b = body["blockers"][0]
    assert b["reason"] == "deadlock_cycle"
    assert b["ranks"] == [0, 1]
    assert b["positions"] == {"0": 0, "1": 0}
    waits = {s["rank"]: s["waits_for"] for s in b["detail"]["cycle"]}
    assert waits == {0: 1, 1: 0}
    groups = {s["rank"]: s["group_id"] for s in b["detail"]["cycle"]}
    assert groups == {0: "G1", 1: "G2"}


# ------------------------------------------------------------- 回报与批次状态机

def test_checkpoint_ready_after_exact_reports():
    body = request_ok(PAUSE_CROSS_GROUP)
    bid = body["batch_id"]
    resp = post_report({"batch_id": bid, "rank": 0, "position": 1})
    assert resp.status_code == 200
    r = resp.json()
    assert r["accepted"] is True and r["status"] == "awaiting_reports"
    assert r["checkpoint_ready"] is False
    assert r["pending_ranks"] == [1, 2]

    post_report({"batch_id": bid, "rank": 1, "position": 2})
    resp = post_report({"batch_id": bid, "rank": 2, "position": 1})
    r = resp.json()
    assert r["status"] == "ready"
    assert r["checkpoint_ready"] is True
    assert r["pending_ranks"] == []
    assert r["reports"] == {"0": 1, "1": 2, "2": 1}

    st = client.get("/pause/status").json()
    assert st["active"] is False
    assert st["batch"]["batch_id"] == bid
    assert st["batch"]["status"] == "ready"
    assert st["batch"]["checkpoint_ready"] is True


def test_overshoot_invalidates_and_old_reports_dropped():
    """有人越过目标 => 作废本批；重新申请后旧报告不计。"""
    body = request_ok(PAUSE_CROSS_GROUP)
    bid = body["batch_id"]
    post_report({"batch_id": bid, "rank": 0, "position": 1})

    # rank1 越过目标（应为 2，报了 3）=> 本批作废
    resp = post_report({"batch_id": bid, "rank": 1, "position": 3})
    assert resp.status_code == 200
    r = resp.json()
    assert r["accepted"] is False
    assert r["status"] == "invalidated"
    assert r["invalidated_by"] == {"rank": 1, "position": 3, "target": 2}

    # 作废批次上的旧报告不计
    resp = post_report({"batch_id": bid, "rank": 2, "position": 1})
    assert resp.status_code == 409
    assert "作废" in resp.json()["detail"]

    # 重新申请 => 新批次号
    body2 = request_ok(PAUSE_CROSS_GROUP)
    bid2 = body2["batch_id"]
    assert bid2 != bid
    # 旧批次号的报告依旧不计
    assert post_report({"batch_id": bid, "rank": 2, "position": 1}).status_code == 409
    # 新批次重新回报，全部恰好到目标 => 可写检查点
    post_report({"batch_id": bid2, "rank": 0, "position": 1})
    post_report({"batch_id": bid2, "rank": 1, "position": 2})
    r = post_report({"batch_id": bid2, "rank": 2, "position": 1}).json()
    assert r["checkpoint_ready"] is True


def test_below_target_report_rejected_batch_kept():
    """未达目标的报告无效，但批次不作废。"""
    body = request_ok(PAUSE_CROSS_GROUP)
    bid = body["batch_id"]
    resp = post_report({"batch_id": bid, "rank": 1, "position": 1})
    assert resp.status_code == 409
    assert "未达目标" in resp.json()["detail"]
    # 批次仍在协调中，可继续正确回报
    assert client.get("/pause/status").json()["active"] is True
    assert post_report({"batch_id": bid, "rank": 1, "position": 2}).json()["accepted"] is True


def test_concurrent_request_conflict():
    """单进程同时只协调一个进行中的批次。"""
    request_ok(PAUSE_CROSS_GROUP)
    resp = post_request(PAUSE_CROSS_GROUP)
    assert resp.status_code == 409
    assert "只协调一个" in resp.json()["detail"]
    # 批次就绪后可再申请
    for r, p in [(0, 1), (1, 2), (2, 1)]:
        post_report({"batch_id": 1, "rank": r, "position": p})
    assert request_ok(PAUSE_CROSS_GROUP)["batch_id"] == 2


def test_report_unknown_batch_and_rank():
    assert post_report({"batch_id": 99, "rank": 0, "position": 0}).status_code == 404
    body = request_ok(PAUSE_CROSS_GROUP)
    resp = post_report({"batch_id": body["batch_id"], "rank": 7, "position": 0})
    assert resp.status_code == 400


def test_ready_batch_rejects_further_reports():
    body = request_ok(PAUSE_CROSS_GROUP)
    bid = body["batch_id"]
    for r, p in [(0, 1), (1, 2), (2, 1)]:
        post_report({"batch_id": bid, "rank": r, "position": p})
    assert post_report({"batch_id": bid, "rank": 0, "position": 1}).status_code == 409


def test_pause_request_validation_reuses_precheck_rules():
    """调用清单沿用 /precheck 的校验：非成员不能发起组调用。"""
    payload = {
        "groups": [{"group_id": "G1", "ranks": [0, 1]}],
        "ranks": [{"rank": 2, "issued": 0, "max_total": 1, "calls": [
            {"group_id": "G1", "op": "all_reduce", "dtype": "float32", "numel": 8},
        ]}],
    }
    resp = post_request(payload)
    assert resp.status_code == 400
    assert "不是组" in resp.json()["detail"]
