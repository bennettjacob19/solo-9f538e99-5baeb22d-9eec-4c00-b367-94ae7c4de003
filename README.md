# 多卡训练集合通信预检与暂停协调

两个用途：

1. **开跑前预检**：查出哪些阻塞集合调用会卡住。提交**各进程组成员**和**各 rank 按执行
   顺序排列的阻塞调用清单**，服务模拟配对执行并回报告：哪些调用能完成、哪些会卡住、
   为什么卡住。
2. **写检查点前暂停协调**：各 rank 先停稳、已发起的集合通信先收尾。沿用同一份调用
   清单，另报**各 rank 已发起的调用数（含未完成的）**和**本次允许完成的总数上限**，
   服务算出各 rank 一起停稳的最少完成次数；之后各 rank 凭批次号回报停稳位置，
   全部恰好停在各自目标才可写检查点。

覆盖范围：**仅 SUM 语义的 `all_reduce` 与 `broadcast`**。

## 判定规则（预检）

- **同组按调用次序配对**：各成员对某组的第 k 次调用配成同一个会合（rendezvous）。
- **完成条件**：组成员全部到齐，且 `op` / `dtype` / `numel` 一致；`broadcast` 的
  `src` 也须一致。
- **阻塞语义**：每个 rank 完成当前调用才能推进到下一个。
- **组间互不影响**：某组卡住时，其余能完成的调用照常核完（按轮推进，直到没有进展）。
- **卡住分类**（互斥的三类问题 + 每个 stuck rank 的原因）：
  - `param_mismatch`：全员到齐但参数不符，回包给出不一致字段及每个 rank 的取值；
  - `missing_member_calls`：成员漏调——某成员提交的清单里根本没有这次调用；
  - `deadlock_cycles`：跨组互等——等待图上存在环，回包给出完整等待环
    （每个 rank 卡在哪个组、哪个位置、等谁）。

## 暂停协调规则（写检查点前）

- **申请**：`POST /pause/request`，请求体 = `/precheck` 的调用清单 + 每个 rank 的
  `issued`（已发起的调用数，含未完成的）与 `max_total`（本次允许完成的调用总数上限）。
- **目标**：已发起的调用都必须收尾；凡有成员须执行某次集合调用，**全组都须完成同一
  次调用**，连带需要的跨组调用也算进去。服务按此求最小闭包，返回各 rank 最少须完成
  的调用总数 `target`（即停在清单下标 `target` 之前）。
- **整批拒绝**：必需调用无法完成（成员漏调 / 参数不符 / 跨组互等）或某 rank 的目标
  越过 `max_total` 时，`ok=false` 并给出 `blockers`（阻碍的 rank、组、调用位置），
  **整批不给暂停目标**，也不占用批次。
- **单批次**：单进程内同时只协调一个进行中的批次；有批次在协调中时再次申请返回 409。
- **回报**：各 rank 凭批次号 `POST /pause/report` 报告停稳位置（已完成调用总数）。
  同批每个 rank **恰好**停在各自目标时 `checkpoint_ready=true`，才可写检查点。
  未达目标的报告无效（409，批次不受影响）；**有人越过目标即作废本批**，
  重新申请后旧报告不计（旧批次号回报一律 409）。
- **状态**：`GET /pause/status` 查看进行中（或最近一个）批次的目标、已收报告与
  待回报 rank。

## 快速开始（Docker Compose）

```bash
docker compose up --build
# 服务起在 http://localhost:8000 ，交互文档在 http://localhost:8000/docs
```

`/docs` 里 `POST /precheck` 的请求体自带 4 个可选样例（正常交错 / 参数不符 /
成员漏调 / 跨组互等），`POST /pause/request` 自带 4 个暂停样例（跨组推进 /
上限受阻 / 跨组互等 / 参数不符），选中即可直接 Try it out；`POST /pause/report`
也有回报样例，可在 /docs 里完成“申请暂停 → 各 rank 回报 → 可写检查点”的全流程。

## 可直接试的样例

服务启动后：

```bash
./examples/run_samples.sh            # 依次提交 examples/ 下 4 个预检样例
./examples/run_pause_demo.sh         # 暂停协调全流程：申请→回报→就绪；上限受阻；越界作废→重新申请
# 或单独提交：
curl -sX POST localhost:8000/precheck -H 'Content-Type: application/json' \
  --data @examples/04_cross_group_deadlock.json | python3 -m json.tool
curl -sX POST localhost:8000/pause/request -H 'Content-Type: application/json' \
  --data @examples/pause_01_cross_group.json | python3 -m json.tool
```

## API

### `POST /precheck`

请求体：

```json
{
  "groups": [{"group_id": "G1", "ranks": [0, 1]}],
  "ranks": [
    {"rank": 0, "calls": [
      {"group_id": "G1", "op": "all_reduce", "dtype": "float32", "numel": 1024}
    ]},
    {"rank": 1, "calls": [
      {"group_id": "G1", "op": "all_reduce", "dtype": "float32", "numel": 1024}
    ]}
  ]
}
```

- `calls` 按该 rank 的执行顺序排列；`broadcast` 必填 `src`（须为组成员），
  `all_reduce` 不得填 `src`。
- 组成员可以不出现在 `ranks` 里，按空清单处理（其第一次组调用即构成漏调）。
- 引用未定义的组、非成员发起组调用、`src` 不在组内、组 ID 重复等返回 400。

响应要点：

| 字段 | 含义 |
| --- | --- |
| `ok` | 全部调用都能完成时为 `true` |
| `completed_calls[]` | 已完成的会合：组、组内第几次、参数、各成员及其调用位置、第几轮完成 |
| `issues.param_mismatch[]` | 参数不符：组、位置、不一致字段及每个 rank 的取值 |
| `issues.missing_member_calls[]` | 成员漏调：已到齐的 rank 及位置、漏调的 rank 及其对该组实际提交的次数 |
| `issues.deadlock_cycles[]` | 跨组互等：环上的 rank 及完整等待环（组、位置、等谁） |
| `stuck_ranks[]` | 每个被卡 rank 的当前调用与原因（`param_mismatch` / `deadlock_cycle` / `waiting_for_member` / `missing_member_call`） |

`positions` 等对象的 key 是 rank 的字符串形式（JSON 限制）。

### `POST /pause/request`

请求体 = `/precheck` 的 `groups`/`ranks`，每个 rank 条目多两个字段：

```json
{
  "groups": [{"group_id": "G1", "ranks": [0, 1]}],
  "ranks": [
    {"rank": 0, "issued": 1, "max_total": 8, "calls": [
      {"group_id": "G1", "op": "all_reduce", "dtype": "float32", "numel": 1024}
    ]},
    {"rank": 1, "issued": 0, "max_total": 8, "calls": [
      {"group_id": "G1", "op": "all_reduce", "dtype": "float32", "numel": 1024}
    ]}
  ]
}
```

- `issued`：该 rank 已发起的调用数（含未完成的），不得超过清单长度。
- `max_total`：本次允许完成的调用总数上限，停稳位置不得越过。
- 未提交清单的组成员按空清单、`issued=0`、`max_total=0` 处理。

响应要点：

| 字段 | 含义 |
| --- | --- |
| `ok` / `batch_id` | 给出目标并建立批次时为 `true` / 批次号；整批被拒时 `batch_id=null` |
| `targets[]` | 各 rank 的暂停目标：`target`（最少须完成的调用总数）、`additional`（已发起之外还须完成的次数）、`issued`、`max_total` |
| `blockers[]` | 整批被拒时的阻碍：`reason`（`missing_member_call` / `limit_exceeded` / `param_mismatch` / `deadlock_cycle`）、受阻 rank、组、调用位置及细节 |
| `execution_plan[]` | 停稳前须完成的会合（按轮模拟，含连带跨组调用） |

### `POST /pause/report`

```json
{"batch_id": 1, "rank": 0, "position": 1}
```

- `position` 为该 rank 已完成的调用总数，须恰好等于本批目标。
- 恰好到目标：接受；全部到齐后 `checkpoint_ready=true`。
- 未达目标：409，批次不受影响；越过目标：本批作废（`status=invalidated`）。
- 批次作废或就绪后再回报：409；未知批次：404。

### `GET /pause/status`

返回进行中（或最近一个）批次的目标、已收报告、待回报 rank 与 `checkpoint_ready`。

## 本地开发与测试

```bash
pip install -r requirements-dev.txt
uvicorn app.main:app --reload        # 本地起服务
pytest tests/ -q                     # 32 个用例
```

## 目录结构

```
app/
  main.py      # FastAPI 入口与业务校验
  checker.py   # 预检：模拟执行 + 卡住分类 + 等待环检测
  pause.py     # 暂停协调：最小停稳闭包 + 批次状态机
  models.py    # 请求/响应模型与 /docs 样例
examples/      # 预检样例 + 暂停样例 + run_samples.sh / run_pause_demo.sh
tests/         # pytest 用例
Dockerfile / docker-compose.yml
```

## 已知限制（待补）

- 只覆盖 `all_reduce`(SUM) / `broadcast`；未建模 `all_gather` / `reduce_scatter` /
  `send`/`recv` 等原语。
- 假设每个 rank 的调用严格串行（单流）；未建模多 stream 并发或非阻塞调用。
- 参数一致性按 `dtype`/`numel`/`src` 精确匹配，不校验真实张量与设备。
- 每个等待强连通分量只输出一条代表环，不枚举所有基本环。
- 暂停协调按“已发起的调用都须收尾”取最小闭包；`issued` 由调用方填报，
  服务不与真实通信库对账（填报与实际不一致时结果随之失真）。
- `max_total` 是“停稳位置（已完成调用总数）”的上限，不是“本轮新增调用数”的上限。
- 批次状态仅存于单进程内存：须单 worker 运行，重启即丢；多副本部署需外置共享状态。
- 批次只增不减，长期运行会累积历史批次（未做过期清理）。
- 无鉴权/限流，仅供内网开跑前预检与暂停协调使用。
