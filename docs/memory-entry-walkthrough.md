这份讲解只跟踪 `open_turn()` 到用户原话入库，之后的摘要、检索、上下文组装另分块讲。

代码入口是 `services/chat_service.py::ChatService.open_turn()`。API 在调用它之前已经完成 JWT 身份验证、限流以及 ChatRequest 字段校验；JWT 是后端签发，前端只保存并随请求携带。

`memory_conversations` 为每位用户的每个会话保存一行。表里的 `summary` 是这一会话当前采用的摘要，`summary_upto` 表示摘要覆盖到的消息 ID；`revision` 用于并发校验；`owner/lease_until` 保存当前处理权。它不是“整个系统只有当前会话一行”。原始消息在 `memory_messages`，已完成或失败的每轮请求在 `memory_turns`，旧摘要版本在 `memory_summary_versions`。表定义在 `db/memory_schema.py`。

传入参数的例子：

```python
await service.open_turn(
    session_id="session_A",             # 前端会话编号
    user_input="我的机器人不能充电",     # 本轮原话
    user_id="1001",                     # JWT鉴权得到，不能相信前端正文中的身份
    request_id="request_001",           # 前端为本次提交生成的编号；省略则后端生成
)
```

1. `open_turn()` 再检查非空和上下文预算。API 校验负责接口入口；服务校验保护测试、脚本等直接调用服务的情况。检查失败时尚未取得租约，也未写入消息。
2. 调用 `session_scope()`，对用户和会话编号分别转义后组合为 `1001:session_A`。另一位用户的同名会话会得到 `1002:session_A`。服务层使用这个逻辑范围；`db/memory_repository.py::scope_key()` 再把它哈希为64字符数据库键。哈希只固定键长度，不代替身份授权。
3. `owner = uuid4().hex` 生成这次执行独有的32字符令牌。同一个用户、同一个会话，下一次请求会获得新的 owner。它用于证明“仍是取得处理权的那次执行”，不是用户身份，也不是长期记忆 ID。
4. `request_id` 用于重复提交检查；`turn_id` 则是 SQL 内部为这一轮生成的编号。前者定位客户端提交，后者关联用户消息、助手回答和图检查点。一个请求不能因为网络重发而多追加一条原话；恢复失败请求走单独的 resume 流程。
5. 调用 `memory/session_lease.py::SessionLeaseStore.claim(scope, owner, 120)`。Redis 路径执行 `SET session:1001:session_A:turn-lock <owner> NX EX 120`，一次完成“键不存在才占用，并设置120秒有效期”。已有处理者就返回 False，服务抛出会话忙异常。单进程测试可使用内存租约。
6. 快速锁成功后，调用 `db/memory_repository.py::claim()`。首次使用会话时先补齐用户/会话行，再用带条件的 UPDATE 申请 SQL 租约：只有旧 `lease_until` 已过期才可写入新 owner 和截止时间。更新行数为0表示没有取得处理权。SQL 租约记录在表里，等待模型时不会一直持有该事务。
7. 服务取得经过遗忘过滤的少量旧上下文，调用统一读写分析器，得到本轮读计划及有原文证据的记忆写操作。这个阶段尚未运行最终回答 Agent。
8. 调用 `db/memory_repository.py::start_request()`。它在一个短事务里再次检查 SQL owner、有效期、用户归属、遗忘版本，以及 `(scope, request_id)` 是否重复；随后写入 `memory_turns(status=running)` 和 `memory_messages(role=user)`，应用已校验的事实操作并记录请求的遗忘版本。成功返回 `(turn_id, user_message_id)`，失败则整体回滚。

两层保护应结合一个并发场景理解：请求 A 先取得 Redis 锁；随后 Redis 重启导致键丢失，请求 B 又取得了 Redis 锁。若 SQL 中 A 的租约仍有效，B 的 SQL 申请会失败。若 A 的 SQL 租约也已过期，B 可取得新的 owner；A 此后晚到的摘要/回答不能通过 `_owned()` 检查，无法覆盖 B 的数据。

数据库事务锁与会话租约也要分清：`engine.begin()` 和 `SELECT FOR UPDATE` 是执行某个短事务时的数据库锁；`owner/lease_until` 是两个事务之间依然保存的租约记录。等待模型时依靠租约记录延续处理权，提交时重新用事务核验。

请求正常完成或失败后，SQL 和快速租约都按 owner 释放。Redis 释放使用 Lua 将“比较 owner”和“删除键”原子执行，避免旧请求晚收尾时删掉新请求的锁。默认整轮处理上限90秒、租约120秒，留出收尾余量；这些秒数并不表示数据库事务持续90或120秒。

到这里，用户原话已经归档，助手回答还未生成。下一块才是 `_compress_snapshot()` 和本轮上下文的构造。
