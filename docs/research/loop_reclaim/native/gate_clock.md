# 固定图步、准入和可见就绪信号后，哪些达标请求必然失约

每个单元格描述一种更换执行条件的推算，没有计入新的 GPU 测量。
新增失约只统计 16 位新到用户中原本全程达标的子集。槽位下界包括在场用户。

## wire101_0

| 限额 | 格式 | 原条件 | 原达标 | 计算条件 | 必然失约 | 其中新增失约用户 | 无法按原时刻离场 | 所需槽位下界 |
|---|---|---|---:|---|---:|---|---:|---:|
| 20 | delta | prefix | 14 | full | 4 | 17, 23 | 0 | 9 |
| 20 | delta | prefix | 14 | root | 3 | 17 | 0 | 9 |
| 20 | delta | prefix | 14 | prefix | 2 | — | 0 | 9 |
| 20 | exp | prefix | 8 | full | 9 | 14 | 1 | 9 |
| 20 | exp | prefix | 8 | root | 8 | — | 0 | 9 |
| 20 | exp | prefix | 8 | prefix | 8 | — | 0 | 9 |
| 20 | kv | prefix | 4 | full | 14 | 10, 13 | 3 | 10 |
| 20 | kv | prefix | 4 | root | 12 | — | 0 | 9 |
| 20 | kv | prefix | 4 | prefix | 12 | — | 0 | 9 |
| 不限 | delta | prefix | 16 | full | 0 | — | 0 | 9 |
| 不限 | delta | prefix | 16 | root | 0 | — | 0 | 9 |
| 不限 | delta | prefix | 16 | prefix | 0 | — | 0 | 9 |
| 不限 | exp | prefix | 16 | full | 0 | — | 0 | 9 |
| 不限 | exp | prefix | 16 | root | 0 | — | 0 | 9 |
| 不限 | exp | prefix | 16 | prefix | 0 | — | 0 | 9 |
| 不限 | kv | prefix | 16 | full | 0 | — | 0 | 9 |
| 不限 | kv | prefix | 16 | root | 0 | — | 0 | 9 |
| 不限 | kv | prefix | 16 | prefix | 0 | — | 0 | 9 |
