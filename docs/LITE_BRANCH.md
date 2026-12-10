# `lite` 分支：只有代码与文档，不含原始数据

本分支是 `main` 在 `03e27cdb` 处的一次性快照，去掉体积最大的原始产物，
让文档与代码可以快速 clone。`main` 仍是唯一权威分支：所有实验记录、证据包、
冻结输入都在 `main`。

## 去掉了什么

| 类别 | 扩展名 | 数量 | 体积 |
|---|---|---|---|
| 计时结果包、组归档、终态包 | `gz` | 1323 | 193.1 MiB |
| 证据包与图包 | `zip` | 2 | 16.8 MiB |
| 冻结请求输入 | `jsonl` | 3 | 13.8 MiB |
| Nsight profile | `nsys-rep` | 1 | 1.3 MiB |
| 运行日志 | `log` | 260 | 0.7 MiB |
| 运行 pid | `pid` | 41 | 0.0 MiB |
| **合计** | | **1630** | **225.7 MiB** |

保留的 3505 个文件共 46.6 MiB：Markdown、HTML 报告、
CSV 指标、JSON 审计与摘要、脚本、测试、SVG/PNG 图表、PDF。

完整清单见 [`raw-data-manifest.csv`](raw-data-manifest.csv)，每份文件都带字节数
和 git blob SHA-1，可用来核对从 `main` 取回的内容。

## 取回原始数据

```sh
git fetch origin main
git show origin/main:docs/benchmarks/<path>/<name>.gz > <name>.gz
# 或直接挂出 main 的完整树：
git worktree add /tmp/full origin/main
```

## 重新生成

```sh
python3 tools/build_lite_branch.py --source origin/main --push
```

脚本从指定提交导出树、按同一规则剔除、重写清单与本文件，再重建分支。
孤儿历史意味着每次重建都是一个新单提交，不与旧快照形成差异链。

## 注意

- 本分支不能用来复现实验：计时包、冻结输入和 profile 都不在这里。
- `third_party/*` 仍是 submodule 指针，需要 `git submodule update --init`。
- 文档中的证据链接指向 `main`，在本分支点开会 404，这是预期行为。
