# 第三方实现

本目录使用 Git submodule 保存论文作者实现，以主仓库记录的 gitlink commit 固定版本。当前只引入源码及其嵌套代码依赖，尚未安装 Python 依赖、下载模型或运行实验。

## 仓库与固定版本

引入日期：2026-11-24。下表记录本次引入版本，后续升级时应同时更新记录。

| 方法 | 本地目录 | 上游仓库 | 固定 commit | 上游根目录许可 |
| --- | --- | --- | --- | --- |
| LoopSpec | `loopspec/` | https://github.com/kaist-flexml-lab/loopspec | `41aa710ed7c9ce908cffa03597be5d1df19d7b56` | 未发现根目录许可证文件 |
| WaveFront Decoding | `wavefront-decoding/` | https://github.com/summerbro-hhj/wavefront-decoding | `434520932897fcc1e26898891c7e2feaa6ab099f` | 未发现根目录许可证文件 |
| CopyLoop | `copyloop/` | https://github.com/dualverse-ai/copyloop | `75f802ee80cdc4e94bee31538e25870233d56b98` | Apache-2.0；另见 `NOTICE.md` 和 `licenses/` |
| LoopCache | `loopcache/` | https://github.com/zZzZ9zZ9/LoopCache | `b61003fcae086f15be302a7f35a2fb95b39d3023` | MIT |

许可描述仅反映当前 checkout。各项目内的第三方组件遵循各自许可；未发现根目录许可证不代表可默认按其他项目的许可证复用。

WaveFront 的 `external/parcae` 是上游声明的嵌套 submodule，版本由 WaveFront 的 gitlink 固定，随递归初始化获取。

## 获取与恢复

首次克隆主仓库时：

```bash
git clone --recurse-submodules https://github.com/BaideBear/LoopSpec_bench.git
```

已有主仓库 checkout，在项目根目录执行：

```bash
git submodule sync --recursive
git submodule update --init --recursive
```

查看实际版本：

```bash
git submodule status --recursive
```

恢复与复现时使用主仓库固定的版本，不使用 `git submodule update --remote` 自动追踪上游最新分支。

## 维护约定

- 保留上游原始代码；需要修改时单独记录补丁和修改原因。
- 更新上游版本时，检查变更与许可，更新本文件并提交对应 gitlink。
- 每篇论文使用独立且适合其代码的环境，在主项目根目录的 `.venvs/<方法名>/` 或 `.conda/envs/<方法名>/` 下创建，方法名为 `loopspec`、`wfd`、`copyloop`、`loopcache`。这些目录由主仓库 `.gitignore` 排除；不在 submodule 内创建环境，不默认使用项目外的 `vllm-env`。具体策略见 [技术方案](../docs/technical_design.md)。
- 依赖安装、模型加载和兼容性检查留待后续任务，本次不开始 benchmark 开发。

论文与方法说明见主仓库的 [paper.md](../paper.md)。
