# evolve-loop

**面向模型产物可复现自评、议程生成与可回滚迭代的闭环框架。**

[![verify](https://github.com/chenkekun/evolve-loop/actions/workflows/verify.yml/badge.svg)](https://github.com/chenkekun/evolve-loop/actions/workflows/verify.yml)
![python](https://img.shields.io/badge/python-3.10%2B-blue)
![deps](https://img.shields.io/badge/dependencies-stdlib%20only-green)
![license](https://img.shields.io/badge/license-Research-blue)
[![status](https://img.shields.io/badge/status-CI%20passing-2ea44f)](docs/status.md)

[English](README.md) | **简体中文**

每一轮工作都被当作一个带外部可重算判据的假设：产出物落盘 → 由独立裁判从磁盘重新推导数字而不信任生产者 → 失败归因 → 下一项进入议程。任何东西都不会仅凭自述被晋升。

```bash
python3 -m py_compile *.py
python3 selfeval.py --help
python3 agenda.py --help
python3 closed_loop.py --help
```

## 亮点

- **外部裁判**——判据由独立脚本从磁盘重新计算；自述永远不构成证据。
- **带可验证性闸门的议程**——候选按 价值 × 可验证性 ÷ 成本 打分，没有客观判据的条目进不了议程。
- **显式决定**——晋升与回滚是记录下来的决定；标尺的阈值只是参考值。
- **回滚是一等公民**——每条实验都带前后引用与配方指针，退化时可按指针回退而不碰权重。
- **默认只读**——框架只读取状态库、不改动它，也保持模型目录原样。
- **零依赖**——只用标准库，由 CI 强制执行。

## 包含什么

| 模块 | 职责 |
|---|---|
| `ruler-v1.json` | 评估标尺：一组冻结的指标、闸门与参考阈值。阈值**仅供参考**——代码只呈现数字，绝不自动晋升或自动判失败。 |
| `selfeval.py` | 评估当前可计算的指标，尚未可用的指标记为 `pending`，追加到账本，并依据显式决定记录给出判定。 |
| `agenda.py` | 从四个只读来源（未收口条目、上次假设、标尺短板、操作者备注）构建下一份议程，按 价值 × 可验证性 ÷ 成本 打分，并**拒绝任何没有客观判据的条目**。 |
| `closed_loop.py` | 执行路径：跑真实任务 → 独立重算证据 → 失败归因 → 下一项议程。支持完整性与回归类任务。 |
| `closed_loop_ext.py`、`closed_loop_tools.py`、`closed_loop_audit.py` | 额外任务类型的扩展、证据工具，以及验证裁判失败路径的反例对照。 |
| `tokguard.py` | 词表 id 空间卫生：只追加 id、退役 id 永不复用、提案的映射与校验。 |
| `loop.sh` | 一键日巡：备份账本 → 自评 → 无效产出审计 → 打印议程。 |

## 设计原则

- **如实记账。** 尚未可用的指标记为待跑，而不是近似估算。
- **要决定，不要阈值。** 标尺只陈述参考值；晋升与回滚是记录下来的决定，不是代码分支。没有决定记录时，判定为 `pending`。
- **外部重算。** 每条判据都必须能被任何独立脚本从磁盘重新推导；模型自评不构成证据。
- **回滚是一等公民。** 每条实验记录都带前后引用与配方指针，退化时可按指针回退而不碰权重。
- **默认只读。** 框架只读取状态库、不改动它，也保持模型目录原样。

## 工作流

```text
agenda.py → 取 top 条目 → closed_loop.py round
                              ↓
                          外部裁判
                              ↓
              selfeval.py --decide --id <id> --verdict promote|keep|rollback
                              ↓
                           下一份议程
```

## 状态

框架与其评估路径已实现并经过演练。耦合训练的指标已声明为待跑，待算力就绪后运行。本仓库提供可复现迭代的方法论参考。

## 引用

```bibtex
@software{chen2026evolveloop,
  author  = {Chen, Kekun},
  title   = {evolve-loop: A Closed-Loop Framework for Reproducible Self-Evaluation and Rollback-Safe Iteration},
  year    = {2026},
  version = {0.6.0},
  url     = {https://github.com/chenkekun/evolve-loop}
}
```

## 许可证

采用 Chen Kekun 研究许可——可自由用于研究、评估与学习；商业使用与再分发需获得许可。详见 [LICENSE](LICENSE)。
