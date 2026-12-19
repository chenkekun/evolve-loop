# evolve-loop

> **研究预览。** 本仓库用于记录与复现研究思路与参考机制，供学习与评审使用。它不是可直接接入的库：集成代码、数据集、训练权重与部署工具均不在范围内。详见 [NOTICE.md](NOTICE.md) 与 [docs/LIMITATIONS.md](docs/LIMITATIONS.md)。

**面向模型产物可复现自评、议程生成与可回滚迭代的闭环框架。**

每一轮工作都被当作一个带外部可重算判据的假设：产出物落盘 → 由独立裁判从磁盘重新推导数字而不信任生产者 → 失败归因 → 下一项进入议程。任何东西都不会仅凭自述被晋升。

[![verify](https://github.com/chenkekun/evolve-loop/actions/workflows/verify.yml/badge.svg)](https://github.com/chenkekun/evolve-loop/actions/workflows/verify.yml)
![python](https://img.shields.io/badge/python-3.10%2B-blue)
![deps](https://img.shields.io/badge/dependencies-stdlib%20only-green)
![license](https://img.shields.io/badge/license-MIT-blue)

[English](README.md) | **简体中文**

```bash
python3 -m py_compile *.py
python3 selfeval.py --help
python3 agenda.py --help
python3 closed_loop.py --help
```

## 包含什么

| 模块 | 职责 |
|---|---|
| `ruler-v1.json` | 评估标尺：一组冻结的指标、闸门与参考阈值。阈值**仅供参考**——代码只呈现数字，绝不自动晋升或自动判失败。 |
| `selfeval.py` | 评估当前可计算的指标，无法计算的如实记为 `pending`，追加到账本，并且只依据显式决定记录给出判定。 |
| `agenda.py` | 从四个只读来源（未收口条目、上次假设、标尺短板、操作者备注）构建下一份议程，按 价值 × 可验证性 ÷ 成本 打分，并**拒绝任何没有客观判据的条目**。 |
| `closed_loop.py` | 执行路径：跑真实任务 → 独立重算证据 → 失败归因 → 下一项议程。支持完整性与回归类任务。 |
| `closed_loop_ext.py`、`closed_loop_tools.py`、`closed_loop_audit.py` | 额外任务类型的扩展、证据工具，以及证明裁判确实能返回 FAIL 的反例对照。 |
| `tokguard.py` | 词表 id 空间卫生：只追加 id、退役 id 永不复用、提案的映射与校验。 |
| `loop.sh` | 一键日巡：备份账本 → 自评 → 无效产出审计 → 打印议程。 |

## 设计原则

- **不编数字。** 跑不了的指标标为待跑，绝不近似。
- **要决定，不要阈值。** 标尺只陈述参考值；晋升与回滚是记录下来的决定，不是代码分支。没有决定记录时，判定为 `pending`。
- **外部重算。** 每条判据都必须能被任何独立脚本从磁盘重新推导；模型自评不构成证据。
- **回滚是一等公民。** 每条实验记录都带前后引用与配方指针，退化时可按指针回退而不碰权重。
- **默认只读。** 框架不加载权重、不写模型目录、不改动它读取的状态库。

## 状态

框架与其评估路径已实现并经过演练。规模实验与耦合训练的指标已声明但尚未运行，一律按待跑上报而不是估算。本仓库是方法论参考，不是一个已训练的系统。

## 许可证

MIT
