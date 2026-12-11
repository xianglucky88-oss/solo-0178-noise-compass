# 扩散概率流采样

将冻结 score 回调与方差保持扩散日程组合，从高噪声端积分生成样本，提供数值预算、轨迹和密度核对。

## 行为契约

以模型定义的时间区间为准，方向由起止时间决定。积分拒步后保留已接受状态。似然的散度累积遵循积分方向，评估预算耗尽时结果保留未完成状态。

## 计算流程

分段扩散日程、自适应 Runge–Kutta、解析高斯与混合分数场和密度传播。

`examples/workflows.py` 提供完整输入、公开入口调用和预期结果。每项演示覆盖正常和失败或预算边界。

## 源码职责

| 模块 | 定义 |
| --- | --- |
| `noisecompass/vector.py` | `vector`、`weighted` |
| `noisecompass/schedule.py` | `Schedule` |
| `noisecompass/rate.py` | `rate` |
| `noisecompass/integral.py` | `integral` |
| `noisecompass/coefficients.py` | `coefficients` |
| `noisecompass/rng.py` | `draw_noise` |
| `noisecompass/corrupt.py` | `corrupt` |
| `noisecompass/gaussian.py` | `Gaussian` |
| `noisecompass/gaussian_marginal.py` | `marginal` |
| `noisecompass/logweights.py` | `normalize` |
| `noisecompass/mixture.py` | `Mixture` |
| `noisecompass/mixture_score.py` | `mixture_statistics` |
| `noisecompass/score_model.py` | `gaussian_score`、`gaussian_differential`、`mixture_differential` |
| `noisecompass/divergence.py` | `finite_difference` |
| `noisecompass/field.py` | `probability_value`、`extended_value`、`probability_field`、`extended_field` |
| `noisecompass/state.py` | `SolverOptions`、`Step`、`Trajectory` |
| `noisecompass/rk23.py` | `propose` |
| `noisecompass/tolerance.py` | `normalized_error` |
| `noisecompass/control.py` | `next_step` |
| `noisecompass/breakpoints.py` | `checkpoints` |
| `noisecompass/integration.py` | `integrate` |
| `noisecompass/sampling.py` | `transport` |
| `noisecompass/density.py` | `Density`、`likelihood` |
| `noisecompass/analytic.py` | `analytic_transport` |
| `noisecompass/discrepancy.py` | `max_error` |
| `noisecompass/roundtrip.py` | `roundtrip` |
| `noisecompass/convergence.py` | `convergence` |
| `noisecompass/ensemble.py` | `ensemble` |
| `noisecompass/moments.py` | `ensemble_moments` |
| `noisecompass/trace_audit.py` | `audit_trace` |
| `noisecompass/adaptive_path.py` | 可暂停的自适应控制和步进状态 |
| `noisecompass/batch_flow.py` | 混合任务队列、共享样本额度与按样本归属的模型请求 |

### 共享样本额度的扩散积分

`FlowBatch` 让传输和密度任务轮转共享模型样本额度，按实际发给模型的样本逐份扣减，包括收到失败回包或缺失回包的样本。额度按个体样本计，因此不足一整步的零头仍可推进下一条待办作业；共享额度用尽时作业停在上次接受与拒绝的控制状态，追加额度后继续。每条作业自身仍受 `SolverOptions.evaluations` 上限约束，并沿用 `budget_exhausted`/`step_underflow` 状态：只有自身上限触发时才报告耗尽。

`request(evaluations)` 一次收集来自不同作业的传输或似然样本，每个作业每次至多一条（后续 RK 级依赖前面的回包）；每份样本带作业标识 `identity=(key, index)`。`deliver(request, replies)` 按标识归属回包，允许乱序，也接受 `{identity: value}` 映射。某样本失败（异常回包或缺失回包）只让该作业失败并保留其最后确认的轨迹与接受状态，同一请求中的其他作业继续。`audit(key)`/`audits()` 分别报告每条作业实际发出的样本数 `sent`、已形成步进记录的 `recorded`，以及两者之间尚未形成轨迹结果的 `pending`。`advance(evaluations)` 是本地点名模型回调的便捷入口。

可运行工作流 `python3 -m examples.workflows shared_flow` 与 `python3 -m examples.workflows shared_model`。
