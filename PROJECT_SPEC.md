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
| `noisecompass/field.py` | `probability_field`、`extended_field` |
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
| `noisecompass/batch_flow.py` | 混合任务队列及共享评估预算 |
| `noisecompass/reading_batch.py` | `ReadingBatch`、`Estimate`、`SealReport`、`TrainResult` |

### 分站读数的跨时刻训练批

`ReadingBatch` 按站收集同一正向路径的确切读数，封口后给出缺测时刻在全部真实读数下的条件均值与方差，并在一个逻辑批里联合训练跨时刻残差预测与共享方差保持日程，返回两项损失、总损失及对预测与结点率的梯度。

可运行工作流 `python3 -m examples.workflows reading_batch`。缺件或证据冲突的路径被封口排除，非法更新率不提交，单时刻加噪查询继续使用已确认的日程。

### 共享评估预算的扩散积分

`FlowBatch` 让传输和密度任务轮转共享向量场求值预算，支持逐轮恢复，单条路径的回调错误独立计费。

可运行工作流 `python3 -m examples.workflows shared_flow`。预算不足则暂停，恢复时保留上次接受与拒绝的控制状态。
