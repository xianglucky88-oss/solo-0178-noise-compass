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
| `noisecompass/bridge_rng.py` | 按种子、抽样号和角色寻址的确定性抽样 |
| `noisecompass/bridge_math.py` | 条件桥接联合协方差、理论矩与 Cholesky 因子 |
| `noisecompass/bridge_moments.py` | 实际领取记录上的经验均值、方差与共同样本协方差 |
| `noisecompass/bridge_tolerance.py` | 十亿分之一参考量数值误差上限 |
| `noisecompass/bridge_group.py` | 条件随机路径作业组、分批领取与报告 |

### 共享评估预算的扩散积分

`FlowBatch` 让传输和密度任务轮转共享向量场求值预算，支持逐轮恢复，单条路径的回调错误独立计费。

可运行工作流 `python3 -m examples.workflows shared_flow`。预算不足则暂停，恢复时保留上次接受与拒绝的控制状态。

### 末态条件的随机桥接路径

`BridgeGroup` 为一维或多维对角高斯及其混合初始模型管理条件随机路径。每个作业声明末态、末态时刻和需要的时刻清单；同一作业可先领取其中几处，再补领剩余时刻，也可重领已交付读数。前向参考是与 `corrupt` 同口径的马尔可夫方差保持扩散，段内新增噪声与段首之前独立，联合协方差的噪声项为 `min(q(s), q(t))`。给定末态后，整条路径按该过程的联合条件分布抽取，末态读数恒等于给定值。

模型、日程、末态、种子和抽样号固定后，每个随机数都由（种子，抽样号，角色，序号）稳定寻址，因此先取哪里、分几批、补领或重领都返回同一条路径上的同一读数。越界时刻、抽样号或维度错误只拒绝所属作业或所属记录，不影响组内其他作业。

作业组提供各时刻的理论均值、方差和所询时刻对的理论协方差（混合模型含分量内与分量间贡献），以及按实际领取记录计算的经验量。经验量以实际参加该项统计的样本数为分母；查询两处协方差时只使用同一抽样号两处都已领取的记录，两侧均值也取自这批共同样本并报告样本数，没有样本时只报告零样本。补领可增加该样本数，重领不会。增量收据与按抽样号集中核算在数值误差上限内相符，该上限为十亿分之一乘以参考量绝对值与一中的较大者，且不作为随机频率的误差线。

可运行工作流 `python3 -m examples.workflows bridge`。
