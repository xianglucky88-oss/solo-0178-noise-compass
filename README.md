# solo-0178-noise-compass

扩散概率流采样。将冻结 score 回调与方差保持扩散日程组合，从高噪声端积分生成样本，提供数值预算、轨迹和密度核对。

## 运行

使用 Python 3.11.2，依赖 Python 标准库。在仓库根目录运行：

```sh
python3 --version
python3 -m compileall -q noisecompass examples
python3 -m examples.workflows all
```

也可在精确版本的容器里运行：

```sh
docker run --rm --network none -v "$PWD:/work:ro" -w /work docker.m.daocloud.io/library/python:3.11.2-slim-bullseye python -m examples.workflows all
```

通过 `import noisecompass` 使用库。公开入口为 `analytic_transport`、`coefficients`、`convergence`、`corrupt`、`likelihood`、`finite_difference`、`ensemble`、`Gaussian`、`marginal`、`Mixture`、`ensemble_moments`、`roundtrip`、`transport`、`Schedule`、`gaussian_score`、`gaussian_differential`、`mixture_differential`、`SolverOptions`、`audit_trace`、`BridgeGroup`、`BridgeJob`、`ClaimReceipt`、`Reading`、`RejectedClaim`、`bridge_conditional`、`bridge_theory`、`empirical_covariance`、`empirical_marginal`、`numerical_bound`。

`FlowBatch` 让传输和密度任务轮转共享向量场求值预算，支持逐轮恢复，单条路径的回调错误独立计费。

| 演示 | 场景 | 正常行为 | 边界行为 |
| --- | --- | --- | --- |
| `corruption` | 方差保持前向扰动 | 零端点恒等且可复算前向幅度 | 越界时间被拒绝 |
| `forward` | 高斯概率流正向解析验算 | 正向状态匹配解析分位映射 | 状态维度错误被拒绝 |
| `inverse` | 分段日程的双向积分 | 双向积分经过所有节点且闭合 | 非单调日程被拒绝 |
| `density` | 散度传播与似然核对 | 前向累积给出初始解析密度且符号正确 | 预算不足时没有最终密度 |
| `finite` | 有限差分散度接入密度积分 | 用黑盒分数近似解析散度与似然 | 差分步过小被拒绝 |
| `mixture` | 时变混合分量的精确分数 | 沿分数场恢复二峰混合初始密度 | 非正分量权重被拒绝 |
| `tolerance` | 数值容差的收敛对照 | 严格容差缩小解析误差并记录计算量 | 非法步长组合被拒绝 |
| `budget` | 拒步及评估预算 | 拒步后保持上一个已接受状态 | 不足四次评估时无部分步提交 |
| `ensemble` | 逆向样本组与失败计数 | 每条样本服从解析耦合且组统计计入完整样本 | 部分返回不伪装为完整样本 |
| `equilibrium` | 标准正态的静态概率流 | 状态和密度沿时间保持常数 | 非有限 score 被拒绝 |
| `shared_flow` | 共享评估预算的扩散积分 | 同一批次的正反向轨迹与独立积分一致 | 预算不足则暂停，恢复时保留上次接受与拒绝的控制状态 |
| `bridge` | 末态条件随机桥接路径的分批领取 | 任意领取顺序、补领和重领都得到同一路径同一读数，理论矩与共同样本经验矩相符 | 越界时刻、抽样号或维度错误只拒绝所属作业或记录 |

运行单项时把 `all` 换为表中的演示名。输入约束及模块职责见 [PROJECT_SPEC.md](PROJECT_SPEC.md)。
