## 候选而非默认真理

| Strategy | 适用条件 | 必须质疑 |
| --- | --- | --- |
| random | 样本可交换、部署抽样一致 | 同一实体/重复、时间依赖、target 可得时间 |
| stratified | 可交换分类样本，需要稳定类别比例 | 分层不会解决实体或时间泄漏 |
| group | 预测未见过的实体、患者或用户 | group 定义是否符合测试、组数、单类折 |
| temporal | 用过去预测未来 | label horizon、gap、同时间点、滚动窗口、panel |

H2 需明确：预测单位、预测时刻、训练标签何时可得、部署分布与比赛测试如何构造。
逐项核实 random 合理性、stratification、group、temporal、patient/user/entity、duplicate、target、feature、preprocessing leakage、train/test shift、CV/LB 错位。

`temporal` 使用 expanding window，要求训练时刻严格早于验证。默认 `time_split_unit` 为 `row`。同一时刻多行时可用 `time_split_unit: "timestamp"`，按唯一时刻整块划分。例：`test_size: 3, gap: 1` 表示验证含三个观测时刻，验证前跳过一个观测时刻。
频率不规则、标签区间跨越切分边界或实体也须隔离时，按业务日历、标签可得时刻和分组结构验证域级切分。仅时间块切分无法核实未来协变量和滞后的可得性。
不把“所有时间数据绝不能随机划分”固化为通用真理：预测目标和数据生成机制决定 validation。

批准前解释选择理由、至少一种备选及其失败条件；时间/组列在参考 baseline 中不作为特征。
