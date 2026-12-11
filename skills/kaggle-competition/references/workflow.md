# Core workflow and record contract

## 状态和证据

`competition.json`：用户/来源事实、rules、文件绝对路径。`state.json`：当前阶段、人工决定（含历史）、learning、LB。`audit.json`：有范围标记的自动观察。`validation.json`：拟议/批准配置。`experiments/<id>/record.json`：唯一实验记录。生成 Markdown 不作第二套数据库。

数据 sha256 + intake + validation 绑定 H1/H2/实验批准。数据/规则/validation 改动后先 audit、重审 H1/H2，旧 run 保留但不进入当前 best CV。全量哈希可靠但大数据会慢。audit 只读有限 CSV 行；训练读全量 CSV，没有 GPU/内存调度。

实验记录 date、git commit/dirty（无 Git=UNKNOWN）、hypothesis、changes、config、validation、CV mean/std、fold scores、runtime、hardware、result、interpretation、decision、notes；保存原始 fold indices、OOF、test predictions、fold models、环境和执行源码快照。CV std 是折间标准差（ddof=0），pooled OOF 另记。temporal 非覆盖初始训练段明确计 coverage。prediction 是折模型 test 平均，不是全量 refit。

不复用 ID 覆盖既有运行；失败 run 留 error 和 runtime，触发 H5。schema_version=2。中断用 doctor --recover 核实并记录 H5；用户确认后显式 resume。完成 fold 有独立 manifest，校验匹配才重用；未完成 fold 重训。配置、数据、环境或代码改变时禁止恢复，需新实验。运行锁拒绝其他 CLI 写入，SIGKILL 后 OS 自动释放锁。每次 attempt 保留状态、耗时和错误。

## 关卡操作

1. init：指定真实资料，自动 audit，停 H1。已有数据可以来自 Kaggle API，可选 recon 薄包装官方 CLI；不接收 token，不执行认证/接受规则/上传。
2. H1：请用户解释预测对象、采样单位、主要疑点；确认后 `approve --gate H1 --by ... --evidence ...`。
3. validation：用户/Agent 填 `assets/validation.json` 的候选、理由、备选和风险，运行 `validation --config ...`；停 H2，选择后 approve H2。
4. baseline：只运行一个可解释参照。先 analyze / interpret 再 approve H3（修改 baseline interpretation 会让绑定旧 baseline 的 H3/H4 失效，须重新审阅）。
5. H4：用户选择有限探索范围。每个 experiment plan 写 hypothesis/changes/expected_gain/cost/risk/why_now，批准 exact plan 后 `experiment`。批准绑定 H4 基准证据、validation 和项目 feature hook 原文哈希，每份批准消费一次。旧的未使用批准须以当前证据重新记录。Expected Gain 可以写“未知幅度，将检验方向”，不可伪造数值。
6. H5：异常用 alert 记录原因，停止训练，比较诊断路径；用户确认处置后 approve H5。相同错误不得自动重试搜索。
7. H6：准备 ensemble 前审阅 OOF 对齐、相关性、多样性、meta-CV、成本/规则。参考 runner 拒绝不支持的 config，不提供 stacking 快捷实现。
8. H7：选择有解释且 decision=keep 的 run，submit prepare 检查当前 data/split 和 artifacts，生成 review；H7 检查实验解释与 keep 决定、运行产物、当前切分及 CSV 哈希，任何变化重新 prepare 并由用户批准后 export，规则来源全部明确才导出。外部规则变化必须核实。无自动上传，也无自动提交循环。
9. H8：用户解释关键实验和判断，再 approve H8、retro。生成事实草稿；个人反思、学习和最终排名不能凭空补齐。人工完善这三个输出，避免重跑覆盖。

所有关卡报告包含七项：已知事实、证据、当前假设、选项、取舍、应理解什么、建议行动。checkpoint 生成框架，Agent 补充与当前赛题有关的选项，不能直接把通用框架当完整判断。`--evidence` 记录真实用户回答及对话引用，不是把“Agent 推荐”当同意。

## 学习、分析和下一步

analyze 使用 OOF 而非训练预测：二分类 FP/FN、高置信错误，回归 residual quantiles/largest residuals，可选最多 50 个 subgroup。hard_samples.csv 可回查原始行。自动候选最多两条，按真实误差证据排序；它们是诊断建议，尚未具体化的变量/机制必须经人工解释后写正式计划。

每次 learn 输入 `assets/learning.json`，保留 learner_response=UNKNOWN 直到用户解释或完成最小迁移。不要预填整本教材。结论里区分 AI 执行、人做判断、尚未确认理解。

LB 手动录入 score + submission reference；只比较相同 validation token。CV↑LB↑是一致线索；CV↑LB↓检查 split/噪声/shift；CV↓LB↑可能 public overfit。连续两次相反方向自动 H5；单次异常也可由 Agent 主动 alert。箭头表示“更好”，loss 越低越好。

## 持续进化

retro 自动整理已记录事实与 learn 候选，不自动修改 Skill。复用代码从版本化脚本和 run/source 开始；先剥离项目常量、记录适用边界和反例、验证新数据任务，再提交小 diff。比赛专有列名、特征阈值、榜分留在比赛目录。

## 执行边界

审批记录依靠可信协作，不能抵御用户/Agent 直接改 JSON。没有 OS 层签名、权限服务器、任务队列、数据库。少量脚本便于检查和维护。仅本地模型执行，不调用 LLM API；没有额外推理凭证。

## V2 数据契约与升级命令

validation 命令预检后保存 validation_folds.json：原始字符串 IDs、每折 train/valid indices、数据内容哈希、验证配置。H2 复核资产；H3/H4 必须绑定当前 context/validation 的完成 baseline、分析文件及人工解释。解释变化会使旧 H3/H4 过期。

计算 fingerprint 包含数据内容、实际 folds、标准化配置、metric/target/ID、Python/依赖/平台和 runner 源码；不包含 hypothesis 措辞。重复计算显示旧 ID/status/decision，检查已证伪方向；重新运行需重新批准带 rerun_reason 的计划。代码任一模块改变会保守地改变身份，这是第一轮边界。

规则 value 必须为字符串，不能用 null/布尔冒充已知。许可字段 local_training/external_data/pretrained_weights/internet/api/licensing 使用 allowed/forbidden/not_applicable/UNKNOWN。team 写有依据的实际组队约束；submission_limit 写有来源的正整数字符串。训练只要求 local_training=allowed；当前 trainer 不使用额外数据、预训练或网络。最终 export 要求各规则已知，licensing=allowed；未来增加资源时必须增加相应规则检查。

知识命令形式：`knowledge --project PATH --action ACTION --note JSON`；promote 另需真实 `--by/--evidence`。

| ACTION | note 字段 | 门槛 |
| --- | --- | --- |
| add | id, claim, scope, counterevidence, experiment | 当前项目已解释且产物校验通过的实验 |
| candidate | id, applicability, falsifier, regression_check | 明确适用边界、可证伪条件和检查设计 |
| validate | id, project, experiment, outcome, supports (boolean), regression_artifact | project 指证据项目；实验被解释，数据未变；回归收据在该目录内 |
| promote | id | 至少两个不同真实比赛/数据的支持证据；哈希重新校验；人工批准 |

回归收据 JSON 最少包含 `status: "passed"`、`command`、`result`；由实际运行检查后保存，不得编造。证据为负则回到 candidate，不能升级。导出仅在项目 knowledge_exports；安装进 Skill 仍需另行审阅具体 diff。当前不提供自动撤回已导出知识的传播追踪。

多文件不是数据库事务：进程异常可留下未完成状态；doctor 根据实验记录与 manifest 诊断。内容哈希不是防恶意篡改签名；保持可信协作和原始数据可用。仅已测试的 macOS/Python 环境得到本轮执行验证。

## 显式委托的自主本地研究

用户可委托 H1–H6 内建模/验证/有限实验选择。每个审批保存 authority=delegated、真实请求文件路径及内容哈希、personal_understanding=UNKNOWN；默认 authority=human 保持原行为。委托必须来自当前用户，不能由脚本文件自行产生。具体 Decision Point 保留 evidence/options/risk/AI decision。H7/H8 仍需具体人工决定；协议接受及外部操作另外确认。

自主不等于免除异常检查：发现 leakage/损坏/配置冲突仍 alert H5；授权覆盖的可逆修复可自行诊断、测试、记录后继续。科学经验与工程支持分开，AI 复盘不代表用户亲自理解。

## 兼容运行与恢复

已有 validation 未指定 `time_split_unit` 时保留原按行语义与持久化折，新增时间块需要重新发起 H2。时间块 `gap` 或 `test_size` 的数值是观察到的时刻数。

旧 H7 review 缺少选择记录摘要，仍可作为历史证据，导出前重新 prepare 和 H7。升级改变通用 runner 的计算指纹，已完成报告和可信模型可校验/重放；暂停的旧 run 使用对应归档环境/源码恢复，或经 H5 检查后以新 ID 执行。当前 `doctor` 会报告无 record 的目录和遗留的研究账本。保留原目录诊断，Core 恢复只复用完整且身份一致的折。
