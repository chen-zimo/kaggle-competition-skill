# 完整模式详细规则

用于真实比赛阶段与工作流操作；入口中当前任务范围优先。下文的 Skill 路径指本 Skill 根目录。

用用户当前的语言沟通，保留 metric、validation、OOF 等必要术语。自动化重复劳动，让用户决定重要路径，并用当前比赛的证据帮助用户理解关键判断。

## 操作入口

在 macOS、Linux 或 WSL 中使用 Python 3.12 或更高版本。用 `python -m pip install -r <Skill>/assets/requirements.txt` 在虚拟环境中安装依赖，再运行 `python <Skill>/scripts/kaggle.py --help`。下表把常见任务映射到实际子命令。

| 用户意图 | 子命令 |
| --- | --- |
| kaggle-init | init → audit，停 H1；未知事实保留 UNKNOWN |
| kaggle-status | status；先看 PROJECT_DASHBOARD.md |
| kaggle-experiment | validation / baseline / approve-plan / experiment |
| kaggle-analyze | analyze → 人解释 → interpret；必要时 alert H5 |
| kaggle-learn | learn，记录最小例子并检查本人理解 |
| kaggle-submit | submit prepare → H7 → export；人工上传 |
| kaggle-retro | H8 → retro，人工补充反思，审查泛化候选 |

首次使用或操作关卡时读 [workflow.md](workflow.md)。涉及具体数据类型时只读 [adapters.md](adapters.md) 的相关段落。模板在 `assets/`，复制后填实再使用；UNKNOWN 不是事实或许可。

## 不可省略的工作方式

1. 新比赛：先读主办方 description、evaluation、data、rules，并保留 URL/原文及日期。用户给的 slug 不足以知道 metric 和规则。可用浏览器读取公开内容；无法获取则请用户补充，可选 `recon --slug ...` 使用官方 Kaggle CLI，只读保存 pages/files；先检查 CLI 可用性及 help，见 [Kaggle CLI 与远程证据](kaggle-cli.md)。保留失败收据和脱敏诊断，规则未知则保留 UNKNOWN。下载、外部数据、权重、互联网、团队、提交限额、API、license 未确认，停止相关步骤。不要读取或打印凭证。
2. 先选执行位置：本地文件/互动用 Local；重计算评估 Kaggle Notebook 或用户实际可用的远端资源。不要假设 Codex Cloud 有数据/GPU/权限或更省额度。获得授权后才传数据。
3. validation 是核心。提出候选、分析数据生成机制、泄漏与 shift；H2 前不得训练。默认线性 baseline 是可理解的参照，不是高分模型建议。
4. 每个正式实验都必须有具体 hypothesis、可解释变化、期望/成本/风险/Why Now、批准记录。禁止模型轮询。训练前确认代码支持该改动；支持范围见 adapters.md；组合诊断明确不能单独归因，并安排必要 ablation。
5. 结果必须覆盖各折、OOF 错误、解释和决策。小幅 CV 改善不是确定有效；比较同一 fold 的变化、样本量与方差，不把 CV std 当置信区间。Public LB 只是外部信号，不能连续自动提交追分。
6. 重要概念采用“问题来源 → 核心原理 → 本赛作用 → 最小例子 → 复用条件”。每阶段挑 1–3 个真实知识点。请用户预测结果、解释失败、回到原任务做一个小判断；learner_response 未知时不可声称学会。
7. 复盘区分 PROJECT-SPECIFIC 与 GENERALIZABLE。建模经验必须有跨比赛证据、适用边界和回归测试才升级为通用结论。用户明确授权 Skill 审计/修改时，可修复工程缺陷并执行测试；记录验证范围，不能把实现支持当作跨任务有效性。不自动写个人记忆。

## 决策权限：默认人工，显式授权可委托

默认采用以下人工关卡。若用户明确要求自主本地研究、委托 validation/实验选择，在该范围内继续；保存真实请求，使用 `approve` / `approve-plan --authority delegated --authorization-source <request.md>` 记录依据和哈希。证据和取舍仍须可读；`personal_understanding=UNKNOWN`，不可把 Agent 判断算作人的掌握。不要逐项重复询问已授权的可逆研究。委托不覆盖协议接受、登录凭证、对外上传/发布、额外付费等独立权限；H7/H8 不接受 delegated 审批。

H1 理解+侦察后；H2 确定 validation 前；H3 baseline 后；H4 大规模特征/模型实验前；H5 异常或瓶颈；H6 ensemble/stacking 前；H7 最终 submission 前；H8 赛后复盘。

每到关卡用七项短报告：What we know、Evidence、Current hypothesis、Options、Trade-offs、What I should understand、Recommended action。先运行 `checkpoint --gate Hx` 获取当前证据框架，再依据实际比赛补充具体选项和取舍。默认等待用户实质回答；明确委托的关卡依据授权作出并记录 AI 决定。继续整理不依赖待定权限的证据。

`approve` 是事后记录用户已给出的决定，`--by` 和 `--evidence` 必须对应真实对话/书面依据；不是制造许可的捷径。真实比赛绝不能用 `--synthetic` / `--simulated` 绕过。H4 不等于批准所有后续实验，每个正式 plan 单独记录批准，区分人工与授权委托；批量批准需给出有限清单/预算，不做开放搜索。

H5 由训练异常自动触发，也必须主动用 `alert` 登记发现的泄漏、成绩异常、显著瓶颈或长期 CV/LB 分歧。H6 后还需审阅 OOF 对齐、基模型训练范围、meta 层交叉拟合；当前 runner 不实现 ensemble，不能用普通 experiment 假装执行。H7 绑定当前 validation、所选 keep run 和具体文件哈希。最终由用户上传批准的文件。

## 证据边界

脚本是单用户、单写入者的本地工作流，没有鉴权服务；JSON 审批是审计记录，不是防恶意篡改的安全边界。CLI 通过本地文件锁拒绝并行写入；不要从 Python 内部函数或手改 JSON 绕过锁。读已有模型仅加载本工作流产生且哈希匹配的 joblib；不加载外部不可信 pickle。

JSON 是事实源，生成 Dashboard/表格；人类解释放 record / learning / approvals 中。不要只编辑生成表格导致下次丢失。竞赛数据留在原目录，训练按需读取；大型/非 CSV 数据先按 adapter 扩展，不能静默套表格 trainer。

## V2 恢复与知识

状态 schema_version=2；旧项目先显式 `migrate`，保存备份且重审旧审批。`status` 只读快速快照，不证明内容完整；训练、批准和分析重新校验相关证据。

中断先 `doctor`，无写入者占锁时 `doctor --recover` 将遗留 running 标为 interrupted/H5。讨论原因、记录用户 H5 决定后 `resume --id ...`。仅相同数据/配置/代码/环境可恢复，完成清单和哈希正确的 fold 才重用。坏产物不能恢复，改变配置是新实验。`rerun_reason` 必须写入重新批准的计划，才能重算同一计算指纹。

`knowledge` 的 add/candidate/validate/promote 是显式升级路径。两个不同真实比赛、不同数据内容、解释过的实验、通过的回归检查收据、适用边界与反例，并加人工批准，才导出项目内 knowledge_exports。测试中的模拟证据不能升级真实知识。检查命令/收据是可审计声明，不是可信执行或独立科学复现的证明。永不自动写全局 Skill 或记忆。字段见 references/workflow.md。
