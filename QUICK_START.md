# 实战指南

从[仓库首页](README.md)安装依赖并跑通演示后，按下面步骤接入真实比赛。命令在已激活虚拟环境的仓库根目录执行。也可以让 Codex 使用 `$kaggle-competition` 完成操作和阶段汇报。[Skill 入口](skills/kaggle-competition/SKILL.md)

## 1. 准备比赛材料并审计数据

从官方比赛资料核对赛题、evaluation 和 rules。准备本地 `train.csv`、`test.csv` 和 `sample_submission.csv`。复制 [intake.json 模板](skills/kaggle-competition/assets/intake.json)，根据实际比赛填表。

| 字段 | 填写要点 |
| --- | --- |
| `adapter`、`task`、`metric` | 内置 trainer 用 `tabular`。二分类用 `binary`，指标是 `auc`、`logloss` 或 `accuracy`。回归用 `regression`，指标是 `rmse`、`mae`、`rmse_log` 或 `rmsle`。先核对比赛中的数学定义 |
| `target`、`id_column`、`prediction_column` | 标签字段、字面 ID 字段、提交中的预测字段。预测列不必与训练标签列同名 |
| `brief` | 记录一行数据代表什么、实际预测目标、指标关注哪些误差，以及证据来源 |
| `rules` | 每条记录填写 `value` 和 `source`。本地训练要求 `local_training.value` 为 `allowed` 并附依据。外部数据、权重或联网许可未核实前，保留 `UNKNOWN` 并暂停对应操作 |

许可类字段在核实后填 `allowed`、`forbidden` 或 `not_applicable`。真实项目的 `submission_limit.value` 填有来源的正整数字符串，例如 `"5"`。导出前补全全部规则，且 `licensing.value` 需要明确允许预期用途。

将命令中的赛题链接和输入路径换成实际值。项目目录用于本地生成状态、记录和产物。

```bash
project=projects/my-competition
python tools/kaggle_init.py \
  --project "$project" \
  --competition https://www.kaggle.com/competitions/REAL-SLUG \
  --data /path/to/competition-data \
  --intake /path/to/intake.json
```

输入文件使用其他名称时显式提供 `--train`、`--test`、`--sample-submission`。可用 `--description /path/to/official-description.md` 保留赛题原文。初始化引用现有数据，抽取前 50,000 行作数据审计，并生成 `$project/PROJECT_DASHBOARD.md`、`PROBLEM_BRIEF.md` 与 `DATA_AUDIT.md`。审计反映抽查范围，训练仍读取完整 CSV。

**H1** 核对样本单位、预测时点、指标与规则，进一步查看缺失、重复、目标副本及训练和测试差异。确认后按实际决定填写审批依据。下文 `--evidence` 和 `--interpretation` 中的示例文字均须替换为本次真实判断。

## 2. 确定 validation 并训练 baseline

复制 [validation.json 模板](skills/kaggle-competition/assets/validation.json)，填写选定策略、备选方案、风险和理由。独立样本可考虑 `random`，二分类可考虑 `stratified`。若需要泛化到未见实体，使用 `group` 并填写 `group_column`。需预测未来时用 `temporal` 并填写 `time_column`。同一时间点有多行时可设 `time_split_unit: "timestamp"`，此时 `gap` 和 `test_size` 按不同的时间值计数。缺少日期或标签有跨期窗口时，按真实日历和标签可得时点审查切分。[时间序列与适配说明](skills/kaggle-competition/references/adapters.md)

```bash
reviewer='决定人的姓名或可追溯标识'
python tools/kaggle_workflow.py approve --project "$project" \
  --gate H1 --by "$reviewer" --evidence '已核对的赛题、样本单位与证据'
python tools/kaggle_workflow.py validation --project "$project" \
  --config /path/to/validation.json
```

**H2** 查看 `$project/VALIDATION.md`，确认切分回答了目标测试场景，且折间实体、重复样本和时间边界符合预期。

```bash
python tools/kaggle_workflow.py approve --project "$project" \
  --gate H2 --by "$reviewer" --evidence '实际切分选择、备选与风险判断'
python tools/kaggle_workflow.py baseline --project "$project" --id baseline
python tools/kaggle_workflow.py analyze --project "$project" --id baseline
```

先看 `$project/analysis/baseline/ERROR_ANALYSIS.md`，再看逐折表现、失败样本、与业务约束有关的子群。可在 `analyze` 中用 `--subgroup COLUMN` 指定分析维度。用 `interpret` 保存结果的解释与决定。

```bash
python tools/kaggle_workflow.py interpret --project "$project" --id baseline \
  --interpretation '本次模型表现、关键失败样本和对照证据' --decision keep
```

`--decision` 可选 `keep`、`reject`、`investigate`，由实际证据决定。`investigate` 进入 H5。**H3** 审阅 baseline 和 OOF，随后按实际结论记录决定。

```bash
python tools/kaggle_workflow.py approve --project "$project" \
  --gate H3 --by "$reviewer" --evidence '实际 baseline 审阅与后续决定'
```

## 3. 用假设推动实验

**H4** 先确认实验方向，再为一个具体变化填写 [experiment.json 模板](skills/kaggle-competition/assets/experiment.json)。写明假设、改动、预期收益、成本、风险和当前应做的理由。正式计划绑定当前上下文，每份批准供一次新实验使用。

```bash
python tools/kaggle_workflow.py approve --project "$project" \
  --gate H4 --by "$reviewer" --evidence '实际已确认的实验方向和成本'
python tools/kaggle_workflow.py approve-plan --project "$project" \
  --plan /path/to/experiment.json --by "$reviewer" --evidence '此计划的具体授权记录'
python tools/kaggle_workflow.py experiment --project "$project" \
  --id exp_002 --plan /path/to/experiment.json
python tools/kaggle_workflow.py analyze --project "$project" --id exp_002
```

用相同的验证折比较分数、变化样本与失败模式，再用 `interpret` 记录保留、放弃或进一步调查的原因。发现疑似泄漏或性能异常时用 `alert --reason '具体证据'` 登记 H5。需要持久保存一个知识点时，填 [learning.json 模板](skills/kaggle-competition/assets/learning.json)，执行 `learn --note /path/to/learning.json`。`learner_response` 记录本人实际回答。

## 4. 复核、导出和复盘

选择已标为 `keep` 的实验。下面以选择 baseline 为例。

```bash
python tools/kaggle_workflow.py submit --project "$project" \
  --action prepare --experiment baseline
```

**H7** 审阅 `$project/submission_review.json`、候选 CSV、模型选择理由和比赛规则。明确批准这份文件后执行导出，所得 `submission-approved-<hash>.csv` 放在项目目录，由参赛者自行上传。

```bash
python tools/kaggle_workflow.py approve --project "$project" \
  --gate H7 --by "$reviewer" --evidence '确切文件哈希、比赛规则与人工选择依据'
python tools/kaggle_workflow.py submit --project "$project" --action export
```

已有预测文件可直接用 `check-submission --project "$project" --predictions /path/to/predictions.csv` 校验列、ID 和预测值。真实榜分可用 `lb` 留下成绩及出处。赛后完成实验解释、处理 H5 异常，由参赛者确认 **H8** 的复盘判断，再用下列命令生成项目复盘、可复用知识候选和作品集草稿。

```bash
python tools/kaggle_workflow.py approve --project "$project" \
  --gate H8 --by "$reviewer" --evidence '参赛者确认的复盘与认识'
python tools/kaggle_workflow.py retro --project "$project"
```

## 状态、恢复与参考

| 目标 | 入口 |
| --- | --- |
| 看当前状态 | `status --project "$project"`；在项目目录打开 `PROJECT_DASHBOARD.md` |
| 检查中断 | `doctor --project "$project"`；确认没有正在运行的写入进程后，使用 `doctor --recover` 标记遗留运行，处理 H5，再用 `resume --id ID` 按折恢复 |
| 独立重放模型 | `predict --project "$project" --id ID --output /path/to/replayed.csv`；只使用本工作流产生、来源可信的项目与模型 |
| 比赛侦察和 Notebook 取件 | [官方 Kaggle CLI 接入](skills/kaggle-competition/references/kaggle-cli.md) |
| 审批字段、旧项目迁移和知识升级 | [完整工作流](skills/kaggle-competition/references/full-workflow.md) · [状态与证据细节](skills/kaggle-competition/references/workflow.md) |

`python tools/kaggle_workflow.py COMMAND --help` 查看具体参数。项目文件可能包含原始数据路径、预测值或比赛许可受限的衍生内容，分享前核对比赛规则及文件内容。
