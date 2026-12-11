# Task-specific adapters

Core 始终负责 intake、规则、关卡、实验身份/配置/数据版本、validation 审阅、学习、LB 和复盘。Adapter 只处理输入解释、split 的领域限制、preprocessing/model、metric、预测/提交格式、错误样本呈现。新增 adapter 应复用这些关卡及记录字段，不能复制另一套流程。

## Tabular — executable reference

支持 CSV、单 target、二分类 0/1 或回归，ID 必须唯一且非空，sample_submission 恰好两列（ID、预测），测试与提交 ID 精确对齐。metric 为 auc/logloss/accuracy/rmse/mae/rmse_log/rmsle；实际比赛定义不匹配则停止扩展。

默认 LogisticRegression / Ridge + fold-only median/mode imputation + scaling/one-hot。未知类别忽略，原始类别值不强制按顺序编码。正则化 `regularization` 在分类表示 C（越小越强），回归表示 alpha（越大越强）。这是行为不同的领域参数，不能混用。不会自动装树模型库或跑模型搜索。

审计 shape/dtype/missing/cardinality/duplicates/constant/outliers、目标分布、可疑名字、target exact copy、train-test feature overlap/shift。前 50,000 行不是随机样本；完整数据训练仍可能很大。真正的业务泄漏需人工检验生产逻辑。

正式扩展树模型、特征或 target encoding：给出机制假设，保持 split 一致，fit 仅训练折；target encoding 要训练折内部 OOF，不能将训练标签直接编码给自身。

## Computer Vision — adapter guidance

检查可读文件、尺寸/通道、极少量代表图和异常图；重复哈希及感知近重复、同患者/视频帧/拍摄主体跨折。由 entity/source 定义 split。核实预训练权重许可与规则。augmentation 只用于训练、符合标签不变性；验证和测试变换必须确定。metric/提交可能是 classification、segmentation、detection，不能套用两列 CSV 分类。

错误分析输出原图与真实/预测标签、class confusion、高置信错误、低置信样本和实体子群；限制展示数量。独立完成最小 dataset→trainer→metric→OOF→submission 闭环测试后才宣布 adapter 可执行。

## NLP — guidance, no trainer yet

检查语言、文本长度、空白、重复/近重复文本、共享文档/作者/对话 ID、标注噪声。tokenizer 和 pretrained LM 必须与任务/许可匹配，核对 truncation 的标签损失；不要随意清洗掉大小写、数字或否定。避免文档片段跨折。embedding/cache 的数据范围必须记录。

错误分析按长短文本、否定、语义歧义、来源、语言展示少量原例。解释是否是截断、词义还是标注问题，不能由置信度直接判定。

## Time Series — temporal splitting and forecasting guidance

表格 trainer 提供时间切分。多实体、多步长预测需要按比赛定义实现训练与推理。先定义 horizon、频率、entity、标签可得时间、滚动评估、gap/embargo、未来协变量是否已知。lag/rolling 必须 shift 后计算，并遵守预测时刻信息集；预处理不可看未来。

Core `temporal` 默认按已排序的行切分，遇到同一时刻分居训练与验证会停止。`time_split_unit: "timestamp"` 以不同时间值为单位，同一时刻的全部行同进同出。`test_size` 与 `gap` 按指定单位计数，有缺测日期时需要按实际日历审查。若标签区间会跨边界、需要同实体隔离或依赖 origin 可得的 lag，使用域级切分和 as-of 特征检查。错误分析按 horizon、季节、事件、实体、时间漂移分组；比较朴素 last/seasonal baseline。聚合 metric 权重与比赛一致。

## Multimodal — guidance, no trainer yet

先校验跨模态 ID/label 对齐、缺失模态、共享来源实体；分割单位覆盖所有模态。检查模态时间、预训练数据/权重、许可。优先建立一个被批准的单模态对照，融合有假设并经 H6；不是默认同时跑所有模型。

错误分析按缺失模态、模态冲突、对齐失败、实体/来源；评估各模态增量与失败机制。

## 表格实验扩展

`model` 支持 linear/dummy/random_forest/gradient_boosting，保持共享折和 fold-fit 预处理。树模型用有界 n_estimators/max_depth/min_samples_leaf/learning_rate；无自动搜索。`target_transform` none/log/log1p 在训练折内包裹整条 pipeline，预测返回原始尺度。House Prices 的 rmse_log 使用 log(y)，Store Sales 的 rmsle 使用 log1p(y)，域约束不同。

`feature_module` 是可信项目内 Python 的 `build(frame, variant)`，只作无标签、无拟合的行保持变换；runner 校验 index/schema 并归档源文件。不能借 hook 全数据拟合 target encoding/中位数，也不能读取 test 标签。特征工程如何合理仍须逐项目检查。

`stability --id NAME --models ID... --seeds 42 7 ... [--group-column COLUMN]` 只用于 shuffled tabular split 敏感性；固定模型 seed，所有模型共享每个 seed 的 folds，原始 seed 重用 H2 持久化的折，重新对齐 OOF ID、折号和分数。备选 seed 沿用原切分策略并检查重复/类别。额外 group 对照排除 group 字段，回答未见实体泛化问题。该结果不是置信区间，不适用时间预测。保存 source/plans/folds/OOF。

`predict --id ID --output <project>/final/new.csv` 先校验已完成实验所有产物哈希，再加载可信 fold 模型及归档 feature hook；检查数据、归档模型库版本、schema、ID、预测域及与原 submission 的一致性后写文件。仅生成本地文件，不上传。

`gradient_boosting` 回归支持 `loss: squared_error` 或 `loss: huber`。选择 Huber 时，`alpha` 默认为 `0.9`。沿用同一折划分，只改变假设所需的参数。

## 本地提交检查

`check-submission` 核对测试 ID、模板列与顺序、预测文件宽度/空值和值域。多分类 Accuracy 提供经任务核对的 `--labels`。Digit 的官方测试像素 CSV 没有 ImageId，按其比赛约定显式使用 `--row-number-ids`，从 1 开始对应测试记录。分割、检测、多输出、非 CSV 或代码比赛须使用相应比赛的验证器。
