# E016　原生额外循环究竟买回多少真实任务质量

此前的主要量化指标是到 16 或 32 轮教师的 KL。在继续消耗卡时训练新代理前，测清独立实际任务上原生不同深度的差异。测 ARC-Challenge 完整公开测试集的零样本选择题，固定 Huginn，比较 BF16 的 4、8、12、16、24、32 轮。所有深度从同一条真实轨迹取读出，一次前向得到六个预算。所有候选答案共享同一道题的初始潜状态种子，文本编码使用原分词器。此任务只建立深度质量基线。

参考 lm-evaluation-harness 的 ARC 模板，提示为 Question 加题干、换行、Answer，选项文本作为续写。统计各选项续写 token 的总对数似然，同时报告总分最高的准确率和按选项文本字符长度归一化的准确率。逐题保存选择、对错和分数，按题配对估计相对 8、16、32 轮的准确率差区间。记录数据校验和、填充、BOS 方式与实际评估题数。先用第一批核对稀疏读出的分数和原版 Coda 相同，再完成全体。基线表现不代表自由生成和长程数学，后续方法须以实际有深度收益的任务为目标。

[ARC 官方数据](https://huggingface.co/datasets/allenai/ai2_arc) · [评测模板](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/lm_eval/tasks/arc/arc_easy.yaml)
