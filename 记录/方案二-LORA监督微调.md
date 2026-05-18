## MECEC LoRA-SFT 待办流程

### 1. 环境准备

* [x] Clone LLaMA-Factory 官方仓库
* [x] 创建 conda 环境
* [x] 安装 LLaMA-Factory 依赖
* [x] 验证 `llamafactory-cli help` 是否正常
* [x] 先跑通一个官方 example

---

### 2. Base Model 准备

* [x] 在 HuggingFace 下载小型 Qwen 模型
* [x] 保存为本地 HuggingFace 格式目录
* [x] 用 Transformers 测试模型和 tokenizer 能否正常加载
* [x] 记录模型本地路径

---

### 3. 数据清洗

* [x] 准备原始 `train / val / test` 数据
* [x] 删除 train 中 `gpt_label` 为空或异常的样本
* [x] 统一字段格式和文本格式
* [x] 保留 `id / emotion / target_utterance / dialogue_history / gpt_label`
* [ ] 输出 clean 版本数据

---

### 4. 构造 SFT 数据

* [x] 将 train 数据转成 LLaMA-Factory 支持的 Alpaca 或 ShareGPT 格式
* [x] 确定固定输入模板
* [x] 确保训练输出只对应 `gpt_label`
* [x] 生成 `mecec_train_sft.json`
* [x] 可选：生成 `mecec_val_sft.json`

---

### 5. 注册数据集

* [x] 修改 LLaMA-Factory 的 `data/dataset_info.json`
* [x] 注册 `mecec_train`
* [x] 确认文件路径正确
* [x] 确认字段映射正确

---

### 6. 编写训练配置

这些步骤基于WebUI自动构建
* [x] 新建 `mecec_qwen_lora_train.yaml`
* [x] 设置 `model_name_or_path`
* [x] 设置 `dataset`
* [x] 设置 `template: qwen`
* [x] 设置 `stage: sft`
* [x] 设置 `finetuning_type: lora`
* [x] 设置 batch size、学习率、epoch、cutoff_len
* [x] 设置输出目录 `output_dir`

---

### 7. 启动 LoRA-SFT 训练

* [x] 执行 `llamafactory-cli train xxx.yaml`
* [x] 检查 loss 是否正常下降
* [x] 检查训练日志是否正常保存
* [x] 检查 LoRA adapter 是否成功生成
* [x] 记录本次训练配置

---

### 8. Val 推理

* [x] 加载 base model + LoRA adapter
* [x] 用与训练一致的输入模板构造 val 输入
* [x] 批量生成预测结果
* [x] 保存 raw prediction
* [x] 清洗输出，保存 clean prediction

---

### 9. Val 评估

* [x] 计算 ROUGE-1 / ROUGE-2 / ROUGE-L
* [ ] 计算 BERTScore
* [x] 对比当前 retrieval few-shot baseline
* [x] 抽样检查生成质量
* [x] 记录实验结果

---

### 10. Test 推理与提交

* [ ] 选择 val 上最优 adapter
* [ ] 对 test 集批量推理
* [ ] 清洗 test 输出
* [ ] 检查样本数量、顺序和 id 是否一致
* [ ] 生成最终 submission 文件
* [ ] 保存完整实验配置和结果

---

## 📚结果记录

- Dataset split:

[Train.josn](../data/MECEC/processed/train.json):3090 samples →[8:2] split to [train.json](../data/MECEC/sft/mecec_train_alpaca_background.json)(2472 samples)  & [val.json](../data/MECEC/sft/mecec_val_alpaca_background.json)(618 samples)

- Results in Val

| LLM                       | ROUGE-1 | ROUGE-2 | ROUGE-L | BLEU-4 | BERTscore |
| ------------------------- | ------- | ------- | ------- | ------ | --------- |
| Qwen3.5-0.8B-Base         | -       | -       | -       | -      | -         |
| Qwen3.5-0.8B-Base-lora_1  | 56.45   | 33.84   | 52.60   | 49.81  | 71.13     |
| Qwen3.5-0.8B-Base-lora_2  | 56.49   | 33.80   | 52.63   | 49.89  | 71.10     |
| Qwen/Qwen2.5-14B-Instruct |         |         |         |        |           |