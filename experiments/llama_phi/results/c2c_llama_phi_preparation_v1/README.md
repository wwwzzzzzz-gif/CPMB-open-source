# C2C Llama → Phi 兼容修改与检查

状态：兼容性检查通过，已按用户确认启动串行正式队列。实时阶段见queue_state.json，日志见queue_logs，最终汇总将写入final_results.json和final_results.md。完整Qasper缓存将在队列轮到该阶段时自动构建。

参考代码：CPMB-0 的969分支，定位提交 dce439d842516b71958714d0cec8857c17079722。独立源码副本在src/cpmb；原有服务器代码、模型和实验产物均保留。

## 实现

1. phi_c2c_compat.py 在Phi原始qkv_proj输出上增加无参数的Q/K/V出口。保留原合并线性层，只计算一次，再按Phi配置切为Q、K、V；C2C在K/V出口进行映射融合，随后拼接回Phi原注意力路径。没有把Llama的KV头数照搬到Phi：发送端K和V各1024维，Phi接收端K和V各3072维。
2. 融合仍是既有legacy_low_rank(rank64)算法；主干冻结，只有C2C融合器可训练，共7,526,406参数。没有新增外部候选读取头。
3. 生成时仅在prefill位置融合，后续单token decode使用正常的过去缓存，避免尺寸不匹配及重复注入。
4. 修复本地Llama tokenizer出现的退化字符offset。只修复C2C的字符对齐，不修改tokenizer文件、token ID或模型输入。在线与离线构包共用修复。
5. 可变选项标签、选择题生成评分及按验证集选best checkpoint使用task_runner.py；默认mode=check，不会训练。长问答使用entry.py加载同一兼容层，再进入现有Qasper训练/评测器。长问答停止符来自Phi原生generation_config；选择题保留此前生成设置。
6. 发送端跳过未使用的LM head，K/V等价检查通过。支持eager/SDPA后端，选择题默认eager、长问答默认SDPA。

## 已实际通过的检查

- checks/unit_checks.json：QKV包装等价、hook可干预、梯度能传播。
- checks/token_alignment.json：英文、多字节字符、空白检查，token ID保留，示例对齐覆盖率100%。
- checks/mcqa_compatibility.json 与 checks/qasper_compatibility.json：关闭注入，包装前后最大logit差0；干预V出口确实改变实际Phi输出。
- checks/mcqa_real_model_preflight.json：冻结主干，融合器梯度非零；关闭融合的候选分数与同prompt的原Phi完全一致，生成路径通过。
- checks/qasper_real_model_preflight.json：答案含EOS损失、非零梯度、生成路径通过；receiver_saw_context=false。
- checks/ARC-C_runner_check.json：五选项独立调试样本通过；不改正式数据。
- checks/cache_equivalence.json：相同两条样本、同一融合权重，在线/离线损失最大差0。

以上是有限检查，不是训练效果、F1或完整数据集的正确性证明。实测这两类小样本检查峰值约23GiB；不代表完整训练显存峰值。

## 待正式启动时完成

run_commands.json保存参数数组；这里没有自动执行训练的脚本。先构建完整Qasper train2590/validation200缓存，再训练；测试和迁移使用验证集选中的Qasper checkpoint。2Wiki/HotpotQA/MuSiQue不在目标数据上重训。正式运行前需按原CPMB同一评分器核对原始答案和alias字段，保留原始预测，不用首行清洗作为主结果。

训练配置是此次准备的3epoch、seed42候选方案，不表示全部逐项复制了历史论文C2C配置。默认按名义16位K/V payload限制：16KiB=4对Llama K/V，32KiB=8对；并未匹配训练参数量/更新数/验证搜索预算。FP16、BF16均为每标量2字节，历史字段名含bf16，但本次实际模型与缓存为FP16。没有测量真实网络序列化传输大小。

这是项目内C2C-style适配，不能仅凭代码名official_mlp认定为官方复现。评测应另外保留相同prompt、相同评分的fusion-disabled控制；它可能与已有不同prompt的No-Comm不完全相同。
