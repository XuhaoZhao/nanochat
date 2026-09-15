# wte 的数学表述与梯度更新

> 日期：2026-09-15
> 背景：`nanochat/gpt.py` 中反向传播会更新 `wte` 表（token embedding）。既然有梯度，它必然以可导的形式出现在损失函数里——本文解释它到底是什么。

## 1. `wte` 的数学身份

`wte` 就是一个可学习参数矩阵：

$$
E = \text{wte.weight} \in \mathbb{R}^{V \times d}
$$

- $V$ = 词表大小（nanochat 里是 32768，见 `nanochat/gpt.py:31` 的 `vocab_size`）
- $d$ = `n_embd`（如 768）

第 $v$ 行 $E_{v,:} \in \mathbb{R}^d$ 就是 token id 为 $v$ 的那个 token 的向量表示。代码位置 `nanochat/gpt.py:172`：

```python
"wte": nn.Embedding(padded_vocab_size, config.n_embd),
```

## 2. 查表 = 一次矩阵乘法，所以可导

前向 `x = self.transformer.wte(idx)`（`nanochat/gpt.py:428`）虽然实现上是查表，
但数学上**完全等价于**输入 one-hot 向量后过一个无偏置线性层：

$$
x_i = E_{t_i,:} = \mathrm{onehot}(t_i)^\top E = \sum_{v=1}^{V} \mathbb{1}[t_i = v] \cdot E_{v,:}
$$

这是 $E$ 的**线性函数**（$E$ 只被乘、被加），所以对 $E$ 处处可导，Jacobian 是一个常数选择矩阵：

$$
\frac{\partial x_i[j]}{\partial E[v,k]} = \mathbb{1}[v = t_i] \cdot \mathbb{1}[j = k]
$$

直觉：embedding 表就是"作用在 one-hot 输入上的第一层权重"——既然线性层可导，它当然可导。

## 3. 梯度长什么样

关键点：**梯度不流经索引，只流经表里的数值**。
token id $t_i$ 是分词器决定的离散常数，训练中不变；被求导的只有 $E$ 的每个元素。

链式法则给出：

$$
\frac{\partial L}{\partial E} = \sum_i \mathrm{onehot}(t_i) \otimes \frac{\partial L}{\partial x_i}
$$

即把每个位置的上游梯度 scatter-add 到 $E$ 的对应行——
**batch 里没出现过的 token，那一行梯度为 0**。

### 最小验证实验

```python
import torch
E = torch.randn(5, 3, requires_grad=True)   # 假装的 wte
x = E[torch.tensor([2, 4])]                 # "查表"
x.sum().backward()
print(E.grad)  # 只有第 2、4 行非零，其余行全 0
```

## 4. 在 nanochat 里的位置

| 事项 | 说明 | 代码位置 |
|------|------|----------|
| untied | `wte` 与 `lm_head` 不共享权重 | `nanochat/gpt.py:6` |
| 初始化 | normal, std=0.8 | `nanochat/gpt.py:218` |
| 优化器 | 归入 AdamW 参数组（Muon 只用于注意力/MLP 矩阵参数） | `nanochat/gpt.py:381-395` |
| 后续链路 | 查表后梯度继续穿过 `norm(x)` 和 smear 层传回 | `nanochat/gpt.py:430` |

## 5. 结论

只要某个量被梯度下降更新，它在损失函数里必然以可导的方式出现。
`wte` 的"可导方式"就是：**把查表理解为 one-hot 矩阵乘法后，它是一个线性算子**。
