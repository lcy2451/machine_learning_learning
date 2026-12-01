我们知道，神经网络使用嵌入向量来表示词汇。但这些嵌入从何而来? 
![神经网络使用嵌入向量来表示词汇](神经网络使用嵌入向量来表示词汇.png)
有一些专门的神经网络架构致力于解决这个问题。
![cat](cat.png)
接下来，让我们一起了解一下 Word2Vec 神经网络,它将学习如何将词语表示为高纬向量。
![将词语表示为高纬向量](将词语表示为高纬向量.png)
请记住， 有很多方法可以做到这一点。
所以这只是一个例子。

向任何优秀的神经网络一样， 我们从输入层开始。我们可以在这里使用独热编码。因此， 我们需要为词汇表中的每个单词设置一个输入节点。

我们将这一层与下一层进行全连接，下一层的每个神经元对应目标嵌入空间中的一个维度。

例如， 如果我们想要10维嵌入， 下一层将有10个节点。

这一层通常被称为 “投影层” 或 "嵌入层"。

我们将在这里学习嵌入。<mark>请注意，这一层不需要使用激活函数。。</mark>
![投影](投影.png)
在嵌入层之后，我们可以使用带有激活函数的全连接隐藏层，对数据进行进一步处理

最后，我们的输出层将与我们的输入层具有相同的结构，词汇表中的每个词都对应一个神经元。

这将使用 softmax 函数来归一化我们的输出。 

现在我们有了神经网络，该如何训练它呢？

![神经网络](神经网络.png)

给定一个词， 我们将会长似乎预测哪些词会出现在相同的上下文中。

我们将处理大量文本， 比如古腾堡计划中的每一部英文小说或英文维基百科上的所有文章， 将其转换为输入-输出对。

输入将是文本中的一个词， 而输出， 即我们试图预测的值， 将是同一句子中附近的一个词。

这些输入-输出对被称为 Skip-grams（跳元词对）， 我们生成的 Skip-grams 越多，我们的模型效果就越好。但训练所需的时间也会越长。
![输入-输出对](输入输出对.png)
训练完成后， 网络第一层与第二层之间的权重就是我们的 **嵌入矩阵**。

也就是说， 要找到某个词的嵌入， 只需将该词的所有权重堆叠成一个向量。得到的向量维度会更低。生成的向量维度会更少， 

比我们的独热编码表示更好，并且能够编码有关词汇含义的信息。
![输出嵌入](输出嵌入.png)

这样做的一个结果是，相似的词汇在向量空间中往往彼此更加接近。

例如，帆（sail）和船（ship）的嵌入向量很可能彼此接近，而“如何”（how）的嵌入向量则很可能与它们相距较远。
![词嵌入空间](词嵌入空间.png)
请注意，这个简单的神经网络并未针对性能（Performance）进行优化，训练它需要大量的时间和内存（Memory）。

---

# Contextual Embeddings（上下文嵌入）

word2vec 静态嵌入向量的一个局限是，词语在不同的上下文中可能具有不同的含义。“Yeah”单独出现时是一种意思，但在短语“Yeah, right.”中则表达相反的意思。
“Post”可以表示“邮件”、“投递邮件”、“耳环背扣”、“赛马终点标志”、“后期制作”、“柱子”、“张贴通知”、“派驻警卫或士兵”或“之后”，以及其他可能的含义。

然而，在静态嵌入中，每个词在向量空间中都只由一个点表示，即使这个词可能具有多种含义。

静态嵌入在处理单词 orange 时的局限性：它既可以表示一种颜色（橙色），也可以表示一种水果（橙子）。

由于只有一个静态嵌入向量，在使用 word2vec 数据集训练时，orange 总是会比 juice（果汁）更接近其他颜色词。

上下文嵌入（Contextual Embeddings） 正是为了解决这一局限性而开发的。上下文嵌入允许同一个词拥有多个不同的嵌入表示，
这些嵌入不仅包含词本身的信息，还会结合其周围词语的信息。

对于数据集中每一个包含 orange 的不同句子，orange 都会获得一个不同的嵌入表示。

一些创建上下文嵌入的方法，例如 ELMo，会先获取一个词的静态嵌入，例如句子中某个词对应的 word2vec 向量，
然后通过一个能够结合该词周围词语信息的函数对其进行转换，从而生成上下文嵌入。

虽然上面介绍的模型都是语言模型，但上下文嵌入在其他生成任务中也很有用，例如图像生成。

以一张马的照片为例，如果将像素 RGB 值的嵌入，与表示每个像素位置的位置矩阵，以及对相邻像素进行的某种编码结合起来，就能生成上下文嵌入，
为模型提供比单独使用原始 RGB 值的静态嵌入更多的信息。



---- 
NTHU Word2Vec 课程讲义

神经语言模型是使用神经网络来学习语言规律、预测词语概率的模型。

假设有一句话是  `Can you please come here?`

其中 `Can you please come` 表示 $h$ (History 历史, 也就是前文), 而 `here` 是 $w_t$ (待预测的单词 Word being predicted, 其中 t 表示当前单词在序列中的位置。)

传统神经概率语言模型上使用最大似然原理进行训练，以根据前文单词 $h$ 通过 softmax 函数来估计下一个单词 $w_t$ 概率分布。
换句话说，我们构建了一个<mark>多标签分类模型</mark>，其类别包括词汇表中的所有单词。
![Can you please come](CanYouPleaseCome.png)

神经网络会输出词汇表中所有单词的概率分布，训练的目标是提高真实目标词 here 的预测概率。

经典神经语言模型包含三层：
- Embedding Layer（嵌入层）
- Intermediate Layer(s)（中间层）
- Softmax Layer（Softmax 层）

![经典神经语言模型](经典神经语言模型.png)

这为语言建模提供了一个适当归一化的概率模型。然而，这在计算上是昂贵的，因为计算“softmax”的成本与词汇表中的词数成正比，
而词汇量通常在数十万或数百万的量级。我们在每个训练步骤都需要 softmax 操作来归一化概率分布。这意味着每次更新模型参数之前，
都需要重新计算整个词汇表的概率分布。

![预测邻近单词](预测邻近单词.png)

传统神经语言模型在进行预测时只能看到前文中的词，因为它是根据预测语料库中下一个词的能力来评估的。然而，仅以学习准确的词嵌入为目标的模型则不受此限制。

Word2Vec 是一种计算高效的模型，能够学习词语的向量表示。其目标是将含义相似的词映射到向量空间中彼此相近的位置。

## 为什么要将词表示为向量？

当我们处理词语时，一种直接的方法是将每个词视为离散符号。例如， cat 表示为 2 ， dog 表示为 1 。然而，这些符号不携带任何关于关系的信息，
使我们无法仅根据 1 和 2 来推断猫和狗之间的关系（二者都是四条腿的动物和宠物）。因此，为了成功学习它们之间的关系，我们需要一种更好的表示方法。

将词表示为向量的向量空间模型（VSM）可以帮助克服这些障碍。这基于一个关键观察：语义相似的词通常可以互换。
例如， cat 和 dog 这两个词可能都出现在“___ 是我最喜欢的宠物”这一上下文中。当把 cat 和 dog 输入嵌入网络时，这两个词很可能共享相同或相似的隐藏表示。

##  Skip-Gram 和 CBOW
word2vec 方法有两种变体：
- Skip-Gram
- CBOW

CBOW 利用其邻域（上下文）来预测目标词

![CBOW](CBOW.png)
Skip-Gram 则相反，它根据目标词来预测上下文词
![Skip-Gram](Skip-Gram.png)

下面是CBOW 和 Skip-Gram 的神经网络结构对比图。

左边是 CBOW，右边是 Skip-Gram，两者都由输入层、隐藏层和输出层组成。
![Skip-Gram 和 CBOW](Skip-Gram和CBOW.png)

请注意，上述预测任务仅用于训练词嵌入网络。训练完成后，我们不需要使用整个神经网络，而是取出输入层到隐藏层之间的权重矩阵，即嵌入矩阵（Embedding Matrix）。

使用的数据集是 text8，它是 2006 年 3 月 3 日英文维基百科转储中前 100 MB 的清理文本。虽然 100MB 不足以训练出真正好的词嵌入，
但仍然可以看到一些有趣的关系。按空格分割文本后，可以发现总共有 17,005,207 个词元。

---

# 创建 Skip-gram word2vec 模型

这个类实现的就是前面提到的 Embedding Layer（嵌入层），负责将单词索引转换为词向量。
extra_repr() 是 PyTorch 中 nn.Module 提供的一个方法，用于自定义模型打印时的额外描述信息。
```python
import torch
import torch.nn.functional as F
import torch.nn as nn
# embedding matrix - hidden layer
class EmbeddingLookup(torch.nn.Module):
    def __init__(self, wordsize, embed_size):
        super(EmbeddingLookup, self).__init__()
        
        # 创建嵌入矩阵（Embedding Matrix）
        self.embedding_matrix = torch.nn.Parameter(torch.empty(wordsize, embed_size))
        torch.nn.init.xavier_uniform_(self.embedding_matrix)   # Glorot uniform Glorot 初始化。

    def forward(self, inputs):
        center_words = inputs
        embedding = F.embedding(center_words, self.embedding_matrix)
        return embedding

    def extra_repr(self):
        return 'embedding_matrix: {}'.format(list(self.embedding_matrix.shape))
```

这个 NceLoss 类实现的是 Word2Vec 的预测层（Prediction Layer）和 NCE 损失函数（Noise Contrastive Estimation Loss，噪声对比估计损失）。

这个也是最复杂的

```python
# context matrix - prediction layer
class NceLoss(torch.nn.Module):
    def __init__(self, wordsize, embed_size):
        super(NceLoss, self).__init__()
        # nce_weight 创建上下文权重矩阵（Context Matrix），形状与之前的嵌入矩阵相同，都是 (50000, 512)，但这是两个独立的矩阵。
        self.nce_weight = torch.nn.Parameter(torch.empty(wordsize, embed_size))
        # 使用截断正态分布（Truncated Normal Distribution）初始化权重，与嵌入矩阵使用的 Xavier 初始化不同。
        torch.nn.init.trunc_normal_(self.nce_weight, std=1.0/(embed_size ** 0.5))
        # 创建预测层的偏置（Bias），形状为 (50000,)，每个单词对应一个偏置参数。
        self.nce_bias = torch.nn.Parameter(torch.zeros(wordsize))
        # 注册噪声词的概率分布。register_buffer() 是一个值得学习的新方法，它注册的张量：
        # - 不属于模型的可训练参数。
        # - 会随着模型的 .to(device) 自动移动到对应设备。
        # - 默认会被保存到 state_dict() 中。
        self.register_buffer('noise_dist', noise_dist)   # P_noise(w)

    def forward(self, inputs):
        embedding, target_words = inputs[0], inputs[1]
        # sample k distinct noise words, shared by the whole batch (as tf.nn.nce_loss does)
        
        # 噪声词采样torch.multinomial()（多项式采样）。
        # 它根据给定的权重分布随机抽取索引。
        # self.noise_dist：50000 个单词对应的噪声采样概率。
        # num_sampled = 256：抽取 256 个噪声词。
        # replacement=False：不放回采样，同一次采样不会抽到重复的索引。
        noise_words = torch.multinomial(self.noise_dist, num_sampled, replacement=False)
        # score(w, h) = h . w + b
        # true_score（真实词评分）：计算中心词与真实上下文词之间的匹配程度。
        # noise_score（噪声词评分）：计算中心词与随机采样的噪声词之间的匹配程度。
        true_score = (embedding * self.nce_weight[target_words]).sum(1) + self.nce_bias[target_words]   # [batch_size]
        noise_score = embedding @ self.nce_weight[noise_words].T + self.nce_bias[noise_words]           # [batch_size, k]
        # Q(D=1|w,h) = sigmoid(score - log(expected count of w in the k noise words))
        # with k distinct noise words the expected count is 1 - exp(-k * P_noise(w)):
        # about k * P_noise(w) for rare words, but never larger than 1 for frequent words
        # true_logits 和noise_logits 根据噪声采样概率修正原始评分，得到 Logits。
        true_logits = true_score - torch.log(-torch.expm1(-num_sampled * self.noise_dist[target_words]))
        noise_logits = noise_score - torch.log(-torch.expm1(-num_sampled * self.noise_dist[noise_words]))
        # target words are labeled 1 (D=1), noise words are labeled 0 (D=0)
        
        # 分别计算真实上下文词和噪声词的二分类交叉熵损失。
        true_loss = F.binary_cross_entropy_with_logits(true_logits, torch.ones_like(true_logits), reduction='none')
        noise_loss = F.binary_cross_entropy_with_logits(noise_logits, torch.zeros_like(noise_logits), reduction='none').sum(1)
        loss = torch.mean(true_loss + noise_loss)
        return loss

    def extra_repr(self):
        return 'nce_weight: {}, nce_bias: {}'.format(list(self.nce_weight.shape), list(self.nce_bias.shape))
```

#### Model as a Function（将模型视为函数）

word2vec 这个函数将前面定义的两个网络层组合起来，构成完整的 Word2Vec 训练流程。
```python
def word2vec(embedding_layer:EmbeddingLookup, nce_layer:NceLoss, center_words, target_words):
    embedding = embedding_layer(center_words)
    loss = nce_layer((embedding, target_words))
    return loss
```

模型的损失曲线

![损失曲线](损失曲线.png)
还不错， 训练损失在5.660840左右， 验证损失在5.624713


## 可视化学习到的嵌入
训练完成后，我们可以使用 t-SNE 对学习到的嵌入进行可视化。我们可以看到相似的词彼此靠近。

### 词向量可视化结果能够看出明显的聚类（Clustering）现象

```python
from sklearn.manifold import TSNE

# 提取嵌入矩阵（Embedding Matrix）
embedding_matrix = _embedding_layer.embedding_matrix.detach().cpu()

# 因为我们训练出来的词向量是 512 维的，无法直接进行可视化，所以使用 t-SNE 将其降到二维。
tsne = TSNE(perplexity=30, n_components=2, init='pca', max_iter=5000, method='exact', learning_rate='auto')
# 取出前 400 个单词的嵌入向量，并使用 t-SNE 进行降维。
plot_only = 400
final_embeddings = embedding_matrix
low_dim_embs = tsne.fit_transform(final_embeddings[:plot_only, :])
labels = [id_to_word[i] for i in range(plot_only)]
plot_with_labels(low_dim_embs, labels)
plt.show()
```
![聚类效果](聚类效果.png)

### 余弦相似度（Cosine Similarity）通过计算两个向量夹角的余弦值来衡量它们的相似程度

比如我看猫和狗相似度

```python	
print("猫和狗的相似度 ", cos_sim('cat', 'dog'))
print("男人和女人的相似度 ", cos_sim('man', 'woman'))
# 猫和狗的相似度  0.9951995
# 男人和女人的相似度  0.97008425
```

查询与 england（英格兰）和 rock（岩石／摇滚乐）余弦相似度最高的 5 个单词。
```python
print("england（英格兰）相似度最高的 5 个单词", top_k_nearest('england', 5))
# england（英格兰）相似度最高的 5 个单词
# ---top 5 nearest words of england---
# england
# mexico
# scotland
# spain
# italy
print("rock（岩石／摇滚乐）相似度最高的 5 个单词", top_k_nearest('rock', 5))
# rock（岩石／摇滚乐）相似度最高的 5 个单词
# ---top 5 nearest words of rock---
# rock
# pop
# jazz
# blues
# punk
```

完整代码在:
[word2vec.py](word2vec.py)




---
### 参考
[莎士比亚作品的文本文件](https://storage.googleapis.com/download.tensorflow.org/data/shakespeare.txt)

[TensorFlow Word2Vec 教程](https://www.tensorflow.org/tutorials/text/word2vec?hl=zh-cn)


[NTHU Word2Vec 课程练习](https://nthu-datalab.github.io/ml/labs/10_Word2Vec/10_Word2Vec.html)
[Text8 数据集](https://mattmahoney.net/dc/text8.zip)
