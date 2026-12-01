import collections
import os
import random
import zipfile
from pathlib import Path
import urllib.request

import torch
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
import numpy as np
import numpy.linalg as LA
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt


# Read the data into a list of strings.
def read_data(file_path):
    """ Read data into a list of tokens """
    with zipfile.ZipFile(file_path) as f:
        # decode bytes into string
        data = f.read(f.namelist()[0]).decode('utf-8').split()
    return data

def download(local_file_path, expected_bytes):
    """ Download the dataset text8 if it's not already downloaded """
    if local_file_path.exists():
        print("Dataset ready")
        return local_file_path
    file_name, _ = urllib.request.urlretrieve(local_file_path, local_file_path.parent)
    file_stat = os.stat(local_file_path)
    if file_stat.st_size == expected_bytes:
        print('Successfully downloaded the file', file_name)
    else:
        raise Exception(
            'File ' + file_name +
            ' might be corrupted. You should try downloading it with a browser.')
    return local_file_path

# Build the dictionary and replace rare words with UNK token.
def build_dataset(words, n_words):
    """ Create two dictionaries and count of occuring words
        - word_to_id: map of words to their codes
        - id_to_word: maps codes to words (inverse word_to_id)
        - count: map of words to count of occurrences
    """
    # map unknown words to -1
    # UNK 是未知词 用 -1占用着
    count = [['UNK', -1]]
    # 词汇中单词出现的次数
    count.extend(collections.Counter(words).most_common(n_words - 1))

    # word_to_id, 用于建立单词到整数索引的映射关系。
    word_to_id = dict() # (word, id)
    # record word id
    for word, _ in count:
        word_to_id[word] = len(word_to_id)

    # id_to_word 与 word_to_id 正好相反，用于建立整数索引到单词的映射关系。
    id_to_word = dict(zip(word_to_id.values(), word_to_id.keys())) # (id, word)
    return word_to_id, id_to_word, count

def convert_words_to_id(words, dictionary, count):
    """ Replace each word in the dataset with its index in the dictionary """
    data_w2id = []
    unk_count = 0
    for word in words:
        # return 0 if word is not in dictionary
        index = dictionary.get(word, 0)
        if index == 0:
            unk_count += 1
        data_w2id.append(index)
    count[0][1] = unk_count
    return data_w2id, count

# embedding matrix - hidden layer
class EmbeddingLookup(torch.nn.Module):
    def __init__(self, wordsize, embed_size):
        super(EmbeddingLookup, self).__init__()
        self.embedding_matrix = torch.nn.Parameter(torch.empty(wordsize, embed_size))
        torch.nn.init.xavier_uniform_(self.embedding_matrix)   # Glorot uniform

    def forward(self, inputs):
        center_words = inputs
        embedding = F.embedding(center_words, self.embedding_matrix)
        return embedding

    def extra_repr(self):
        return 'embedding_matrix: {}'.format(list(self.embedding_matrix.shape))

# context matrix - prediction layer
class NceLoss(torch.nn.Module):
    def __init__(self, wordsize, embed_size):
        super(NceLoss, self).__init__()
        self.nce_weight = torch.nn.Parameter(torch.empty(wordsize, embed_size))
        torch.nn.init.trunc_normal_(self.nce_weight, std=1.0/(embed_size ** 0.5))
        self.nce_bias = torch.nn.Parameter(torch.zeros(wordsize))
        self.register_buffer('noise_dist', noise_dist)   # P_noise(w)

    def forward(self, inputs):
        embedding, target_words = inputs[0], inputs[1]
        # sample k distinct noise words, shared by the whole batch (as tf.nn.nce_loss does)
        noise_words = torch.multinomial(self.noise_dist, num_sampled, replacement=False)
        # score(w, h) = h . w + b
        true_score = (embedding * self.nce_weight[target_words]).sum(1) + self.nce_bias[target_words]   # [batch_size]
        noise_score = embedding @ self.nce_weight[noise_words].T + self.nce_bias[noise_words]           # [batch_size, k]
        # Q(D=1|w,h) = sigmoid(score - log(expected count of w in the k noise words))
        # with k distinct noise words the expected count is 1 - exp(-k * P_noise(w)):
        # about k * P_noise(w) for rare words, but never larger than 1 for frequent words
        true_logits = true_score - torch.log(-torch.expm1(-num_sampled * self.noise_dist[target_words]))
        noise_logits = noise_score - torch.log(-torch.expm1(-num_sampled * self.noise_dist[noise_words]))
        # target words are labeled 1 (D=1), noise words are labeled 0 (D=0)
        true_loss = F.binary_cross_entropy_with_logits(true_logits, torch.ones_like(true_logits), reduction='none')
        noise_loss = F.binary_cross_entropy_with_logits(noise_logits, torch.zeros_like(noise_logits), reduction='none').sum(1)
        loss = torch.mean(true_loss + noise_loss)
        return loss

    def extra_repr(self):
        return 'nce_weight: {}, nce_bias: {}'.format(list(self.nce_weight.shape), list(self.nce_bias.shape))

def word2vec(embedding_layer:EmbeddingLookup, nce_layer:NceLoss, center_words, target_words):
    embedding = embedding_layer(center_words)
    loss = nce_layer((embedding, target_words))
    return loss

# utility function
def generate_sample(center_words, context_window_size):
    """ Form training pairs according to the skip-gram model. """
    for idx, center in enumerate(center_words):
        context = random.randint(1, context_window_size)
        # get a random target before the center word
        for target in center_words[max(0, idx - context) : idx]:
            yield center, target
        # get a random target after the center word
        for target in center_words[idx + 1 : idx + context + 1]:
            yield center, target

def batch_generator(data, skip_window, batch_size):
    """ Group a numeric stream into batches and yield them as Numpy arrays. """
    single_gen = generate_sample(data, skip_window)

    while True:
        center_batch = np.zeros(batch_size, dtype=np.int32)
        target_batch = np.zeros(batch_size, dtype=np.int32)
        for idx in range(batch_size):
            center_batch[idx], target_batch[idx] = next(single_gen)
        yield center_batch, target_batch

def train(embedding_layer:EmbeddingLookup, nce_layer:NceLoss, train_loader:DataLoader, skip_step):
    train_loss = 0
    size = len(train_loader.dataset)
    embedding_layer.train()
    nce_layer.train()
    for batch, (x_batch, y_batch) in enumerate(train_loader):
        x_batch, y_batch = x_batch.to(device), y_batch.to(device)
        loss = word2vec(embedding_layer, nce_layer, x_batch, y_batch)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        train_loss += loss.item()

        if ((batch + 1) % skip_step) == 0:
            loss, current = loss.item(), min((batch + 1) * train_loader.batch_size, size)
            print(f"loss: {loss:>7f}  [{current:>5d}/{size:>5d}]")

    train_loss /= len(train_loader)
    return train_loss

def test(embedding_layer:EmbeddingLookup, nce_layer:NceLoss, test_load:DataLoader):
    num_batches = len(test_load)
    embedding_layer.eval()
    nce_layer.eval()
    test_loss = 0
    with torch.no_grad():
        for x_batch, y_batch in test_load:
            x_batch, y_batch = x_batch.to(device), y_batch.to(device)
            loss = word2vec(embedding_layer, nce_layer, x_batch, y_batch)
            test_loss += loss.item()
    test_loss /= num_batches
    print(f"Test Error: \n , Avg loss: {test_loss:>8f} \n")

    return test_loss

def plot_with_labels(low_dim_embs, labels):
    assert low_dim_embs.shape[0] >= len(labels), 'More labels than embeddings'
    plt.figure(figsize=(18, 18), dpi=150)  # in inches
    for i, label in enumerate(labels):
        x, y = low_dim_embs[i, :]
        plt.scatter(x, y)
        plt.annotate(
            label,
            xy=(x, y),
            xytext=(5, 2),
            textcoords='offset points',
            ha='right',
            va='bottom')

# handy method for calculating the similarity between 2 word
def cos_sim(word1, word2):
    id1 = word_to_id[word1]
    id2 = word_to_id[word2]

    vec1 = embedding_matrix[id1].numpy()
    vec2 = embedding_matrix[id2].numpy()

    return np.dot(vec1, vec2) / (LA.norm(vec1) * LA.norm(vec2))

def top_k_nearest(word, k):
    vec = embedding_matrix[word_to_id[word]].numpy()

    # calaulate cosine similarity  of `vec` and all other vocabularies
    dot = np.dot(embedding_matrix.numpy(), vec)
    embedding_norm = LA.norm(embedding_matrix.numpy(), axis=-1)
    vec_norm = LA.norm(vec)
    norm_product = embedding_norm * vec_norm
    cos_sim = dot / norm_product

    # print out top k nearest words
    indices = np.argsort(cos_sim)[::-1][:k]
    print('---top {} nearest words of {}---'.format(k, word))
    for idx in indices:
        print(id_to_word[idx])
    print('\n')

if __name__ == '__main__':
    device:torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Download the data.
    DOWNLOAD_URL = 'http://mattmahoney.net/dc/'
    DATA_FOLDER = Path(__file__).parent.parent / "data"
    FILE_NAME = "text8.zip"
    EXPECTED_BYTES = 31344016

    DATA_FOLDER.mkdir(exist_ok=True)
    file_path = download(DATA_FOLDER / FILE_NAME, EXPECTED_BYTES)

    # Corpus（语料）
    words = read_data(file_path)

    words_size = 50000
    word_to_id, id_to_word, count = build_dataset(words, words_size)
    data_w2id, count = convert_words_to_id(words, word_to_id, count)

    del words  # reduce memory.

    ## some training settings
    training_steps = 80000
    _skip_step = 2000

    ## some hyperparameters
    _batch_size = _embed_size = 512
    num_sampled = 256
    learning_rate = 0.1
    _epoch = 10

    ## noise distribution P_noise(w) for NCE: unigram distribution raised to the 3/4 power
    word_count = np.array([c for _, c in count], dtype=np.float64)
    noise_dist = word_count ** 0.75
    noise_dist = torch.tensor(noise_dist / noise_dist.sum(), dtype=torch.float)

    _embedding_layer = EmbeddingLookup(words_size, _embed_size).to(device)
    _nce_layer = NceLoss(words_size, _embed_size).to(device)

    word2vec_parameters = list(_embedding_layer.parameters()) + list(_nce_layer.parameters())

    print(_embedding_layer)
    print(_nce_layer)
    print('Total params:', sum(p.numel() for p in word2vec_parameters))

    _x = []
    _y = []
    batch_gen = batch_generator(data_w2id, 2, _batch_size)
    for i in range (training_steps):
        center_batch, target_batch = next(batch_gen)
        _x.extend(center_batch.tolist())
        _y.extend(target_batch.tolist())


    # 划分训练集和验证集以及测试集
    x_train, x_temp, y_train, y_temp = train_test_split(_x, _y, train_size=0.8, test_size=0.2, random_state=42,
                                                        shuffle=True)
    x_val, x_test, y_val, y_test = train_test_split(x_temp, y_temp, train_size=0.5, random_state=42, shuffle=True)

    _x_train_torch = torch.tensor(x_train, dtype=torch.long)
    _y_train_torch = torch.tensor(y_train, dtype=torch.long)

    _x_val_torch = torch.tensor(x_val, dtype=torch.long)
    _y_val_torch = torch.tensor(y_val, dtype=torch.long)

    _x_test_torch = torch.tensor(x_test, dtype=torch.long)
    _y_test_torch = torch.tensor(y_test, dtype=torch.long)

    _train_dataset = TensorDataset(_x_train_torch, _y_train_torch)
    _val_dataset = TensorDataset(_x_val_torch, _y_val_torch)
    _test_dataset = TensorDataset(_x_test_torch, _y_test_torch)

    _train_loader = DataLoader(_train_dataset, batch_size=_batch_size, shuffle=True)
    _val_loader = DataLoader(_val_dataset, batch_size=_batch_size, shuffle=False)
    _test_loader = DataLoader(_test_dataset, batch_size=_batch_size, shuffle=False)

    optimizer = torch.optim.SGD(word2vec_parameters, lr=learning_rate, momentum=0.1, nesterov=True)

    _loss_on_trainings = []
    _loss_on_validations = []

    for epoch in range(_epoch):
        print(f"Epoch {epoch + 1}\n-------------------------------")
        _loss_on_trainings.append(
            train(_embedding_layer, _nce_layer, _train_loader, _skip_step))

        _loss_on_validations.append(test(_embedding_layer, _nce_layer, _val_loader))

    plt.xlabel("steps")
    plt.ylabel("loss")
    plt.title("Learning Curve")
    plt.plot(_loss_on_trainings, label="Training loss")
    plt.plot(_loss_on_validations, label="Validation loss")
    plt.show()

    embedding_matrix = _embedding_layer.embedding_matrix.detach().cpu()

    from sklearn.manifold import TSNE

    tsne = TSNE(perplexity=30, n_components=2, init='pca', max_iter=5000, method='exact', learning_rate='auto')
    plot_only = 400
    final_embeddings = embedding_matrix
    low_dim_embs = tsne.fit_transform(final_embeddings[:plot_only, :])
    labels = [id_to_word[i] for i in range(plot_only)]
    plot_with_labels(low_dim_embs, labels)
    plt.show()

    print("猫和狗的相似度 ", cos_sim('cat', 'dog'))
    print("男人和女人的相似度 ", cos_sim('man', 'woman'))

    print("england（英格兰）相似度最高的 5 个单词", )
    top_k_nearest('england', 5)
    print("-"*20)
    print("rock（岩石／摇滚乐）相似度最高的 5 个单词", )
    top_k_nearest('rock', 5)
    print("-" * 20)