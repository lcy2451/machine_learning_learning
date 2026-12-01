import os

# 本机 OpenMP 重复加载问题的临时绕过设置，并未消除底层运行库冲突
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import urllib.request
from pathlib import Path
import zipfile
import collections
import random

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import numpy.linalg as LA
import matplotlib.pyplot as plt

# Read the data into a list of strings.
def read_data(file_path):
    """ Read data into a list of tokens """
    with zipfile.ZipFile(file_path) as f:
        # decode bytes into string
        data = f.read(f.namelist()[0]).decode('utf-8').split()
    return data

def download(file_name, expected_bytes):
    """ Download the dataset text8 if it's not already downloaded """
    local_file_path = os.path.join(DATA_FOLDER, file_name)
    if os.path.exists(local_file_path):
        print("Dataset ready")
        return local_file_path
    file_name, _ = urllib.request.urlretrieve(os.path.join(DOWNLOAD_URL, file_name), local_file_path)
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
        target_batch = np.zeros([batch_size, 1], dtype=np.int32)
        for idx in range(batch_size):
            center_batch[idx], target_batch[idx] = next(single_gen)
        yield center_batch, target_batch

# embedding matrix - hidden layer
class embedding_lookup(nn.Module):
    def __init__(self):
        super(embedding_lookup, self).__init__()
        self.embedding_matrix = nn.Parameter(torch.empty(vocabulary_size, embed_size))
        nn.init.xavier_uniform_(self.embedding_matrix)   # Glorot uniform

    def forward(self, inputs):
        center_words = inputs
        embedding = F.embedding(center_words, self.embedding_matrix)
        return embedding

    def extra_repr(self):
        return 'embedding_matrix: {}'.format(list(self.embedding_matrix.shape))

# context matrix - prediction layer
class nce_loss(nn.Module):
    def __init__(self):
        super(nce_loss, self).__init__()
        self.nce_weight = nn.Parameter(torch.empty(vocabulary_size, embed_size))
        nn.init.trunc_normal_(self.nce_weight, std=1.0/(embed_size ** 0.5))
        self.nce_bias = nn.Parameter(torch.zeros(vocabulary_size))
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

def plot_with_labels(low_dim_embs, labels):
    assert low_dim_embs.shape[0] >= len(labels), 'More labels than embeddings'
    plt.figure(figsize=(11, 11), dpi=150)  # in inches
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

    print("device:", device)

    # Download the data.
    DOWNLOAD_URL = 'http://mattmahoney.net/dc/'
    DATA_FOLDER = Path(__file__).parent.parent / "data"
    FILE_NAME = "text8.zip"
    EXPECTED_BYTES = 31344016

    DATA_FOLDER.mkdir(exist_ok=True)
    file_path = download(FILE_NAME, EXPECTED_BYTES)

    # print("file_path:", file_path)
    vocabulary = read_data(file_path)
    print('Data size', len(vocabulary))
    # Data size 17005207

    print('Vocabulary ', vocabulary[:5])

    """Filling 4 global variables:
    # data_w2id - list of codes (integers from 0 to vocabulary_size-1).
                  This is the original text but words are replaced by their codes
    # count - map of words(strings) to count of occurrences
    # word_to_id - map of words(strings) to their codes(integers)
    # id_to_word - maps codes(integers) to words(strings)
    """

    vocabulary_size = 50000
    word_to_id, id_to_word, count = build_dataset(vocabulary, vocabulary_size)
    data_w2id, count = convert_words_to_id(vocabulary, word_to_id, count)
    # del vocabulary  # reduce memory.

    ## some training settings
    training_steps = 80000
    skip_step = 2000

    ## some hyperparameters
    batch_size = 512
    embed_size = 512
    num_sampled = 256
    learning_rate = 1.0

    ## noise distribution P_noise(w) for NCE: unigram distribution raised to the 3/4 power
    word_count = np.array([c for _, c in count], dtype=np.float64)
    noise_dist = word_count ** 0.75
    noise_dist = torch.tensor(noise_dist / noise_dist.sum(), dtype=torch.float)

    embedding_layer = embedding_lookup().to(device)
    nce_layer = nce_loss().to(device)

    def word2vec(center_words, target_words):
        embedding = embedding_layer(center_words)
        loss = nce_layer((embedding, target_words))
        return loss

    word2vec_parameters = list(embedding_layer.parameters()) + list(nce_layer.parameters())

    print(embedding_layer)
    print(nce_layer)
    print('Total params:', sum(p.numel() for p in word2vec_parameters))
    ## python generator that yields batches of (center_words, target_words)
    batch_gen = batch_generator(data_w2id, 2, batch_size)
    print('Batch size:', batch_size)
    train_loss = []
    optimizer = torch.optim.SGD(word2vec_parameters, lr=learning_rate, momentum=0.1, nesterov=True)

    def train_step(center_words, target_words):
        loss = word2vec(center_words, target_words)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        train_loss.append(loss.item())

    x = []
    y = []
    for step, (center_words, target_words) in enumerate(batch_gen):
        if step == training_steps:
            break
        center_words = torch.from_numpy(center_words).long().to(device)
        target_words = torch.from_numpy(target_words).long().squeeze(1).to(device)
        train_step(center_words, target_words)

        if ((step+1) % skip_step) == 0:
            template = 'Step {:0}, Loss: {:.2f}'
            x.append(step+1)
            y.append(np.mean(train_loss))
            print(template.format(step+1, y[-1]))
            train_loss = []

    plt.xlabel("steps")
    plt.ylabel("loss")
    plt.title("Learning Curve")
    plt.plot(x, y)
    plt.show()

    embedding_matrix = embedding_layer.embedding_matrix.detach().cpu()

    from sklearn.manifold import TSNE

    tsne = TSNE(perplexity=30, n_components=2, init='pca', max_iter=5000, method='exact', learning_rate='auto')
    plot_only = 400
    final_embeddings = embedding_matrix
    low_dim_embs = tsne.fit_transform(final_embeddings[:plot_only, :])
    labels = [id_to_word[i] for i in range(plot_only)]
    plot_with_labels(low_dim_embs, labels)
    plt.show()

    cos_sim('cat', 'dog'), cos_sim('man', 'woman')

    top_k_nearest('england', 5)
    top_k_nearest('rock', 5)