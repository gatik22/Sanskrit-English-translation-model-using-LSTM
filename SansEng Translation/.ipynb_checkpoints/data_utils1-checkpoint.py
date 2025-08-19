import pickle
from collections import Counter
import glob

def read_sentences(file_path):
    sentences = []
    with open(file_path, 'r', encoding='utf-8') as reader:
        for s in reader:
            sentences.append(s.strip())
    return sentences

def create_dataset(en_sentences, de_sentences):
    en_vocab_dict = Counter(word.strip(',." ;:)(][?!') for sentence in en_sentences for word in sentence.split())
    de_vocab_dict = Counter(word.strip(',." ;:)(][?!') for sentence in de_sentences for word in sentence.split())

    en_vocab = list(map(lambda x: x[0], sorted(en_vocab_dict.items(), key=lambda x: -x[1])))[:20000]
    de_vocab = list(map(lambda x: x[0], sorted(de_vocab_dict.items(), key=lambda x: -x[1])))[:30000]

    en_word2idx = {word: idx+2 for idx, word in enumerate(en_vocab)}
    en_word2idx['<ukn>'] = 0
    en_word2idx['<pad>'] = 1
    en_idx2word = {idx: word for word, idx in en_word2idx.items()}

    de_word2idx = {word: idx+4 for idx, word in enumerate(de_vocab)}
    de_word2idx['<ukn>'] = 0    
    de_word2idx['<go>']  = 1
    de_word2idx['<eos>'] = 2
    de_word2idx['<pad>'] = 3
    de_idx2word = {idx: word for word, idx in de_word2idx.items()}

    X = [[en_word2idx.get(word.strip(',." ;:)(][?!'), 0) for word in sentence.split()] for sentence in en_sentences]
    Y = [[de_word2idx.get(word.strip(',." ;:)(][?!'), 0) for word in sentence.split()] for sentence in de_sentences]

    filtered_X, filtered_Y = [], []
    for x, y in zip(X, Y):
        if abs(len(x) - len(y)) <= 0.3 * min(len(x), len(y)) and len(x) <= 15 and len(y) <= 15:
            filtered_X.append(x)
            filtered_Y.append(y)
    
    return filtered_X, filtered_Y, en_word2idx, en_idx2word, en_vocab, de_word2idx, de_idx2word, de_vocab

def save_dataset(file_path, obj):
    with open(file_path, 'wb') as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)

def main():
    en_files = sorted(glob.glob('*.en'))  # Find all English files
    de_files = sorted(glob.glob('*.san'))  # Find all Sanskrit files
    
    all_en_sentences, all_de_sentences = [], []
    
    for en_file, de_file in zip(en_files, de_files):
        en_sentences = read_sentences(en_file)
        de_sentences = read_sentences(de_file)
        all_en_sentences.extend(en_sentences)
        all_de_sentences.extend(de_sentences)
    
    dataset = create_dataset(all_en_sentences, all_de_sentences)
    save_dataset('dataset.pkl', dataset)
    print(f"Dataset created and saved as dataset.pkl using {len(en_files)} file pairs.")

if __name__ == '__main__':
    main()
