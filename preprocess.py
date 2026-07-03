import pandas as pd
import re
import numpy as np
from collections import Counter
import torch
from torch.utils.data import Dataset, DataLoader
import torch.nn as nn

def normalize_urdu_text(text):
    """
    Urdu text normalization
    """
    if not isinstance(text, str):
        return ""
    
    # Alef variations to standard Alef
    text = re.sub(r'[آأإ]', 'ا', text)
    
    # Normalize Yeh forms
    text = re.sub(r'[ي]', 'ی', text)  # Arabic Yeh to Urdu Yeh
    
    # Remove diacritics
    text = re.sub(r'[\u064B-\u065F]', '', text)
    
    # Remove extra spaces and clean
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text

def load_and_preprocess_data(file_path):
    """
    Load and preprocess Urdu dataset
    """
    try:
        # Try different file formats
        if file_path.endswith('.json'):
            df = pd.read_json(file_path)
        elif file_path.endswith('.csv'):
            df = pd.read_csv(file_path)
        else:
            # Assume CSV by default
            df = pd.read_csv(file_path)
    except Exception as e:
        print(f"Error loading file: {e}")
        return [], []
    
    # Assuming columns are 'question' and 'answer'
    questions = []
    answers = []
    
    for col in df.columns:
        if 'question' in col.lower() or 'input' in col.lower():
            questions = df[col].tolist()
        elif 'answer' in col.lower() or 'response' in col.lower() or 'target' in col.lower():
            answers = df[col].tolist()
    
    # If specific columns not found, use first two columns
    if not questions or not answers:
        questions = df.iloc[:, 0].tolist()
        answers = df.iloc[:, 1].tolist()
    
    # Normalize text
    questions = [normalize_urdu_text(str(q)) for q in questions]
    answers = [normalize_urdu_text(str(a)) for a in answers]
    
    # Filter empty sequences
    filtered_questions = []
    filtered_answers = []
    
    for q, a in zip(questions, answers):
        if len(q.strip()) > 0 and len(a.strip()) > 0:
            filtered_questions.append(q.strip())
            filtered_answers.append(a.strip())
    
    return filtered_questions, filtered_answers

class UrduVocabulary:
    """
    Vocabulary class for Urdu text
    """
    def __init__(self):
        self.word2idx = {'<pad>': 0, '<sos>': 1, '<eos>': 2, '<unk>': 3}
        self.idx2word = {0: '<pad>', 1: '<sos>', 2: '<eos>', 3: '<unk>'}
        self.word_count = {}
    
    def build_vocab(self, sentences, min_freq=2):
        """
        Build vocabulary from sentences
        """
        word_count = Counter()
        for sentence in sentences:
            words = sentence.split()
            word_count.update(words)
        
        # Add words meeting frequency threshold
        for word, count in word_count.items():
            if count >= min_freq:
                if word not in self.word2idx:
                    idx = len(self.word2idx)
                    self.word2idx[word] = idx
                    self.idx2word[idx] = word
                    self.word_count[word] = count
    
    def encode(self, sentence, max_length=50):
        """
        Encode sentence to indices
        """
        words = sentence.split()
        indices = [self.word2idx.get(word, self.word2idx['<unk>']) for word in words]
        
        # Add SOS and EOS
        indices = [self.word2idx['<sos>']] + indices[:max_length-2] + [self.word2idx['<eos>']]
        
        # Pad to max_length
        if len(indices) < max_length:
            indices += [self.word2idx['<pad>']] * (max_length - len(indices))
        else:
            indices = indices[:max_length]
            indices[-1] = self.word2idx['<eos>']
        
        return indices
    
    def decode(self, indices):
        """
        Decode indices to sentence
        """
        words = []
        for idx in indices:
            if idx == self.word2idx['<eos>']:
                break
            if idx not in [self.word2idx['<pad>'], self.word2idx['<sos>']]:
                words.append(self.idx2word.get(idx, '<unk>'))
        return ' '.join(words)
    
    def __len__(self):
        return len(self.word2idx)

class UrduDataset(Dataset):
    """
    Dataset class for Urdu conversations
    """
    def __init__(self, questions, answers, vocab, max_length=50):
        self.questions = questions
        self.answers = answers
        self.vocab = vocab
        self.max_length = max_length
    
    def __len__(self):
        return len(self.questions)
    
    def __getitem__(self, idx):
        question = self.questions[idx]
        answer = self.answers[idx]
        
        input_ids = self.vocab.encode(question, self.max_length)
        target_ids = self.vocab.encode(answer, self.max_length)
        
        return {
            'input_ids': torch.tensor(input_ids, dtype=torch.long),
            'target_ids': torch.tensor(target_ids, dtype=torch.long)
        }