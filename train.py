import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
import numpy as np
from preprocess import load_and_preprocess_data, UrduVocabulary, UrduDataset
from transformer_model import Transformer
import matplotlib.pyplot as plt
from nltk.translate.bleu_score import sentence_bleu
import warnings
warnings.filterwarnings('ignore')

class ChatbotTrainer:
    def __init__(self, config):
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")
        
        # Load and preprocess data
        print("Loading and preprocessing data...")
        self.questions, self.answers = load_and_preprocess_data(config['data_path'])
        
        # Build vocabulary
        print("Building vocabulary...")
        self.vocab = UrduVocabulary()
        all_sentences = self.questions + self.answers
        self.vocab.build_vocab(all_sentences, min_freq=config['min_freq'])
        
        print(f"Vocabulary size: {len(self.vocab)}")
        
        # Create dataset
        dataset = UrduDataset(self.questions, self.answers, self.vocab, config['max_length'])
        
        # Split dataset
        train_size = int(0.8 * len(dataset))
        val_size = int(0.1 * len(dataset))
        test_size = len(dataset) - train_size - val_size
        
        self.train_dataset, self.val_dataset, self.test_dataset = random_split(
            dataset, [train_size, val_size, test_size]
        )
        
        # Create data loaders
        self.train_loader = DataLoader(
            self.train_dataset, batch_size=config['batch_size'], shuffle=True
        )
        self.val_loader = DataLoader(
            self.val_dataset, batch_size=config['batch_size'], shuffle=False
        )
        self.test_loader = DataLoader(
            self.test_dataset, batch_size=config['batch_size'], shuffle=False
        )
        
        # Initialize model
        self.model = Transformer(
            vocab_size=len(self.vocab),
            d_model=config['d_model'],
            num_heads=config['num_heads'],
            num_encoder_layers=config['num_encoder_layers'],
            num_decoder_layers=config['num_decoder_layers'],
            d_ff=config['d_ff'],
            max_seq_length=config['max_length'],
            dropout=config['dropout']
        ).to(self.device)
        
        # Loss and optimizer
        self.criterion = nn.CrossEntropyLoss(ignore_index=self.vocab.word2idx['<pad>'])
        self.optimizer = torch.optim.Adam(
            self.model.parameters(), 
            lr=config['learning_rate'],
            betas=(0.9, 0.98), 
            eps=1e-9
        )
        
        # Training history
        self.train_losses = []
        self.val_losses = []
        self.val_bleu_scores = []
        
        print("Model initialized successfully!")
    
    def train_epoch(self):
        self.model.train()
        total_loss = 0
        
        for batch in self.train_loader:
            input_ids = batch['input_ids'].to(self.device)
            target_ids = batch['target_ids'].to(self.device)
            
            # Prepare input and target for teacher forcing
            decoder_input = target_ids[:, :-1]
            decoder_target = target_ids[:, 1:]
            
            # Generate masks
            src_mask, tgt_mask = self.model.generate_mask(input_ids, decoder_input)
            
            self.optimizer.zero_grad()
            
            # Forward pass
            output, _ = self.model(input_ids, decoder_input, src_mask, tgt_mask)
            
            # Calculate loss
            loss = self.criterion(
                output.contiguous().view(-1, output.size(-1)),
                decoder_target.contiguous().view(-1)
            )
            
            # Backward pass
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()
            
            total_loss += loss.item()
        
        return total_loss / len(self.train_loader)
    
    def validate(self):
        self.model.eval()
        total_loss = 0
        all_predictions = []
        all_targets = []
        
        with torch.no_grad():
            for batch in self.val_loader:
                input_ids = batch['input_ids'].to(self.device)
                target_ids = batch['target_ids'].to(self.device)
                
                decoder_input = target_ids[:, :-1]
                decoder_target = target_ids[:, 1:]
                
                src_mask, tgt_mask = self.model.generate_mask(input_ids, decoder_input)
                
                output, _ = self.model(input_ids, decoder_input, src_mask, tgt_mask)
                
                loss = self.criterion(
                    output.contiguous().view(-1, output.size(-1)),
                    decoder_target.contiguous().view(-1)
                )
                total_loss += loss.item()
                
                # Get predictions for BLEU score
                predictions = torch.argmax(output, dim=-1)
                all_predictions.extend(predictions.cpu().numpy())
                all_targets.extend(decoder_target.cpu().numpy())
        
        # Calculate BLEU score
        bleu_score = self.calculate_bleu(all_predictions, all_targets)
        
        return total_loss / len(self.val_loader), bleu_score
    
    def calculate_bleu(self, predictions, targets):
        total_bleu = 0
        count = 0
        
        for pred, target in zip(predictions, targets):
            # Convert indices to words
            pred_words = []
            for idx in pred:
                if idx == self.vocab.word2idx['<eos>']:
                    break
                if idx not in [self.vocab.word2idx['<pad>'], self.vocab.word2idx['<sos>']]:
                    pred_words.append(self.vocab.idx2word.get(idx, '<unk>'))
            
            target_words = []
            for idx in target:
                if idx == self.vocab.word2idx['<eos>']:
                    break
                if idx not in [self.vocab.word2idx['<pad>'], self.vocab.word2idx['<sos>']]:
                    target_words.append(self.vocab.idx2word.get(idx, '<unk>'))
            
            if len(pred_words) > 0 and len(target_words) > 0:
                total_bleu += sentence_bleu([target_words], pred_words)
                count += 1
        
        return total_bleu / count if count > 0 else 0
    
    def train(self):
        print("Starting training...")
        best_bleu = 0
        
        for epoch in range(self.config['num_epochs']):
            train_loss = self.train_epoch()
            val_loss, bleu_score = self.validate()
            
            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)
            self.val_bleu_scores.append(bleu_score)
            
            print(f"Epoch {epoch+1}/{self.config['num_epochs']}:")
            print(f"  Train Loss: {train_loss:.4f}")
            print(f"  Val Loss: {val_loss:.4f}")
            print(f"  Val BLEU: {bleu_score:.4f}")
            
            # Save best model
            if bleu_score > best_bleu:
                best_bleu = bleu_score
                self.save_model('best_model.pth')
                print("  Saved best model!")
            
            print("-" * 50)
        
        # Save final model
        self.save_model('final_model.pth')
        self.plot_training_history()
    
    def save_model(self, filename):
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'vocab': self.vocab,
            'config': self.config
        }, filename)
    
    def plot_training_history(self):
        plt.figure(figsize=(12, 4))
        
        plt.subplot(1, 2, 1)
        plt.plot(self.train_losses, label='Train Loss')
        plt.plot(self.val_losses, label='Val Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        plt.title('Training and Validation Loss')
        
        plt.subplot(1, 2, 2)
        plt.plot(self.val_bleu_scores, label='Val BLEU', color='green')
        plt.xlabel('Epoch')
        plt.ylabel('BLEU Score')
        plt.legend()
        plt.title('Validation BLEU Score')
        
        plt.tight_layout()
        plt.savefig('training_history.png')
        plt.show()

# Configuration
config = {
    'data_path': 'C:\Users\DELL\Documents\Project_02\data\urdu_conversations.csv',  # Update with your file path
    'd_model': 256,
    'num_heads': 2,
    'num_encoder_layers': 2,
    'num_decoder_layers': 2,
    'd_ff': 512,
    'max_length': 50,
    'batch_size': 32,
    'learning_rate': 0.0001,
    'dropout': 0.1,
    'num_epochs': 50,
    'min_freq': 2
}

if __name__ == "__main__":
    trainer = ChatbotTrainer(config)
    trainer.train()