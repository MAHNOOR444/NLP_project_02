import torch
from nltk.translate.bleu_score import sentence_bleu, corpus_bleu
from nltk.translate.meteor_score import meteor_score
from rouge_score import rouge_scorer
import numpy as np
from torch.nn.functional import softmax

class Evaluator:
    def __init__(self, vocab):
        self.vocab = vocab
        self.scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
    
    def calculate_bleu(self, references, hypotheses):
        """
        Calculate BLEU score
        """
        references = [[ref.split()] for ref in references]
        hypotheses = [hyp.split() for hyp in hypotheses]
        
        return corpus_bleu(references, hypotheses)
    
    def calculate_rouge(self, references, hypotheses):
        """
        Calculate ROUGE scores
        """
        rouge1_scores = []
        rouge2_scores = []
        rougeL_scores = []
        
        for ref, hyp in zip(references, hypotheses):
            scores = self.scorer.score(ref, hyp)
            rouge1_scores.append(scores['rouge1'].fmeasure)
            rouge2_scores.append(scores['rouge2'].fmeasure)
            rougeL_scores.append(scores['rougeL'].fmeasure)
        
        return {
            'rouge1': np.mean(rouge1_scores),
            'rouge2': np.mean(rouge2_scores),
            'rougeL': np.mean(rougeL_scores)
        }
    
    def calculate_chrf(self, references, hypotheses):
        """
        Calculate chrF score
        """
        total_chrf = 0
        count = 0
        
        for ref, hyp in zip(references, hypotheses):
            if len(ref) > 0 and len(hyp) > 0:
                # Simple character-level F1 score approximation
                ref_chars = set(ref)
                hyp_chars = set(hyp)
                
                common_chars = ref_chars.intersection(hyp_chars)
                precision = len(common_chars) / len(hyp_chars) if len(hyp_chars) > 0 else 0
                recall = len(common_chars) / len(ref_chars) if len(ref_chars) > 0 else 0
                
                if precision + recall > 0:
                    f1 = 2 * precision * recall / (precision + recall)
                    total_chrf += f1
                    count += 1
        
        return total_chrf / count if count > 0 else 0
    
    def calculate_perplexity(self, model, dataloader, device):
        """
        Calculate perplexity
        """
        model.eval()
        total_loss = 0
        total_tokens = 0
        
        criterion = torch.nn.CrossEntropyLoss(ignore_index=self.vocab.word2idx['<pad>'])
        
        with torch.no_grad():
            for batch in dataloader:
                input_ids = batch['input_ids'].to(device)
                target_ids = batch['target_ids'].to(device)
                
                decoder_input = target_ids[:, :-1]
                decoder_target = target_ids[:, 1:]
                
                src_mask, tgt_mask = model.generate_mask(input_ids, decoder_input)
                
                output, _ = model(input_ids, decoder_input, src_mask, tgt_mask)
                
                loss = criterion(
                    output.contiguous().view(-1, output.size(-1)),
                    decoder_target.contiguous().view(-1)
                )
                
                total_loss += loss.item() * decoder_target.numel()
                total_tokens += decoder_target.numel()
        
        avg_loss = total_loss / total_tokens
        perplexity = np.exp(avg_loss)
        
        return perplexity
    
    def comprehensive_evaluation(self, model, test_loader, device, num_examples=5):
        """
        Comprehensive evaluation with all metrics
        """
        print("Starting comprehensive evaluation...")
        
        # Calculate perplexity
        perplexity = self.calculate_perplexity(model, test_loader, device)
        print(f"Perplexity: {perplexity:.4f}")
        
        # Calculate other metrics
        all_references = []
        all_hypotheses = []
        
        model.eval()
        with torch.no_grad():
            for i, batch in enumerate(test_loader):
                if i >= 20:  # Use first 20 batches for evaluation
                    break
                    
                input_ids = batch['input_ids'].to(device)
                target_ids = batch['target_ids'].to(device)
                
                # Generate responses
                for j in range(input_ids.size(0)):
                    # Get reference
                    reference = self.vocab.decode(target_ids[j].cpu().numpy())
                    
                    # Generate hypothesis
                    input_text = self.vocab.decode(input_ids[j].cpu().numpy())
                    hypothesis = self.generate_response(model, input_text, device)
                    
                    all_references.append(reference)
                    all_hypotheses.append(hypothesis)
        
        # Calculate metrics
        bleu_score = self.calculate_bleu(all_references, all_hypotheses)
        rouge_scores = self.calculate_rouge(all_references, all_hypotheses)
        chrf_score = self.calculate_chrf(all_references, all_hypotheses)
        
        print(f"BLEU Score: {bleu_score:.4f}")
        print(f"ROUGE-1: {rouge_scores['rouge1']:.4f}")
        print(f"ROUGE-2: {rouge_scores['rouge2']:.4f}")
        print(f"ROUGE-L: {rouge_scores['rougeL']:.4f}")
        print(f"chrF Score: {chrf_score:.4f}")
        
        # Show qualitative examples
        print("\nQualitative Examples:")
        print("-" * 50)
        for i in range(min(num_examples, len(all_references))):
            print(f"Example {i+1}:")
            print(f"Input: {self.vocab.decode(input_ids[i].cpu().numpy())}")
            print(f"Reference: {all_references[i]}")
            print(f"Generated: {all_hypotheses[i]}")
            print("-" * 30)
        
        return {
            'perplexity': perplexity,
            'bleu': bleu_score,
            'rouge1': rouge_scores['rouge1'],
            'rouge2': rouge_scores['rouge2'],
            'rougeL': rouge_scores['rougeL'],
            'chrf': chrf_score
        }
    
    def generate_response(self, model, input_text, device):
        """
        Generate response for single input
        """
        input_ids = torch.tensor([self.vocab.encode(input_text)]).to(device)
        
        # Greedy decoding
        batch_size = input_ids.size(0)
        decoder_input = torch.tensor([[self.vocab.word2idx['<sos>']]] * batch_size).to(device)
        
        src_mask, _ = model.generate_mask(input_ids, decoder_input)
        enc_output = model.encode(input_ids, src_mask)
        
        generated_sequence = []
        
        for _ in range(self.vocab.max_length if hasattr(self.vocab, 'max_length') else 50):
            tgt_mask = model.generate_mask(input_ids, decoder_input)[1]
            
            output, _ = model.decode(decoder_input, enc_output, src_mask, tgt_mask)
            next_token = output[:, -1, :].argmax(dim=-1).unsqueeze(1)
            
            generated_sequence.append(next_token)
            decoder_input = torch.cat([decoder_input, next_token], dim=1)
            
            if next_token.item() == self.vocab.word2idx['<eos>']:
                break
        
        output_ids = torch.cat(generated_sequence, dim=1)
        return self.vocab.decode(output_ids[0].cpu().numpy())