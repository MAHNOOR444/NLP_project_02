import torch
import torch.nn.functional as F
from preprocess import normalize_urdu_text, UrduVocabulary
from transformer_model import Transformer

class UrduChatbot:
    def __init__(self, model_path):
        # Load saved model
        checkpoint = torch.load(model_path, map_location='cpu')
        self.config = checkpoint['config']
        self.vocab = checkpoint['vocab']
        
        # Initialize model
        self.model = Transformer(
            vocab_size=len(self.vocab),
            d_model=self.config['d_model'],
            num_heads=self.config['num_heads'],
            num_encoder_layers=self.config['num_encoder_layers'],
            num_decoder_layers=self.config['num_decoder_layers'],
            d_ff=self.config['d_ff'],
            max_seq_length=self.config['max_length'],
            dropout=0.0  # No dropout during inference
        )
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        
        print("Chatbot loaded successfully!")
        print(f"Vocabulary size: {len(self.vocab)}")
    
    def preprocess_input(self, text):
        """Preprocess input text"""
        text = normalize_urdu_text(text)
        return text
    
    def greedy_decode(self, input_ids, max_length=50):
        """Greedy decoding for inference"""
        batch_size = input_ids.size(0)
        
        # Initialize decoder input with SOS token
        decoder_input = torch.tensor([[self.vocab.word2idx['<sos>']]] * batch_size).to(self.device)
        
        # Generate masks
        src_mask, _ = self.model.generate_mask(input_ids, decoder_input)
        
        # Encode source
        enc_output = self.model.encode(input_ids, src_mask)
        
        generated_sequence = []
        
        for _ in range(max_length):
            tgt_mask = self.model.generate_mask(input_ids, decoder_input)[1]
            
            # Decode
            output, _ = self.model.decode(decoder_input, enc_output, src_mask, tgt_mask)
            
            # Get next token
            next_token = output[:, -1, :].argmax(dim=-1).unsqueeze(1)
            
            # Append to sequence
            generated_sequence.append(next_token)
            decoder_input = torch.cat([decoder_input, next_token], dim=1)
            
            # Stop if EOS token is generated
            if next_token.item() == self.vocab.word2idx['<eos>']:
                break
        
        return torch.cat(generated_sequence, dim=1)
    
    def generate_response(self, input_text, decoding_strategy='greedy'):
        """Generate response for input text"""
        # Preprocess
        input_text = self.preprocess_input(input_text)
        
        # Encode input
        input_ids = torch.tensor([self.vocab.encode(input_text)]).to(self.device)
        
        # Generate response
        if decoding_strategy == 'greedy':
            output_ids = self.greedy_decode(input_ids)
        else:
            output_ids = self.greedy_decode(input_ids)  # Default to greedy
        
        # Decode output
        response = self.vocab.decode(output_ids[0].cpu().numpy())
        
        return response
    
    def chat(self):
        """Interactive chat interface"""
        print("Urdu Chatbot started! Type 'exit' to end the conversation.")
        print("-" * 50)
        
        while True:
            user_input = input("You: ")
            
            if user_input.lower() in ['exit', 'bye', 'خروج']:
                print("Chatbot: خدا حافظ! بات چیت کے لیے شکریہ۔")
                break
            
            response = self.generate_response(user_input)
            print(f"Chatbot: {response}")

# Example usage
if __name__ == "__main__":
    chatbot = UrduChatbot('best_model.pth')
    chatbot.chat()