import torch
from transformers import GPT2Config, GPT2LMHeadModel

class CipherTokenizer:
    def __init__(self):
        self.chars = "abcdefghijklmnopqrstuvwxyz_"
        self.vocab = {char: i for i, char in enumerate(self.chars)}
        self.vocab['<REC>'] = len(self.vocab)
        self.vocab['<PLAIN>'] = len(self.vocab)
        self.vocab['<PAD>'] = len(self.vocab)
        self.num_offset = len(self.vocab)
        for i in range(1, 201): 
            self.vocab[str(i)] = self.num_offset + i
        self.id_to_vocab = {v: k for k, v in self.vocab.items()}

    def encode_for_inference(self, cipher_nums):
        ids = [self.vocab['<REC>']]
        ids += [self.vocab[str(n)] for n in cipher_nums]
        ids += [self.vocab['<PLAIN>']]
        return ids

def load_model():
    print("Loading model and weights...")
    tokenizer = CipherTokenizer()
    config = GPT2Config(
        vocab_size=len(tokenizer.vocab) + 10,
        n_positions=512,
        n_layer=6,
        n_head=8,
        n_embd=512
    )
    model = GPT2LMHeadModel(config)
    try:
        model.load_state_dict(torch.load("decipher_model.pt", map_location=torch.device('cpu')))
        model.eval()
        print("Model loaded successfully!")
    except FileNotFoundError:
        print("Error: 'decipher_model.pt' not found.")
        return None, None
    return model, tokenizer

def get_recurrence_encoding(cipher_text):
    symbol_to_id = {}
    encoded = []
    next_id = 1
    symbols = cipher_text.split() if ' ' in cipher_text else list(cipher_text)
    for sym in symbols:
        if sym not in symbol_to_id:
            symbol_to_id[sym] = next_id
            next_id += 1
        encoded.append(symbol_to_id[sym])
    return encoded

def start_deciphering():
    model, tokenizer = load_model()
    if model is None: return

    device = torch.device("cpu") 
    model.to(device)

    print("\n--- Decipherment System Ready ---")
    print("Type 'exit' to stop.")

    while True:
        user_input = input("\nEnter Cipher (e.g., '@ # $ @'): ").strip()
        if user_input.lower() == 'exit': break
        if not user_input: continue

        cipher_nums = get_recurrence_encoding(user_input)
        print(f"Recurrence IDs: {cipher_nums}")

        input_ids = tokenizer.encode_for_inference(cipher_nums)
        input_tensor = torch.tensor([input_ids]).to(device)
        target_len = len(cipher_nums)
        
        # Create attention mask to help the model focus on the input sequence
        attention_mask = torch.ones(input_tensor.shape, device=device)

        with torch.no_grad():
            output = model.generate(
                input_tensor,
                attention_mask=attention_mask, # Pass the mask here
                min_new_tokens=target_len,     # Force the model to generate full length
                max_new_tokens=target_len + 5, # Allow a small buffer for safety
                num_beams=5,                   # Search for the most likely sequence
                do_sample=False,               # Disable sampling for deterministic decoding
                pad_token_id=tokenizer.vocab['<PAD>'],
                eos_token_id=tokenizer.vocab['<PAD>'],
                no_repeat_ngram_size=0         # Allow repeated characters (common in ciphers)
            )

        
        generated_ids = output[0][len(input_ids):]
        
        decoded_text = ""
        raw_tokens = [] 
        
        for idx in generated_ids:
            token_id = idx.item()
            char = tokenizer.id_to_vocab.get(token_id, f"[{token_id}]")
            raw_tokens.append(char)
            
            if token_id == tokenizer.vocab['<PAD>']: 
                break
            if char in "abcdefghijklmnopqrstuvwxyz_":
                decoded_text += char

        
        if not decoded_text:
            print(f"Debug (Raw Model Output): {raw_tokens}")
            print("Warning: Model didn't generate any valid letters. Try training more or simplify the cipher.")
        else:
            final_output = decoded_text.replace('_', ' ')
            print(f"Decoded Plaintext: '{decoded_text}'")
            print(f"Final Output: {final_output.strip()}")

if __name__ == "__main__":
    start_deciphering()