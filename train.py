import json
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import GPT2Config, GPT2LMHeadModel
from torch.optim import AdamW
from tqdm import tqdm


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

    def encode(self, cipher_nums, plain_text):
        ids = [self.vocab['<REC>']]
        ids += [self.vocab[str(n)] for n in cipher_nums]
        ids += [self.vocab['<PLAIN>']]
        ids += [self.vocab[char] for char in plain_text]
        return ids


class DecipherDataset(Dataset):
    def __init__(self, jsonl_file, tokenizer, max_len=350):
        self.data = []
        print(f"Loading data from {jsonl_file}...")
        
        with open(jsonl_file, 'r', encoding='utf-8') as f:
            for line in f:
                self.data.append(json.loads(line))
        
        self.tokenizer = tokenizer
        self.max_len = max_len
        print(f"Successfully loaded {len(self.data)} samples.") 

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        input_ids = self.tokenizer.encode(item['cipher'], item['plain'])
        
        padding_len = self.max_len - len(input_ids)
        if padding_len > 0:
            input_ids += [self.tokenizer.vocab['<PAD>']] * padding_len
        else:
            input_ids = input_ids[:self.max_len]
            
        return torch.tensor(input_ids)

def train():
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
        
    print(f"Using device: {device}") 

    tokenizer = CipherTokenizer()
    dataset = DecipherDataset('data/train_data.jsonl', tokenizer)
    dataloader = DataLoader(dataset, batch_size=32, shuffle=True)

    config = GPT2Config(
        vocab_size=len(tokenizer.vocab) + 10, 
        n_positions=512,
        n_layer=12,      
        n_head=12,
        n_embd=768
    )
    model = GPT2LMHeadModel(config).to(device)

    optimizer = AdamW(model.parameters(), lr=5e-5, weight_decay=0.01)

    print("Starting Training...")
    model.train()
    epochs = 50 
    
    for epoch in range(epochs):
        loop = tqdm(dataloader, leave=True)
        for batch in loop:
            batch = batch.to(device)
            
            outputs = model(batch, labels=batch)
            loss = outputs.loss
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            loop.set_description(f"Epoch [{epoch+1}/{epochs}]")
            loop.set_postfix(loss=loss.item())

    torch.save(model.state_dict(), "decipher_model.pt")
    print("Training Complete! Model saved as 'decipher_model.pt'.") 

if __name__ == "__main__":
    train()