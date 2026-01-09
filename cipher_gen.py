import random
import json
from collections import Counter

def allocate_homophones(plaintext, num_symbols=60):
   
    n = len(plaintext)
    char_counts = Counter(plaintext)
    y_freq = char_counts.most_common()
    
    sym_per_char = {}
    for char, freq in y_freq:
        char_weight = freq / n
        num_sym = int(char_weight * num_symbols)
        
        sym_per_char[char] = max(1, min(num_sym, 20))
    return sym_per_char

def generate_cipher_data(text, num_samples=200000, length=150):
    dataset = []
    text_len = len(text)
    print(f"Creating cipher data: {num_samples}")

    for i in range(num_samples):
        start = random.randint(0, text_len - length - 1)
        plaintext = text[start : start + length]
        
        
        sym_per_char = allocate_homophones(plaintext)
        symbols_pool = list(range(100, 1000))
        random.shuffle(symbols_pool)
        
        key = {}
        for char, count in sym_per_char.items():
            key[char] = [symbols_pool.pop() for _ in range(count)]
        
        
        ciphertext_symbols = [random.choice(key.get(char, key.get('_', [999]))) for char in plaintext]
        
        # Recurrence Encoding [cite: 109, 110]
        symbol_to_id = {}
        recurrence_encoded = []
        next_id = 1
        for sym in ciphertext_symbols:
            if sym not in symbol_to_id:
                symbol_to_id[sym] = next_id
                next_id += 1
            recurrence_encoded.append(symbol_to_id[sym])
        
        dataset.append({"cipher": recurrence_encoded, "plain": plaintext})

    with open('data/train_data.jsonl', 'w') as f:
        for entry in dataset:
            f.write(json.dumps(entry) + '\n')
    print(f"Saved to data/train_data.jsonl")

if __name__ == "__main__":
    with open('cleaned_data.txt', 'r', encoding='utf-8') as f:
        cleaned_text = f.read()
    generate_cipher_data(cleaned_text)