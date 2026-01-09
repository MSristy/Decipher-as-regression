import random
import json
import os

def generate_jsonl_data(text, num_samples=50000, length=100):
    output_path = 'data/train_data.jsonl'
    alphabet = 'abcdefghijklmnopqrstuvwxyz_'
    text_len = len(text)
    
   
    if not os.path.exists('data'):
        os.makedirs('data')

    print(f"Generating {num_samples} samples... saving to {output_path}")

    with open(output_path, 'w', encoding='utf-8') as f:
        for i in range(num_samples):
          
            start = random.randint(0, text_len - length - 1)
            plaintext = text[start : start + length]
            
      
            key = {}
           
            symbols = list(range(100, 10000)) 
            random.shuffle(symbols)
            
            for char in alphabet:
                
                num_homophones = random.randint(1, 4)
                key[char] = [symbols.pop() for _ in range(num_homophones)]
            
           
            ciphertext_symbols = [random.choice(key[char]) for char in plaintext]
            
         
            mapping = {}
            encoded = []
            count = 1
            for sym in ciphertext_symbols:
                if sym not in mapping:
                    mapping[sym] = count
                    count += 1
                encoded.append(mapping[sym])
            
            
            record = {"cipher": encoded, "plain": plaintext}
            f.write(json.dumps(record) + '\n')
            
            
            if (i+1) % 5000 == 0:
                print(f"Progress: Generated {i+1} samples...")

    print("Successfully generated 50,000 data samples in JSONL format!")

if __name__ == "__main__":
    try:
      
        with open('cleaned_data.txt', 'r', encoding='utf-8') as f:
            cleaned_text = f.read()
        generate_jsonl_data(cleaned_text)
    except FileNotFoundError:
        print("Error: 'cleaned_data.txt' not found. Please run clean.py first.")