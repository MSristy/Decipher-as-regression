import re

def clean_and_write_directly():
    input_file = 'input.txt'
    output_file = 'cleaned_data.txt'
    
    print("Data cleaning started... Please wait for completion.")
    
    try:
        with open(input_file, 'r', encoding='utf-8', errors='ignore') as infile, \
             open(output_file, 'w', encoding='utf-8') as outfile:
            
            first_word = True
            
            for line in infile:
                # 1. Convert to lowercase and keep only a-z
                line = line.lower()
                clean_line = re.sub(r'[^a-z]', ' ', line)
                
                # 2. Remove extra spaces and extract words
                words = clean_line.split()
                
                # 3. Write each word separated by underscore (_)
                for word in words:
                    if not first_word:
                        outfile.write('_')
                    outfile.write(word)
                    first_word = False
            
        print("\nData cleaned successfully!")
        print(f"Output file: '{output_file}'")
        
    except Exception as e:
        print(f"An error occurred: {e}")

if __name__ == "__main__":
    clean_and_write_directly()
