import os
import csv
import re
import random
import json
import pickle
from collections import Counter
from pathlib import Path

# Set random seed
random.seed(42)

def load_synthetic_data():
    """Load synthetic error pairs from CSV."""
    csv_path = "./data/synthetic_errors/train/synthetic_errors.csv"
    pairs = []
    
    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            pairs.append({
                'erroneous': row['erroneous'],
                'correct': row['correct']
            })
    
    print(f"✅ Loaded {len(pairs)} synthetic error pairs")
    return pairs

def tokenize_text(text):
    """Simple tokenization (words and punctuation)."""
    # Add spaces around punctuation
    text = re.sub(r'([.,!?;:()"\'`])', r' \1 ', text)
    # Remove extra spaces
    text = re.sub(r'\s+', ' ', text)
    return text.strip().split()

def build_vocab(pairs):
    """Build vocabulary from training data."""
    vocab = set()
    
    for pair in pairs:
        # Add tokens from erroneous and correct sentences
        err_tokens = tokenize_text(pair['erroneous'])
        cor_tokens = tokenize_text(pair['correct'])
        vocab.update(err_tokens)
        vocab.update(cor_tokens)
    
    # Add special tokens
    vocab.add('<PAD>')
    vocab.add('<UNK>')
    
    # Create word-to-id mapping
    word2idx = {word: idx for idx, word in enumerate(vocab)}
    idx2word = {idx: word for word, idx in word2idx.items()}
    
    print(f"✅ Vocabulary size: {len(vocab)}")
    return word2idx, idx2word

def compute_edit_operations(erroneous, correct):
    """Compute edit operations between erroneous and correct sentences."""
    err_tokens = tokenize_text(erroneous)
    cor_tokens = tokenize_text(correct)
    
    # Simple alignment using edit distance
    operations = []
    i, j = 0, 0
    
    while i < len(err_tokens) or j < len(cor_tokens):
        if i < len(err_tokens) and j < len(cor_tokens) and err_tokens[i] == cor_tokens[j]:
            operations.append(('KEEP', err_tokens[i]))
            i += 1
            j += 1
        elif j < len(cor_tokens) and (i >= len(err_tokens) or cor_tokens[j] not in err_tokens):
            operations.append(('INSERT', cor_tokens[j]))
            j += 1
        elif i < len(err_tokens) and (j >= len(cor_tokens) or err_tokens[i] not in cor_tokens):
            operations.append(('DELETE', err_tokens[i]))
            i += 1
        else:
            # Replacement
            if i < len(err_tokens) and j < len(cor_tokens):
                operations.append(('REPLACE', err_tokens[i], cor_tokens[j]))
                i += 1
                j += 1
            elif i < len(err_tokens):
                operations.append(('DELETE', err_tokens[i]))
                i += 1
            elif j < len(cor_tokens):
                operations.append(('INSERT', cor_tokens[j]))
                j += 1
    
    return operations

def build_training_data(pairs, word2idx):
    """Build training data for sequence tagging."""
    training_data = []
    tag_counter = Counter()
    
    for pair in pairs:
        operations = compute_edit_operations(pair['erroneous'], pair['correct'])
        
        # Convert to token IDs and tags
        tokens = tokenize_text(pair['erroneous'])
        token_ids = [word2idx.get(token, word2idx['<UNK>']) for token in tokens]
        tags = []
        
        # Map operations to tags
        tag_map = {}
        for op in operations:
            if op[0] == 'KEEP':
                tag_map[op[1]] = 'KEEP'
            elif op[0] == 'INSERT':
                pass  # Insertions handled separately
            elif op[0] == 'DELETE':
                if op[1] in tag_map:
                    tag_map[op[1]] = 'DELETE'
                else:
                    tag_map[op[1]] = 'DELETE'
            elif op[0] == 'REPLACE':
                if op[1] in tag_map:
                    tag_map[op[1]] = f'REPLACE_{op[2]}'
                else:
                    tag_map[op[1]] = f'REPLACE_{op[2]}'
        
        # Build tags for each token
        for token in tokens:
            if token in tag_map:
                tags.append(tag_map[token])
                tag_counter[tag_map[token]] += 1
            else:
                tags.append('KEEP')
                tag_counter['KEEP'] += 1
        
        training_data.append({
            'tokens': tokens,
            'token_ids': token_ids,
            'tags': tags,
            'erroneous': pair['erroneous'],
            'correct': pair['correct']
        })
    
    # Print tag distribution
    print(f"\n📊 Tag Distribution:")
    total = sum(tag_counter.values())
    for tag, count in tag_counter.most_common():
        print(f"   {tag}: {count} ({count/total*100:.1f}%)")
    
    return training_data

def save_training_data(training_data, word2idx, idx2word):
    """Save training data and vocab for later use."""
    # Create output directory
    os.makedirs("./data/model_data/", exist_ok=True)
    
    # Save training data
    with open("./data/model_data/training_data.json", 'w', encoding='utf-8') as f:
        json.dump(training_data, f, ensure_ascii=False, indent=2)
    
    # Save vocab
    with open("./data/model_data/vocab.pkl", 'wb') as f:
        pickle.dump({'word2idx': word2idx, 'idx2word': idx2word}, f)
    
    print(f"\n✅ Training data saved to: ./data/model_data/")

def main():
    print("🚀 Building GEC Training Dataset")
    print("=" * 60)
    
    # Load synthetic data
    pairs = load_synthetic_data()
    
    # Build vocabulary
    word2idx, idx2word = build_vocab(pairs)
    
    # Build training data
    training_data = build_training_data(pairs, word2idx)
    
    # Save everything
    save_training_data(training_data, word2idx, idx2word)
    
    print("\n" + "=" * 60)
    print(f"✅ Done! Processed {len(pairs)} pairs into {len(training_data)} training examples")
    print("📁 Ready for model training!")

if __name__ == "__main__":
    main()