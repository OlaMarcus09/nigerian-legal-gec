import os
import re
import random
import csv
from pathlib import Path

# Set random seed for reproducibility
random.seed(42)

# Define error types and their probabilities
ERROR_TYPES = {
    'SPELL': 0.20,      # Spelling errors
    'PUNCT': 0.15,      # Punctuation errors
    'PREP': 0.12,       # Preposition errors
    'ART': 0.10,        # Article errors
    'VERB_TENSE': 0.10, # Verb tense errors
    'NOUN_NUM': 0.08,   # Noun number errors
    'WO': 0.08,         # Word order errors
    'ORTH': 0.07,       # Orthographic errors
    'LEGAL': 0.10       # Legal terminology errors
}

# Common Nigerian legal spelling errors
SPELLING_ERRORS = {
    'judgment': 'judgement',
    'judgement': 'judgment',
    'appeal': 'appeal',
    'appealed': 'appealed',
    'appellant': 'appelant',
    'respondent': 'respodent',
    'defendant': 'defendent',
    'plaintiff': 'plaintif',
    'negligence': 'negligence',
    'negligence': 'negligence',
    'contract': 'contract',
    'contract': 'contract',
    'breach': 'breach',
    'breach': 'breach',
    'damages': 'damages',
    'damages': 'damages',
    'injunction': 'injuction',
    'injunction': 'injuction',
    'possession': 'posession',
    'possession': 'posession',
    'trespass': 'trespass',
    'trespass': 'trespass',
    'conspiracy': 'conspiracy',
    'conspiracy': 'conspiracy',
    'robbery': 'robbery',
    'robbery': 'robbery',
    'conviction': 'conviction',
    'conviction': 'conviction',
    'sentence': 'sentence',
    'sentence': 'sentence',
    'confession': 'confession',
    'confession': 'confession',
    'evidence': 'evidence',
    'evidence': 'evidence',
    'witness': 'witness',
    'witness': 'witness',
    'testimony': 'testimony',
    'testimony': 'testimony',
    'alibi': 'alibi',
    'alibi': 'alibi',
    'jurisdiction': 'jurisdiction',
    'jurisdiction': 'jurisdiction',
}

# Common preposition errors (Nigerian English style)
PREPOSITION_ERRORS = {
    'in': ['on', 'at', 'into'],
    'on': ['in', 'at', 'upon'],
    'at': ['in', 'on', 'to'],
    'to': ['for', 'at', 'in'],
    'for': ['to', 'at', 'in'],
    'with': ['to', 'for', 'by'],
    'by': ['with', 'to', 'for'],
    'from': ['to', 'in', 'at'],
    'of': ['for', 'in', 'at'],
}

# Common article errors
ARTICLE_ERRORS = {
    'a': ['an', 'the', ''],
    'an': ['a', 'the', ''],
    'the': ['a', 'an', ''],
}

# Common verb tense errors
VERB_TENSE_ERRORS = {
    'was': ['were', 'is', 'are'],
    'were': ['was', 'is', 'are'],
    'is': ['was', 'are', 'were'],
    'are': ['were', 'is', 'was'],
    'has': ['had', 'have'],
    'have': ['has', 'had'],
    'had': ['has', 'have'],
    'do': ['did', 'does'],
    'does': ['do', 'did'],
    'did': ['do', 'does'],
}

# Common noun number errors
NOUN_NUM_ERRORS = {
    'court': ['courts'],
    'courts': ['court'],
    'judgment': ['judgments'],
    'judgments': ['judgment'],
    'appeal': ['appeals'],
    'appeals': ['appeal'],
    'witness': ['witnesses'],
    'witnesses': ['witness'],
    'party': ['parties'],
    'parties': ['party'],
    'claim': ['claims'],
    'claims': ['claim'],
    'right': ['rights'],
    'rights': ['right'],
}

# Common legal terms with Nigerian English variations
LEGAL_TERM_ERRORS = {
    'leave to appeal': ['leave to appeal', 'appeal leave'],
    'originating summons': ['originating summons', 'originating summon'],
    'statement of claim': ['statement of claim', 'claim statement'],
    'counter-affidavit': ['counter-affidavit', 'counter affidavit'],
    'subpoena': ['subpoena', 'supoena'],
    'affidavit': ['affidavit', 'affidavit'],
    'garnishee': ['garnishee', 'garnishee'],
    'mortgagor': ['mortgagor', 'mortgagor'],
    'mortgagee': ['mortgagee', 'mortgagee'],
}

def clean_text(text):
    """Basic text cleaning before error injection."""
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

def inject_spelling_error(text):
    """Inject spelling errors using the spelling dictionary."""
    words = text.split()
    for i, word in enumerate(words):
        # Clean word (remove punctuation for matching)
        clean_word = re.sub(r'[^a-zA-Z]', '', word)
        if clean_word.lower() in SPELLING_ERRORS and random.random() < 0.3:
            # Replace with misspelled version
            if random.random() < 0.5:
                # Swap letters
                if len(word) > 2:
                    pos = random.randint(1, len(word)-2)
                    word_list = list(word)
                    word_list[pos], word_list[pos+1] = word_list[pos+1], word_list[pos]
                    words[i] = ''.join(word_list)
            else:
                # Use dictionary error
                error_word = SPELLING_ERRORS[clean_word.lower()]
                # Preserve case
                if word[0].isupper():
                    error_word = error_word.capitalize()
                words[i] = error_word
    return ' '.join(words)

def inject_punctuation_error(text):
    """Inject punctuation errors (remove/add/misplace punctuation)."""
    if random.random() < 0.5:
        # Remove a comma
        if ',' in text and random.random() < 0.5:
            text = text.replace(',', '', 1)
        # Remove a period
        elif '.' in text and random.random() < 0.5:
            text = text.replace('.', '', 1)
        # Add comma somewhere
        else:
            words = text.split()
            if len(words) > 3:
                pos = random.randint(2, len(words)-1)
                words.insert(pos, ',')
                text = ' '.join(words)
    return text

def inject_preposition_error(text):
    """Inject preposition errors."""
    words = text.split()
    for i, word in enumerate(words):
        clean_word = re.sub(r'[^a-zA-Z]', '', word).lower()
        if clean_word in PREPOSITION_ERRORS and random.random() < 0.3:
            error_choices = PREPOSITION_ERRORS[clean_word]
            if error_choices:
                error = random.choice(error_choices)
                # Preserve case
                if word[0].isupper():
                    error = error.capitalize()
                words[i] = error
    return ' '.join(words)

def inject_article_error(text):
    """Inject article errors."""
    words = text.split()
    for i, word in enumerate(words):
        clean_word = re.sub(r'[^a-zA-Z]', '', word).lower()
        if clean_word in ARTICLE_ERRORS and random.random() < 0.3:
            error_choices = ARTICLE_ERRORS[clean_word]
            if error_choices:
                error = random.choice(error_choices)
                # If error is empty string, remove the word
                if error == '':
                    words[i] = ''
                elif word[0].isupper():
                    error = error.capitalize()
                    words[i] = error
                else:
                    words[i] = error
    return ' '.join([w for w in words if w != ''])

def inject_verb_tense_error(text):
    """Inject verb tense errors."""
    words = text.split()
    for i, word in enumerate(words):
        clean_word = re.sub(r'[^a-zA-Z]', '', word).lower()
        if clean_word in VERB_TENSE_ERRORS and random.random() < 0.25:
            error_choices = VERB_TENSE_ERRORS[clean_word]
            if error_choices:
                error = random.choice(error_choices)
                if word[0].isupper():
                    error = error.capitalize()
                words[i] = error
    return ' '.join(words)

def inject_noun_number_error(text):
    """Inject noun number errors (singular/plural)."""
    words = text.split()
    for i, word in enumerate(words):
        clean_word = re.sub(r'[^a-zA-Z]', '', word).lower()
        if clean_word in NOUN_NUM_ERRORS and random.random() < 0.2:
            error_choices = NOUN_NUM_ERRORS[clean_word]
            if error_choices:
                error = random.choice(error_choices)
                if word[0].isupper():
                    error = error.capitalize()
                words[i] = error
    return ' '.join(words)

def inject_word_order_error(text):
    """Inject word order errors (swap adjacent words)."""
    words = text.split()
    if len(words) > 3 and random.random() < 0.3:
        pos = random.randint(0, len(words)-2)
        words[pos], words[pos+1] = words[pos+1], words[pos]
    return ' '.join(words)

def inject_orthographic_error(text):
    """Inject orthographic errors (common Nigerian English errors)."""
    orthographic_errors = {
        'alot': 'a lot',
        'alot': 'a lot',
        'seperate': 'separate',
        'seperate': 'separate',
        'definately': 'definitely',
        'definately': 'definitely',
        'occured': 'occurred',
        'occured': 'occurred',
        'refered': 'referred',
        'refered': 'referred',
        'preceed': 'precede',
        'preceed': 'precede',
        'suceed': 'succeed',
        'suceed': 'succeed',
    }
    words = text.split()
    for i, word in enumerate(words):
        clean_word = re.sub(r'[^a-zA-Z]', '', word).lower()
        if clean_word in orthographic_errors and random.random() < 0.3:
            error = orthographic_errors[clean_word]
            if word[0].isupper():
                error = error.capitalize()
            words[i] = error
    return ' '.join(words)

def inject_legal_term_error(text):
    """Inject legal terminology errors."""
    words = text.split()
    for i, word in enumerate(words):
        clean_word = re.sub(r'[^a-zA-Z]', '', word).lower()
        if clean_word in LEGAL_TERM_ERRORS and random.random() < 0.2:
            error_choices = LEGAL_TERM_ERRORS[clean_word]
            if error_choices:
                error = random.choice(error_choices)
                # For multi-word errors, handle carefully
                if ' ' in error:
                    error_words = error.split()
                    # Insert the multi-word error
                    words[i] = error_words[0]
                    if len(error_words) > 1:
                        words[i+1:i+1] = error_words[1:]
                else:
                    words[i] = error
    return ' '.join(words)

def generate_error(sentence):
    """Generate a single erroneous version of a sentence."""
    # List of error injection functions
    error_functions = [
        ('SPELL', inject_spelling_error),
        ('PUNCT', inject_punctuation_error),
        ('PREP', inject_preposition_error),
        ('ART', inject_article_error),
        ('VERB_TENSE', inject_verb_tense_error),
        ('NOUN_NUM', inject_noun_number_error),
        ('WO', inject_word_order_error),
        ('ORTH', inject_orthographic_error),
        ('LEGAL', inject_legal_term_error),
    ]
    
    # Decide which errors to inject
    modified = sentence
    for error_name, func in error_functions:
        if random.random() < ERROR_TYPES[error_name] * 0.5:
            modified = func(modified)
    
    return modified

def process_training_data():
    """Process all training files and generate synthetic errors."""
    input_dir = "./data/judgments/supreme_court/train/"
    output_dir = "./data/synthetic_errors/train/"
    
    os.makedirs(output_dir, exist_ok=True)
    
    all_pairs = []
    
    for filename in os.listdir(input_dir):
        if not filename.endswith('.txt'):
            continue
        
        filepath = os.path.join(input_dir, filename)
        print(f"📄 Processing: {filename}")
        
        with open(filepath, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # Split into sentences
        sentences = re.split(r'(?<=[.!?])\s+', content)
        sentences = [s.strip() for s in sentences if len(s.strip()) > 20]
        
        # Generate synthetic errors
        file_pairs = []
        for sentence in sentences:
            # Generate multiple variations
            for _ in range(3):  # 3 variations per sentence
                erroneous = generate_error(sentence)
                if erroneous != sentence:  # Only keep if changes made
                    file_pairs.append({
                        'source_file': filename,
                        'correct': sentence,
                        'erroneous': erroneous,
                        'length': len(sentence.split())
                    })
        
        all_pairs.extend(file_pairs)
        print(f"   ✅ Generated {len(file_pairs)} error pairs")
    
    # Save to CSV
    output_file = os.path.join(output_dir, 'synthetic_errors.csv')
    with open(output_file, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['source_file', 'correct', 'erroneous', 'length'])
        writer.writeheader()
        writer.writerows(all_pairs)
    
    print(f"\n📊 Total synthetic error pairs generated: {len(all_pairs)}")
    print(f"📁 Saved to: {output_file}")
    
    return all_pairs

if __name__ == "__main__":
    print("🚀 Starting Synthetic Error Generation...")
    print("=" * 50)
    pairs = process_training_data()
    print("=" * 50)
    print(f"✅ Done! Generated {len(pairs)} error pairs for training.")