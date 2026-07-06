import os
import re

# Process each folder separately
folders = [
    "./data/judgments/supreme_court/train/",
    "./data/judgments/supreme_court/dev/",
    "./data/judgments/supreme_court/test/"
]

def clean_text(text):
    # Remove page numbers (e.g., "1 / 24", "2 / 24", etc.)
    text = re.sub(r'\d+\s*\/\s*\d+', ' ', text)
    # Remove TCPDF watermark
    text = re.sub(r'\(www\.tcpdf\.org\)', ' ', text)
    # Remove image/media references
    text = re.sub(r'!\[.*?\]\(.*?\)', ' ', text)
    # Remove stray characters
    text = re.sub(r'[\*\+_中]', ' ', text)
    # Remove multiple newlines (keep max 2)
    text = re.sub(r'\n{3,}', '\n\n', text)
    # Remove multiple spaces
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

for folder in folders:
    for filename in os.listdir(folder):
        if filename.endswith('.txt'):
            filepath = os.path.join(folder, filename)
            with open(filepath, 'r', encoding='utf-8') as f:
                raw = f.read()
            cleaned = clean_text(raw)
            with open(filepath, 'w', encoding='utf-8') as f:
                f.write(cleaned)
            print(f"✅ Updated: {filename} in {folder}")