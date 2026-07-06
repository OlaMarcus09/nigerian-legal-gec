import os
import re
from pdf2image import convert_from_path

pdf_dir = "./data/raw_pdfs"
text_dir = "./data/cleaned_texts"
os.makedirs(text_dir, exist_ok=True)

# Trash patterns to remove
trash = [
    r'-- \d+ of \d+ --',
    r'Powered by TCPDF',
    r'Ubi jus ibi remedium',
    r'FEDERAL JUDICIARY',
    r'SUPREME COURT OF NIGERIA',
    r'HOLDEN AT ABUJA'
]

def clean_text(text):
    for p in trash:
        text = re.sub(p, ' ', text, flags=re.IGNORECASE)
    text = re.sub(r'[\*\+_中]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def process_pdfs():
    files = [f for f in os.listdir(pdf_dir) if f.endswith('.pdf')]
    
    if not files:
        print(f"❌ No PDFs found in '{pdf_dir}'")
        print("   Current directory contents:", os.listdir('.'))
        return
    
    for pdf_file in files:
        print(f"\n📄 Processing {pdf_file}...")
        pdf_path = os.path.join(pdf_dir, pdf_file)
        txt_path = os.path.join(text_dir, pdf_file.replace('.pdf', '.txt'))
        
        try:
            # Try to extract text from PDF directly first (no OCR)
            print("   Attempting direct text extraction...")
            
            # Check if this PDF has selectable text
            try:
                import PyPDF2
                with open(pdf_path, 'rb') as f:
                    reader = PyPDF2.PdfReader(f)
                    full_text = ""
                    for page in reader.pages:
                        full_text += page.extract_text() + "\n"
                if len(full_text.strip()) > 100:
                    cleaned = clean_text(full_text)
                    with open(txt_path, 'w', encoding='utf-8') as f:
                        f.write(cleaned)
                    print(f"✅ Saved text layer: {txt_path}")
                    print(f"   Words: {len(cleaned.split())}")
                    continue
            except:
                pass  # Fall back to pdf2image
            
            # If text extraction failed, use pdf2image to get text from rendered pages
            print("   No text layer found. Trying image extraction...")
            images = convert_from_path(pdf_path, dpi=150)
            print(f"   {len(images)} pages rendered")
            
            # For now, just note that this requires OCR
            full_text = f"PDF has {len(images)} pages. Need OCR to extract text.\n"
            full_text += f"Pages: {len(images)}\n"
            
            with open(txt_path, 'w', encoding='utf-8') as f:
                f.write(full_text)
            print(f"⚠️  Note saved: {txt_path}")
            print(f"   This PDF needs OCR. Please install Tesseract to extract text.")
            
        except Exception as e:
            print(f"❌ Failed: {e}")

if __name__ == "__main__":
    process_pdfs()