"""
Clean Wikipedia text dumps by removing LaTeX, special formatting, and junk.
"""

import re
import argparse


def clean_latex_equations(text: str) -> str:
    """Remove LaTeX math notation and display equations."""
    
    # Remove displaystyle blocks
    text = re.sub(r'\{\s*\\displaystyle[^}]*\}', '', text)
    
    # Remove common LaTeX commands
    latex_patterns = [
        r'\\displaystyle',
        r'\\textstyle',
        r'\\scriptstyle',
        r'\\text\{[^}]*\}',
        r'\\mathrm\{[^}]*\}',
        r'\\mathbf\{[^}]*\}',
        r'\\mathit\{[^}]*\}',
        r'\\sqrt\{[^}]*\}',
        r'\\frac\{[^}]*\}\{[^}]*\}',
        r'\\left[(\[{|]',
        r'\\right[)\]}|]',
        r'\\langle',
        r'\\rangle',
        r'\\alpha',
        r'\\beta',
        r'\\gamma',
        r'\\delta',
        r'\\theta',
        r'\\lambda',
        r'\\mu',
        r'\\nu',
        r'\\sigma',
        r'\\tau',
        r'\\phi',
        r'\\psi',
        r'\\omega',
        r'\\sum',
        r'\\int',
        r'\\partial',
        r'\\infty',
        r'\\cdot',
        r'\\times',
        r'\\pm',
        r'\\leq',
        r'\\geq',
        r'\\neq',
        r'\\approx',
        r'\\equiv',
    ]
    
    for pattern in latex_patterns:
        text = re.sub(pattern, '', text)
    
    # Remove remaining curly braces used in LaTeX
    text = re.sub(r'\{+', '', text)
    text = re.sub(r'\}+', '', text)
    
    # Remove pipe symbols used in bra-ket notation
    text = re.sub(r'\|\s*\d+\s*⟩', '', text)  # |0⟩, |1⟩
    text = re.sub(r'⟨\s*\w+\s*\|', '', text)  # ⟨ψ|
    text = re.sub(r'\|\s*\w+\s*⟩', '', text)  # |ψ⟩
    
    return text


def clean_special_characters(text: str) -> str:
    """Remove or replace special Unicode characters."""
    
    # Remove mathematical operators that appear as orphans
    text = re.sub(r'\s+[⟩⟨∈∉∪∩⊂⊃∀∃∇∂∫∑∏√≤≥≠≈±×÷]\s+', ' ', text)
    
    # Remove orphaned mathematical symbols
    text = re.sub(r'[⟩⟨]', '', text)
    
    # Replace special quotes with standard ones
    text = text.replace('"', '"').replace('"', '"')
    text = text.replace(''', "'").replace(''', "'")
    
    # Remove zero-width spaces and other invisible characters
    text = re.sub(r'[\u200b-\u200f\u202a-\u202e\ufeff]', '', text)
    
    return text


def clean_wikipedia_markup(text: str) -> str:
    """Remove Wikipedia-specific markup."""
    
    # Remove citation markers [1], [2], etc.
    text = re.sub(r'\[\d+\]', '', text)
    
    # Remove "edit" markers
    text = re.sub(r'\[edit\]', '', text)
    
    # Remove category and file references
    text = re.sub(r'\[\[Category:[^\]]+\]\]', '', text)
    text = re.sub(r'\[\[File:[^\]]+\]\]', '', text)
    text = re.sub(r'\[\[Image:[^\]]+\]\]', '', text)
    
    # Clean up wiki links [[link|text]] -> text
    text = re.sub(r'\[\[([^\]|]+\|)?([^\]]+)\]\]', r'\2', text)
    
    # Remove HTML comments
    text = re.sub(r'<!--.*?-->', '', text, flags=re.DOTALL)
    
    # Remove HTML tags
    text = re.sub(r'<[^>]+>', '', text)
    
    return text


def clean_formatting(text: str) -> str:
    """Clean up formatting issues."""
    
    # Remove multiple spaces
    text = re.sub(r' +', ' ', text)
    
    # Remove spaces before punctuation
    text = re.sub(r'\s+([.,;:!?])', r'\1', text)
    
    # Remove multiple newlines (keep max 2)
    text = re.sub(r'\n{3,}', '\n\n', text)
    
    # Remove spaces at start/end of lines
    lines = [line.strip() for line in text.split('\n')]
    text = '\n'.join(lines)
    
    # Remove lines that are just punctuation or very short
    lines = [line for line in text.split('\n') 
             if len(line.strip()) > 3 and not re.match(r'^[^\w\s]+$', line.strip())]
    text = '\n'.join(lines)
    
    return text


def remove_junk_lines(text: str) -> str:
    """Remove lines that are likely junk."""
    
    lines = text.split('\n')
    cleaned_lines = []
    
    for line in lines:
        line = line.strip()
        
        # Skip empty lines
        if not line:
            cleaned_lines.append('')
            continue
        
        # Skip lines with too many special characters (likely formatting junk)
        special_char_ratio = sum(1 for c in line if not c.isalnum() and c not in ' .,;:!?\'"()-') / max(len(line), 1)
        if special_char_ratio > 0.5:
            continue
        
        # Skip lines that are mostly numbers and symbols (likely equations)
        alphanumeric = sum(1 for c in line if c.isalpha())
        if len(line) > 10 and alphanumeric < len(line) * 0.3:
            continue
        
        # Skip very short lines that aren't complete sentences
        if len(line) < 20 and not any(line.endswith(p) for p in '.!?'):
            continue
        
        # Skip lines with excessive punctuation
        if line.count('|') > 3 or line.count('{') > 2:
            continue
        
        cleaned_lines.append(line)
    
    return '\n'.join(cleaned_lines)


def clean_wikipedia_text(text: str, aggressive: bool = False) -> str:
    """
    Main cleaning function that applies all cleaning steps.
    
    Args:
        text: Raw Wikipedia text
        aggressive: If True, more aggressively remove potentially problematic content
    
    Returns:
        Cleaned text
    """
    # Step 1: Remove LaTeX equations
    text = clean_latex_equations(text)
    
    # Step 2: Remove Wikipedia markup
    text = clean_wikipedia_markup(text)
    
    # Step 3: Clean special characters
    text = clean_special_characters(text)
    
    # Step 4: Remove junk lines
    if aggressive:
        text = remove_junk_lines(text)
    
    # Step 5: Clean up formatting
    text = clean_formatting(text)
    
    return text


def clean_file(input_file: str, output_file: str, aggressive: bool = False):
    """
    Clean a Wikipedia dump file.
    
    Args:
        input_file: Input file path
        output_file: Output file path
        aggressive: Enable aggressive cleaning
    """
    print(f"Reading from: {input_file}")
    
    with open(input_file, 'r', encoding='utf-8', errors='ignore') as f:
        text = f.read()
    
    original_length = len(text)
    print(f"Original size: {original_length:,} characters")
    
    print("\nCleaning text...")
    print("  1. Removing LaTeX equations...")
    text = clean_latex_equations(text)
    
    print("  2. Removing Wikipedia markup...")
    text = clean_wikipedia_markup(text)
    
    print("  3. Cleaning special characters...")
    text = clean_special_characters(text)
    
    if aggressive:
        print("  4. Removing junk lines (aggressive mode)...")
        text = remove_junk_lines(text)
    
    print("  5. Cleaning formatting...")
    text = clean_formatting(text)
    
    cleaned_length = len(text)
    removed_percent = ((original_length - cleaned_length) / original_length) * 100
    
    print(f"\nCleaned size: {cleaned_length:,} characters")
    print(f"Removed: {original_length - cleaned_length:,} characters ({removed_percent:.1f}%)")
    
    print(f"\nWriting to: {output_file}")
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write(text)
    
    print("\n✓ Cleaning complete!")


def main():
    parser = argparse.ArgumentParser(
        description='Clean Wikipedia text dumps'
    )
    parser.add_argument(
        '--input',
        type=str,
        required=True,
        help='Input Wikipedia file'
    )
    parser.add_argument(
        '--output',
        type=str,
        required=True,
        help='Output cleaned file'
    )
    parser.add_argument(
        '--aggressive',
        action='store_true',
        help='Enable aggressive cleaning (removes more content but cleaner result)'
    )
    
    args = parser.parse_args()
    
    print("=" * 70)
    print("WIKIPEDIA TEXT CLEANER")
    print("=" * 70)
    
    clean_file(args.input, args.output, args.aggressive)
    
    print("\n" + "=" * 70)
    print("Next steps:")
    print(f"  python format_conversational.py --input {args.output} ...")
    print("=" * 70)


if __name__ == '__main__':
    main()