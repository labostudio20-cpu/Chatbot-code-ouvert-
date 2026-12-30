"""
Format Wikipedia data into conversational training format.
This creates synthetic conversations that help the model learn to be conversational.
"""

import argparse
import re
from typing import List

def extract_key_facts(text: str) -> List[str]:
    """Extract key sentences from Wikipedia text."""
    # Split into sentences
    sentences = re.split(r'[.!?]+', text)
    
    # Filter for informative sentences
    facts = []
    for sent in sentences:
        sent = sent.strip()
        # Keep sentences that are substantial and informative
        if (len(sent) > 30 and 
            len(sent) < 200 and
            not sent.startswith('(') and
            not sent.lower().startswith('see also')):
            facts.append(sent)
    
    return facts


def create_qa_pairs(article_title: str, text: str) -> List[str]:
    """
    Create Q&A pairs from article text.
    
    Returns list of formatted Q&A exchanges.
    """
    qa_pairs = []
    
    # Extract first paragraph (usually has key definition)
    paragraphs = text.split('\n\n')
    if paragraphs:
        first_para = paragraphs[0].strip()
        
        # Create "What is X?" question
        if len(first_para) > 50:
            qa_pairs.append(f"Q: What is {article_title}?")
            qa_pairs.append(f"A: {first_para}")
    
    # Extract key facts for more Q&A
    facts = extract_key_facts(text)
    
    # EXPANDED: More varied Q&A question patterns
    qa_question_patterns = [
        "What is {}?",
        "Can you explain {}?",
        "Tell me about {}.",
        "What should I know about {}?",
        "Describe {}.",
        "What does {} mean?",
        "Define {}.",
        "Explain {} to me.",
        "What are the key aspects of {}?",
        "How would you describe {}?",
        "What exactly is {}?",
        "Give me information about {}.",
        "What's important about {}?",
        "Help me understand {}.",
        "What is the definition of {}?",
        "Provide an overview of {}.",
        "What characterizes {}?",
        "Clarify what {} is.",
        "What makes up {}?",
        "What constitutes {}?",
    ]
    
    # Create various question styles with more patterns
    for i, fact in enumerate(facts[:20]):  # Increased from 10 to 20
        pattern = qa_question_patterns[i % len(qa_question_patterns)]
        question = pattern.format(article_title.lower())
        
        qa_pairs.append(f"Q: {question}")
        qa_pairs.append(f"A: {fact}")
    
    return qa_pairs


def create_conversational_format(article_title: str, text: str) -> List[str]:
    """
    Create conversational exchanges (Human/Assistant format).
    
    Returns list of formatted conversational exchanges.
    """
    exchanges = []
    
    # Extract first paragraph
    paragraphs = text.split('\n\n')
    if paragraphs:
        first_para = paragraphs[0].strip()
        
        # Create conversational exchange
        if len(first_para) > 50:
            exchanges.append(f"Human: Can you tell me about {article_title}?")
            exchanges.append(f"Assistant: {first_para}")
    
    # Extract facts for follow-up questions
    facts = extract_key_facts(text)
    
    # EXPANDED: Many more conversational patterns for variety
    conversational_patterns = [
        # Polite requests
        ("Could you explain {} to me?", "{}"),
        ("Would you mind explaining {}?", "{}"),
        ("Can you help me understand {}?", "{}"),
        ("I'd appreciate if you could tell me about {}.", "{}"),
        
        # Curiosity-based
        ("I'm curious about {}. What can you tell me?", "{}"),
        ("I've been wondering about {}.", "{}"),
        ("I'm interested in learning about {}.", "{}"),
        ("I want to know more about {}.", "{}"),
        
        # Information seeking
        ("What should I know about {}?", "{}"),
        ("What's important to know about {}?", "{}"),
        ("What are the key things about {}?", "{}"),
        ("What can you tell me about {}?", "{}"),
        
        # Direct questions
        ("What is {}?", "{}"),
        ("Tell me about {}.", "{}"),
        ("Explain {}.", "{}"),
        ("Describe {} for me.", "{}"),
        
        # Learning-focused
        ("I'd like to learn about {}.", "{}"),
        ("I'm trying to understand {}.", "{}"),
        ("I'm studying {} and need help.", "{}"),
        ("Can you teach me about {}?", "{}"),
        
        # Casual/conversational
        ("So what's the deal with {}?", "{}"),
        ("I keep hearing about {}. What is it?", "{}"),
        ("Everyone talks about {} but I don't get it.", "{}"),
        ("I've heard of {} but don't know much about it.", "{}"),
        
        # Context-seeking
        ("Give me an overview of {}.", "{}"),
        ("What's the basic idea behind {}?", "{}"),
        ("Can you break down {} for me?", "{}"),
        ("Help me get the gist of {}.", "{}"),
        
        # Specific inquiry
        ("What exactly is {}?", "{}"),
        ("How would you describe {}?", "{}"),
        ("What does {} mean?", "{}"),
        ("Could you define {}?", "{}"),
        
        # Beginner-friendly
        ("I'm new to {}. Where should I start?", "{}"),
        ("I don't know anything about {}. Can you help?", "{}"),
        ("Explain {} like I'm five.", "{}"),
        ("What's a simple explanation of {}?", "{}"),
        
        # Follow-up style
        ("Tell me more about {}.", "{}"),
        ("I want to know about {}.", "{}"),
        ("Can you elaborate on {}?", "{}"),
        ("Give me more details about {}.", "{}"),
        
        # Academic/professional
        ("Provide an explanation of {}.", "{}"),
        ("What's your understanding of {}?", "{}"),
        ("How is {} defined?", "{}"),
        ("What characterizes {}?", "{}"),
        
        # Practical
        ("Why is {} important?", "{}"),
        ("What makes {} significant?", "{}"),
        ("Why should I care about {}?", "{}"),
        ("What's the significance of {}?", "{}"),
    ]
    
    # NEW: Follow-up conversational patterns (don't use article title)
    follow_up_patterns = [
        ("Can you elaborate on that?", "{}"),
        ("Tell me more.", "{}"),
        ("That's interesting. What else?", "{}"),
        ("Go on.", "{}"),
        ("I see. Can you explain further?", "{}"),
        ("Interesting. Continue.", "{}"),
        ("What else should I know?", "{}"),
        ("Please explain more.", "{}"),
        ("Give me more details.", "{}"),
        ("What about the specifics?", "{}"),
        ("Could you expand on that?", "{}"),
        ("I'd like to hear more.", "{}"),
        ("Keep going.", "{}"),
        ("What are the details?", "{}"),
        ("Can you be more specific?", "{}"),
    ]
    
    # Use more facts with more patterns
    for i, fact in enumerate(facts[:20]):  # Increased from 8 to 20
        if i < len(conversational_patterns):
            # Use topic-based patterns for first batch
            pattern = conversational_patterns[i]
            question = pattern[0].format(article_title.lower())
        else:
            # Use follow-up patterns for remaining
            pattern = follow_up_patterns[(i - len(conversational_patterns)) % len(follow_up_patterns)]
            question = pattern[0]
        
        answer = pattern[1].format(fact)
        
        exchanges.append(f"Human: {question}")
        exchanges.append(f"Assistant: {answer}")
    
    return exchanges


def format_wikipedia_conversational(input_file: str, 
                                   output_file: str,
                                   format_style: str = 'both'):
    """
    Convert Wikipedia dump to conversational training data.
    
    Args:
        input_file: Input Wikipedia text file
        output_file: Output formatted file
        format_style: 'qa', 'chat', or 'both'
    """
    print(f"Reading from: {input_file}")
    
    with open(input_file, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # Split by article markers
    articles = content.split('=== ')
    articles = [art for art in articles if art.strip()]
    
    print(f"Found {len(articles)} articles")
    
    all_formatted = []
    
    for i, article in enumerate(articles):
        if i % 10 == 0:
            print(f"Processing article {i+1}/{len(articles)}...")
        
        # Extract title
        lines = article.split('\n', 1)
        if len(lines) < 2:
            continue
        
        title = lines[0].replace('===', '').strip()
        text = lines[1].strip()
        
        if len(text) < 100:  # Skip very short articles
            continue
        
        # Create Q&A format
        if format_style in ['qa', 'both']:
            qa_pairs = create_qa_pairs(title, text)
            all_formatted.extend(qa_pairs)
            all_formatted.append('')  # Separator
        
        # Create conversational format
        if format_style in ['chat', 'both']:
            exchanges = create_conversational_format(title, text)
            all_formatted.extend(exchanges)
            all_formatted.append('')  # Separator
    
    # Write output
    print(f"\nWriting to: {output_file}")
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write('\n'.join(all_formatted))
    
    total_lines = len(all_formatted)
    print(f"\n✓ Created {total_lines:,} lines of conversational training data")
    print(f"✓ Format: {format_style}")


def main():
    parser = argparse.ArgumentParser(
        description='Format Wikipedia data for conversational training'
    )
    parser.add_argument(
        '--input',
        type=str,
        required=True,
        help='Input Wikipedia text file'
    )
    parser.add_argument(
        '--output',
        type=str,
        required=True,
        help='Output formatted file'
    )
    parser.add_argument(
        '--format',
        type=str,
        default='both',
        choices=['qa', 'chat', 'both'],
        help='Output format style (default: both)'
    )
    
    args = parser.parse_args()
    
    print("=" * 70)
    print("WIKIPEDIA → CONVERSATIONAL TRAINING DATA")
    print("=" * 70)
    
    format_wikipedia_conversational(
        args.input,
        args.output,
        args.format
    )
    
    print("\n" + "=" * 70)
    print("COMPLETE!")
    print("=" * 70)
    print(f"\nNext step:")
    print(f"  python train_ultimate.py --text-file {args.output} ...")


if __name__ == '__main__':
    main()