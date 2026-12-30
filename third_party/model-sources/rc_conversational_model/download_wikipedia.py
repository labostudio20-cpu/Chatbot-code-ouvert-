"""
Download Wikipedia articles for RC-LLM training.

This script downloads articles from Wikipedia and prepares them for training.
Requires: pip install wikipedia-api
"""

import sys

try:
    import wikipediaapi
except ImportError:
    print("ERROR: wikipedia-api not installed")
    print("Please run: pip install wikipedia-api")
    sys.exit(1)

import argparse
from pathlib import Path


def download_wikipedia_articles(topics, output_file, language='en', max_chars=None):
    """
    Download Wikipedia articles on given topics.
    
    Args:
        topics: List of article titles
        output_file: Output text file path
        language: Language code (default: 'en')
        max_chars: Maximum characters per article (None = no limit)
    """
    print(f"Downloading {len(topics)} Wikipedia articles...")
    print(f"Language: {language}")
    print(f"Output: {output_file}")
    print("=" * 70)
    
    # Initialize Wikipedia API
    wiki = wikipediaapi.Wikipedia(
        language=language,
        user_agent='RC-LLM-Training/1.0'
    )
    
    articles_text = []
    successful = 0
    
    for i, topic in enumerate(topics, 1):
        print(f"\n[{i}/{len(topics)}] Downloading: {topic}")
        
        page = wiki.page(topic)
        
        if not page.exists():
            print(f"  ⚠️  Article not found: {topic}")
            continue
        
        text = page.text
        
        if max_chars and len(text) > max_chars:
            text = text[:max_chars]
            print(f"  ✓ Downloaded (truncated to {max_chars:,} chars)")
        else:
            print(f"  ✓ Downloaded ({len(text):,} chars)")
        
        # Add article with separators
        articles_text.append(f"=== {page.title} ===\n\n{text}\n\n")
        successful += 1
    
    # Write to file
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write('\n'.join(articles_text))
    
    total_chars = sum(len(art) for art in articles_text)
    
    print("\n" + "=" * 70)
    print(f"✓ Complete!")
    print(f"  Articles downloaded: {successful}/{len(topics)}")
    print(f"  Total characters: {total_chars:,}")
    print(f"  Output file: {output_file}")
    print("=" * 70)


def get_default_topics():
    """Get default topic list for general knowledge."""
    return [
        # Science & Technology
        "Artificial intelligence",
        "Machine learning",
        "Deep learning",
        "Neural network",
        "Natural language processing",
        "Computer science",
        "Physics",
        "Chemistry",
        "Biology",
        "Mathematics",
        
        # History & Geography
        "World War II",
        "Renaissance",
        "Ancient Rome",
        "Ancient Greece",
        "United States",
        "Europe",
        "Asia",
        
        # Culture & Arts
        "William Shakespeare",
        "Leonardo da Vinci",
        "Music",
        "Literature",
        "Philosophy",
        
        # Nature & Science
        "Evolution",
        "Quantum mechanics",
        "Theory of relativity",
        "Astronomy",
        "Climate change",
        "Ecology",
        
        # Society
        "Economics",
        "Psychology",
        "Sociology",
        "Political science",
    ]


def main():
    parser = argparse.ArgumentParser(
        description='Download Wikipedia articles for RC-LLM training'
    )
    parser.add_argument(
        '--output',
        type=str,
        default='wikipedia_training.txt',
        help='Output file path (default: wikipedia_training.txt)'
    )
    parser.add_argument(
        '--topics-file',
        type=str,
        help='Text file with article titles (one per line)'
    )
    parser.add_argument(
        '--topics',
        type=str,
        nargs='+',
        help='List of article titles'
    )
    parser.add_argument(
        '--default-topics',
        action='store_true',
        help='Use default topic list (30+ general knowledge topics)'
    )
    parser.add_argument(
        '--language',
        type=str,
        default='en',
        help='Wikipedia language code (default: en)'
    )
    parser.add_argument(
        '--max-chars',
        type=int,
        default=50000,
        help='Maximum characters per article (default: 50000)'
    )
    
    args = parser.parse_args()
    
    # Determine topics
    topics = None
    
    if args.topics_file:
        print(f"Loading topics from: {args.topics_file}")
        with open(args.topics_file, 'r', encoding='utf-8') as f:
            topics = [line.strip() for line in f if line.strip()]
    elif args.topics:
        topics = args.topics
    elif args.default_topics:
        topics = get_default_topics()
    else:
        print("ERROR: Must specify topics!")
        print("Options:")
        print("  --default-topics         Use built-in topic list")
        print("  --topics TOPIC1 TOPIC2   Specify topics")
        print("  --topics-file FILE       Load topics from file")
        print("\nExample:")
        print("  python download_wikipedia.py --default-topics")
        return
    
    # Download articles
    download_wikipedia_articles(
        topics=topics,
        output_file=args.output,
        language=args.language,
        max_chars=args.max_chars
    )
    
    print(f"\nNext steps:")
    print(f"1. Train model:")
    print(f"   python train_rc_llm.py --text-file {args.output} "
          f"--tokenizer-level word --vocab-size 8000 "
          f"--reservoir-size 8192 --num-reservoirs 3 --save-dir ./wiki_model")
    print(f"\n2. Ask questions:")
    print(f"   python qa_interface.py --model-dir ./wiki_model")


if __name__ == '__main__':
    main()