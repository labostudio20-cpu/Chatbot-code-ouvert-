"""
Example training script for RC-LLM.

This script demonstrates:
1. Data loading and preprocessing
2. Tokenizer training
3. Model initialization
4. Training
5. Evaluation and generation
6. Model saving
"""

import numpy as np
from pathlib import Path
import argparse

from rc_llm import RCLLM, ModelConfig, ReservoirConfig
from training_utils import (
    Tokenizer, DataLoader, Evaluator,
    load_text_file, split_text_into_documents, train_model
)


def create_sample_dataset(size: str = 'tiny') -> list:
    """
    Create a sample text dataset for demonstration.
    
    Args:
        size: 'tiny', 'small', or 'medium'
    
    Returns:
        List of text strings
    """
    # Sample texts - in practice, load from files
    sample_texts = [
        "The quick brown fox jumps over the lazy dog.",
        "Machine learning is a subset of artificial intelligence.",
        "Natural language processing enables computers to understand human language.",
        "Deep learning uses neural networks with multiple layers.",
        "Reservoir computing is an alternative to deep learning.",
        "Echo state networks have fixed random recurrent connections.",
        "Language models predict the next word in a sequence.",
        "Training involves optimizing model parameters on data.",
        "Tokenization splits text into smaller units.",
        "Embeddings map discrete tokens to continuous vectors.",
    ]
    
    if size == 'tiny':
        # Replicate to get more training data
        texts = sample_texts * 10
    elif size == 'small':
        texts = sample_texts * 100
    elif size == 'medium':
        texts = sample_texts * 1000
    else:
        texts = sample_texts
    
    return texts


def main():
    parser = argparse.ArgumentParser(description='Train RC-LLM')
    parser.add_argument('--data-size', type=str, default='tiny',
                       choices=['tiny', 'small', 'medium'],
                       help='Size of sample dataset')
    parser.add_argument('--vocab-size', type=int, default=500,
                       help='Vocabulary size')
    parser.add_argument('--reservoir-size', type=int, default=1024,
                       help='Reservoir size')
    parser.add_argument('--input-dim', type=int, default=64,
                       help='Input embedding dimension')
    parser.add_argument('--seq-length', type=int, default=64,
                       help='Sequence length')
    parser.add_argument('--num-reservoirs', type=int, default=1,
                       help='Number of reservoirs')
    parser.add_argument('--spectral-radius', type=float, default=0.9,
                       help='Spectral radius')
    parser.add_argument('--leak-rate', type=float, default=0.1,
                       help='Leak rate')
    parser.add_argument('--ridge-lambda', type=float, default=1e-3,
                       help='Ridge regularization')
    parser.add_argument('--save-dir', type=str, default='./rc_llm_model',
                       help='Directory to save model')
    parser.add_argument('--text-file', type=str, default=None,
                       help='Path to text file (optional)')
    parser.add_argument('--max-chars', type=int, default=None,
                       help='Maximum characters to load from text file')
    parser.add_argument('--tokenizer-level', type=str, default='word',
                       choices=['char', 'word'],
                       help='Tokenization level')
    
    args = parser.parse_args()
    
    print("=" * 70)
    print("RC-LLM TRAINING SCRIPT")
    print("=" * 70)
    print(f"Configuration:")
    print(f"  Vocabulary size: {args.vocab_size}")
    print(f"  Reservoir size: {args.reservoir_size}")
    print(f"  Input dimension: {args.input_dim}")
    print(f"  Number of reservoirs: {args.num_reservoirs}")
    print(f"  Sequence length: {args.seq_length}")
    print(f"  Tokenizer level: {args.tokenizer_level}")
    print("=" * 70)
    
    # Load or create dataset
    if args.text_file is not None:
        print(f"\nLoading text from {args.text_file}...")
        text = load_text_file(args.text_file, max_chars=args.max_chars)
        texts = split_text_into_documents(text, doc_length=1000, overlap=100)
        print(f"Split into {len(texts)} documents")
    else:
        print("\nCreating sample dataset...")
        texts = create_sample_dataset(size=args.data_size)
        print(f"Created {len(texts)} sample texts")
    
    # Split into train/val
    split_idx = int(0.9 * len(texts))
    train_texts = texts[:split_idx]
    val_texts = texts[split_idx:]
    print(f"Train: {len(train_texts)} texts, Val: {len(val_texts)} texts")
    
    # Train tokenizer
    print("\n" + "=" * 70)
    print("TOKENIZER TRAINING")
    print("=" * 70)
    tokenizer = Tokenizer(vocab_size=args.vocab_size, level=args.tokenizer_level)
    tokenizer.train(train_texts)
    
    # Create data loaders
    print("\n" + "=" * 70)
    print("DATA PREPARATION")
    print("=" * 70)
    train_loader = DataLoader(train_texts, tokenizer, 
                             sequence_length=args.seq_length,
                             stride=args.seq_length // 2)
    val_loader = DataLoader(val_texts, tokenizer,
                           sequence_length=args.seq_length,
                           stride=args.seq_length)
    
    train_sequences = train_loader.get_sequences()
    val_sequences = val_loader.get_sequences()
    
    print(f"Training sequences: {len(train_sequences)}")
    print(f"Validation sequences: {len(val_sequences)}")
    
    # Create model configuration
    print("\n" + "=" * 70)
    print("MODEL INITIALIZATION")
    print("=" * 70)
    
    # Create reservoirs with different time scales if multiple
    reservoirs = []
    for i in range(args.num_reservoirs):
        # Vary leak rate for multi-scale memory
        leak_rate = args.leak_rate * (2 ** i) if args.num_reservoirs > 1 else args.leak_rate
        leak_rate = min(leak_rate, 0.5)  # Cap at 0.5
        
        res_config = ReservoirConfig(
            size=args.reservoir_size,
            spectral_radius=args.spectral_radius,
            sparsity=0.02,
            input_scaling=0.5,
            leak_rate=leak_rate,
            activation='tanh'
        )
        reservoirs.append(res_config)
        print(f"Reservoir {i+1}: size={res_config.size}, leak={leak_rate:.3f}")
    
    config = ModelConfig(
        vocab_size=len(tokenizer.token_to_id),
        input_dim=args.input_dim,
        reservoirs=reservoirs,
        ridge_lambda=args.ridge_lambda,
        washout_steps=50,
        use_bias=True,
        random_seed=42
    )
    
    # Initialize model
    model = RCLLM(config)
    
    # Train model
    print("\n" + "=" * 70)
    print("TRAINING")
    print("=" * 70)
    results = train_model(model, train_sequences, None, verbose=True)
    
    # Print summary
    print("\n" + "=" * 70)
    print("TRAINING SUMMARY")
    print("=" * 70)
    print(f"Training time: {results['train_time']:.1f} seconds")
    print(f"Train accuracy: {results['train_stats']['train_accuracy']:.4f}")
    print(f"Train perplexity: {results['train_stats']['train_perplexity']:.2f}")
    if 'val_perplexity' in results:
        print(f"Val perplexity: {results['val_perplexity']:.2f}")
        print(f"Val accuracy: {results['val_accuracy']:.4f}")
    
    # Generate samples
    print("\n" + "=" * 70)
    print("GENERATION SAMPLES")
    print("=" * 70)
    
    evaluator = Evaluator(model, tokenizer)
    
    prompts = [
        "The quick brown",
        "Machine learning",
        "Language models",
    ]
    
    for prompt in prompts:
        samples = evaluator.generate_samples(
            [prompt],
            max_length=20,
            temperature=0.8,
            top_k=40
        )
        print(f"\nPrompt: '{prompt}'")
        print(f"Generated: '{samples[0]}'")
    
    # Save model and tokenizer
    print("\n" + "=" * 70)
    print("SAVING MODEL")
    print("=" * 70)
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    
    model.save(args.save_dir)
    tokenizer.save(str(save_dir / "tokenizer.json"))
    
    print(f"\nModel and tokenizer saved to {args.save_dir}")
    print("=" * 70)
    print("TRAINING COMPLETE!")
    print("=" * 70)


if __name__ == '__main__':
    main()
