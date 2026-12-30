"""
Ultimate RC-LLM Training Configuration - Maximum Quality
Designed for 12-hour training sessions.
"""

import argparse
import time
from pathlib import Path
from rc_llm import RCLLM, ModelConfig, ReservoirConfig
from training_utils import Tokenizer, DataLoader, load_text_file, split_text_into_documents

def main():
    parser = argparse.ArgumentParser(description='Train Ultimate RC-LLM')
    parser.add_argument('--text-file', type=str, required=True)
    parser.add_argument('--save-dir', type=str, default='./ultimate_model')
    
    # Ultimate configuration (can override if needed)
    parser.add_argument('--vocab-size', type=int, default=32000)
    parser.add_argument('--reservoir-size', type=int, default=32768)
    parser.add_argument('--num-reservoirs', type=int, default=5)
    parser.add_argument('--input-dim', type=int, default=512)
    parser.add_argument('--seq-length', type=int, default=256)
    parser.add_argument('--max-chars', type=int, default=None)
    
    args = parser.parse_args()
    
    print("=" * 80)
    print("ULTIMATE RC-LLM TRAINING - MAXIMUM QUALITY CONFIGURATION")
    print("=" * 80)
    print(f"\nConfiguration:")
    print(f"  Vocabulary Size:    {args.vocab_size:,}")
    print(f"  Reservoir Size:     {args.reservoir_size:,} neurons per reservoir")
    print(f"  Number Reservoirs:  {args.num_reservoirs}")
    print(f"  Total Neurons:      {args.reservoir_size * args.num_reservoirs:,}")
    print(f"  Input Dimension:    {args.input_dim}")
    print(f"  Sequence Length:    {args.seq_length}")
    print(f"  Estimated Time:     8-12 hours")
    print("=" * 80)
    
    start_time = time.time()
    
    # Load text
    print(f"\n[1/7] Loading text from {args.text_file}...")
    text = load_text_file(args.text_file, max_chars=args.max_chars)
    print(f"  ✓ Loaded {len(text):,} characters ({len(text)/1e6:.1f} MB)")
    
    # Split into documents
    print("\n[2/7] Splitting into documents...")
    docs = split_text_into_documents(text, doc_length=2000, overlap=200)
    print(f"  ✓ Created {len(docs):,} documents")
    
    # Train tokenizer
    print("\n[3/7] Training tokenizer...")
    tokenizer = Tokenizer(vocab_size=args.vocab_size, level='word')
    tokenizer.train(docs)
    actual_vocab = len(tokenizer.token_to_id)
    print(f"  ✓ Vocabulary: {actual_vocab:,} tokens")
    
    # Create sequences
    print("\n[4/7] Creating training sequences...")
    print(f"  This may take a few minutes for large datasets...")
    loader = DataLoader(
        docs, 
        tokenizer, 
        sequence_length=args.seq_length,
        stride=args.seq_length // 2  # 50% overlap
    )
    sequences = loader.get_sequences()
    print(f"  ✓ Created {len(sequences):,} training sequences")
    print(f"  ✓ Total training tokens: ~{len(sequences) * args.seq_length:,}")
    
    # Create multi-scale reservoirs
    print("\n[5/7] Initializing model with multi-scale reservoirs...")
    reservoirs = []
    
    # Create reservoirs with exponentially increasing leak rates
    leak_rates = [0.03, 0.07, 0.15, 0.30, 0.50][:args.num_reservoirs]
    spectral_radii = [0.95, 0.92, 0.90, 0.88, 0.85][:args.num_reservoirs]
    
    for i in range(args.num_reservoirs):
        res = ReservoirConfig(
            size=args.reservoir_size,
            spectral_radius=spectral_radii[i],
            sparsity=0.01,  # Very sparse for large reservoirs
            input_scaling=0.5,
            leak_rate=leak_rates[i],
            activation='tanh',
            bias_scaling=0.1
        )
        reservoirs.append(res)
        print(f"  Reservoir {i+1}: leak={leak_rates[i]:.2f}, ρ={spectral_radii[i]:.2f}, "
              f"size={args.reservoir_size:,}")
    
    config = ModelConfig(
        vocab_size=actual_vocab,
        input_dim=args.input_dim,
        reservoirs=reservoirs,
        ridge_lambda=5e-4,  # Lower regularization for large models
        washout_steps=100,  # Longer washout for better initialization
        use_bias=True,
        random_seed=42
    )
    
    total_neurons = config.total_reservoir_size
    readout_params = actual_vocab * total_neurons
    
    print(f"\n  Model Statistics:")
    print(f"    Total reservoir neurons: {total_neurons:,}")
    print(f"    Readout parameters:      {readout_params:,}")
    print(f"    Memory estimate:         ~{readout_params * 4 / 1e9:.2f} GB")
    
    model = RCLLM(config)
    
    # Collect states
    print("\n[6/7] Collecting reservoir states...")
    print("  This is the longest step - may take 2-6 hours for massive datasets")
    print("  Progress will be shown every 100 sequences...")
    
    state_start = time.time()
    X, Y = model.collect_states(sequences, verbose=True)
    state_time = time.time() - state_start
    
    print(f"  ✓ State collection completed in {state_time/3600:.1f} hours")
    print(f"  ✓ State matrix: {X.shape[0]:,} x {X.shape[1]:,}")
    
    # Train readout
    print("\n[7/7] Training readout layer...")
    print("  This may take 30 minutes to 2 hours for very large models...")
    
    train_start = time.time()
    stats = model.train_readout(X, Y, verbose=True)
    train_time = time.time() - train_start
    
    print(f"  ✓ Readout training completed in {train_time/60:.1f} minutes")
    print(f"\n  Training Statistics:")
    print(f"    Accuracy:   {stats['train_accuracy']:.4f} ({stats['train_accuracy']*100:.2f}%)")
    print(f"    Perplexity: {stats['train_perplexity']:.2f}")
    
    # Generate test samples
    print("\n" + "=" * 80)
    print("TESTING MODEL WITH SAMPLE GENERATIONS")
    print("=" * 80)
    
    test_prompts = [
        "Machine learning is",
        "Artificial intelligence",
        "The theory of",
        "In computer science",
        "The study of"
    ]
    
    for prompt in test_prompts:
        prompt_tokens = tokenizer.encode(prompt, add_special_tokens=False)
        generated = model.generate(
            prompt_tokens, 
            max_length=40, 
            temperature=0.5, 
            top_k=50
        )
        generated_text = tokenizer.decode(generated)
        print(f"\nPrompt: '{prompt}'")
        print(f"→ {generated_text}")
    
    # Save model
    print("\n" + "=" * 80)
    print("SAVING MODEL")
    print("=" * 80)
    
    save_start = time.time()
    save_path = Path(args.save_dir)
    save_path.mkdir(parents=True, exist_ok=True)
    
    model.save(args.save_dir)
    tokenizer.save(f"{args.save_dir}/tokenizer.json")
    
    # Save training info
    with open(f"{args.save_dir}/training_info.txt", 'w') as f:
        f.write("ULTIMATE RC-LLM - Training Information\n")
        f.write("=" * 80 + "\n\n")
        f.write(f"Training Date: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Text File: {args.text_file}\n")
        f.write(f"Characters: {len(text):,}\n")
        f.write(f"Documents: {len(docs):,}\n")
        f.write(f"Training Sequences: {len(sequences):,}\n\n")
        f.write(f"Model Configuration:\n")
        f.write(f"  Vocabulary: {actual_vocab:,}\n")
        f.write(f"  Input Dimension: {args.input_dim}\n")
        f.write(f"  Reservoir Size: {args.reservoir_size:,} x {args.num_reservoirs}\n")
        f.write(f"  Total Neurons: {total_neurons:,}\n")
        f.write(f"  Sequence Length: {args.seq_length}\n\n")
        f.write(f"Training Results:\n")
        f.write(f"  Accuracy: {stats['train_accuracy']:.4f}\n")
        f.write(f"  Perplexity: {stats['train_perplexity']:.2f}\n\n")
        f.write(f"Timing:\n")
        f.write(f"  State Collection: {state_time/3600:.2f} hours\n")
        f.write(f"  Readout Training: {train_time/60:.1f} minutes\n")
        f.write(f"  Total Time: {(time.time()-start_time)/3600:.2f} hours\n")
    
    save_time = time.time() - save_start
    total_time = time.time() - start_time
    
    print(f"\n  ✓ Model saved to: {args.save_dir}")
    print(f"  ✓ Save time: {save_time/60:.1f} minutes")
    
    # Final summary
    print("\n" + "=" * 80)
    print("TRAINING COMPLETE - SUMMARY")
    print("=" * 80)
    print(f"\nTotal Training Time: {total_time/3600:.2f} hours")
    print(f"  State Collection: {state_time/3600:.2f} hours ({state_time/total_time*100:.1f}%)")
    print(f"  Readout Training: {train_time/60:.1f} min ({train_time/total_time*100:.1f}%)")
    print(f"  Other (data prep): {(total_time-state_time-train_time)/60:.1f} min")
    
    print(f"\nModel Quality Metrics:")
    print(f"  Training Accuracy: {stats['train_accuracy']:.4f}")
    print(f"  Training Perplexity: {stats['train_perplexity']:.2f}")
    
    print(f"\nModel Size:")
    print(f"  Total Parameters: {readout_params:,}")
    print(f"  Disk Space: ~{readout_params * 4 / 1e9:.2f} GB")
    
    print(f"\nTo use your model:")
    print(f"  python qa_interface.py --model-dir {args.save_dir}")
    
    print("\n" + "=" * 80)
    print("SUCCESS! You now have a state-of-the-art RC-LLM!")
    print("=" * 80)


if __name__ == '__main__':
    main()
