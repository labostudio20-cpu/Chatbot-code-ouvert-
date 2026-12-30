"""
End-to-end example: Train RC-LLM on Shakespeare text.

This script demonstrates the complete workflow:
1. Download sample data (or use provided text)
2. Train tokenizer
3. Configure and train model
4. Evaluate performance
5. Generate samples
6. Save model
"""

from rc_llm import RCLLM, ModelConfig, ReservoirConfig
from training_utils import (
    Tokenizer, DataLoader, Evaluator, 
    split_text_into_documents, train_model
)
import numpy as np


# Sample Shakespeare text (excerpt)
SAMPLE_TEXT = """
To be, or not to be, that is the question:
Whether 'tis nobler in the mind to suffer
The slings and arrows of outrageous fortune,
Or to take arms against a sea of troubles
And by opposing end them. To die—to sleep,
No more; and by a sleep to say we end
The heart-ache and the thousand natural shocks
That flesh is heir to: 'tis a consummation
Devoutly to be wish'd. To die, to sleep;
To sleep, perchance to dream—ay, there's the rub:
For in that sleep of death what dreams may come,
When we have shuffled off this mortal coil,
Must give us pause—there's the respect
That makes calamity of so long life.
For who would bear the whips and scorns of time,
Th'oppressor's wrong, the proud man's contumely,
The pangs of dispriz'd love, the law's delay,
The insolence of office, and the spurns
That patient merit of th'unworthy takes,
When he himself might his quietus make
With a bare bodkin? Who would fardels bear,
To grunt and sweat under a weary life,
But that the dread of something after death,
The undiscovere'd country, from whose bourn
No traveller returns, puzzles the will,
And makes us rather bear those ills we have
Than fly to others that we know not of?
Thus conscience doth make cowards of us all,
And thus the native hue of resolution
Is sicklied o'er with the pale cast of thought,
And enterprises of great pith and moment
With this regard their currents turn awry
And lose the name of action.
""" * 10  # Replicate for more training data


def main():
    print("=" * 80)
    print(" RC-LLM END-TO-END EXAMPLE: SHAKESPEARE TEXT GENERATION")
    print("=" * 80)
    
    # ========================================================================
    # STEP 1: PREPARE DATA
    # ========================================================================
    print("\n" + "=" * 80)
    print("STEP 1: DATA PREPARATION")
    print("=" * 80)
    
    # Split into documents
    documents = split_text_into_documents(
        SAMPLE_TEXT, 
        doc_length=500, 
        overlap=50
    )
    print(f"Split text into {len(documents)} documents")
    
    # Split train/val
    split_idx = int(0.9 * len(documents))
    train_docs = documents[:split_idx]
    val_docs = documents[split_idx:]
    print(f"Training documents: {len(train_docs)}")
    print(f"Validation documents: {len(val_docs)}")
    
    # ========================================================================
    # STEP 2: TRAIN TOKENIZER
    # ========================================================================
    print("\n" + "=" * 80)
    print("STEP 2: TOKENIZER TRAINING")
    print("=" * 80)
    
    tokenizer = Tokenizer(vocab_size=300, level='char')
    tokenizer.train(train_docs)
    
    actual_vocab_size = len(tokenizer.token_to_id)
    print(f"\nActual vocabulary size: {actual_vocab_size}")
    print(f"Sample tokens: {list(tokenizer.token_to_id.keys())[:20]}")
    
    # ========================================================================
    # STEP 3: CREATE DATA LOADERS
    # ========================================================================
    print("\n" + "=" * 80)
    print("STEP 3: DATA LOADING")
    print("=" * 80)
    
    train_loader = DataLoader(
        train_docs, 
        tokenizer, 
        sequence_length=128,
        stride=64
    )
    
    val_loader = DataLoader(
        val_docs,
        tokenizer,
        sequence_length=128,
        stride=128
    )
    
    train_sequences = train_loader.get_sequences()
    val_sequences = val_loader.get_sequences()
    
    print(f"Training sequences: {len(train_sequences)}")
    print(f"Validation sequences: {len(val_sequences)}")
    print(f"Total training tokens: ~{len(train_sequences) * 128:,}")
    
    # ========================================================================
    # STEP 4: CONFIGURE MODEL
    # ========================================================================
    print("\n" + "=" * 80)
    print("STEP 4: MODEL CONFIGURATION")
    print("=" * 80)
    
    # Create multi-scale reservoirs for better memory
    reservoirs = [
        ReservoirConfig(
            size=2048,
            spectral_radius=0.9,
            sparsity=0.02,
            input_scaling=0.5,
            leak_rate=0.05,  # Slow - long-term patterns
            activation='tanh'
        ),
        ReservoirConfig(
            size=2048,
            spectral_radius=0.9,
            sparsity=0.02,
            input_scaling=0.5,
            leak_rate=0.15,  # Medium - medium-term patterns
            activation='tanh'
        ),
    ]
    
    config = ModelConfig(
        vocab_size=actual_vocab_size,
        input_dim=128,
        reservoirs=reservoirs,
        ridge_lambda=1e-3,
        washout_steps=50,
        use_bias=True,
        random_seed=42
    )
    
    print("\nModel configuration:")
    print(f"  Vocabulary: {config.vocab_size}")
    print(f"  Input dimension: {config.input_dim}")
    print(f"  Number of reservoirs: {len(config.reservoirs)}")
    print(f"  Total reservoir size: {config.total_reservoir_size}")
    print(f"  Readout parameters: {config.vocab_size * config.total_reservoir_size:,}")
    
    # ========================================================================
    # STEP 5: INITIALIZE AND TRAIN MODEL
    # ========================================================================
    print("\n" + "=" * 80)
    print("STEP 5: MODEL TRAINING")
    print("=" * 80)
    
    model = RCLLM(config)
    
    results = train_model(
        model,
        train_sequences,
        val_sequences,
        verbose=True
    )
    
    # ========================================================================
    # STEP 6: DETAILED EVALUATION
    # ========================================================================
    print("\n" + "=" * 80)
    print("STEP 6: EVALUATION")
    print("=" * 80)
    
    evaluator = Evaluator(model, tokenizer)
    
    # Perplexity on more validation samples
    val_sample = val_sequences[:50]
    val_perplexity = evaluator.compute_perplexity(val_sample)
    val_accuracy = evaluator.compute_accuracy(val_sample)
    
    print(f"\nValidation Results:")
    print(f"  Perplexity: {val_perplexity:.2f}")
    print(f"  Accuracy: {val_accuracy:.4f} ({val_accuracy*100:.2f}%)")
    print(f"  Training time: {results['train_time']:.1f}s")
    
    # ========================================================================
    # STEP 7: GENERATE SAMPLES
    # ========================================================================
    print("\n" + "=" * 80)
    print("STEP 7: TEXT GENERATION")
    print("=" * 80)
    
    prompts = [
        "To be",
        "The question",
        "To die",
        "Thus conscience",
    ]
    
    print("\nGenerating with different temperatures:\n")
    
    for temperature in [0.5, 0.8, 1.2]:
        print(f"\n{'='*70}")
        print(f"Temperature = {temperature}")
        print('='*70)
        
        samples = evaluator.generate_samples(
            prompts[:2],  # Just first 2 prompts
            max_length=60,
            temperature=temperature,
            top_k=40
        )
        
        for prompt, sample in zip(prompts[:2], samples):
            print(f"\nPrompt: '{prompt}'")
            print(f"→ {sample}")
    
    # ========================================================================
    # STEP 8: ANALYZE MODEL QUALITY
    # ========================================================================
    print("\n" + "=" * 80)
    print("STEP 8: MODEL ANALYSIS")
    print("=" * 80)
    
    # Character-level analysis
    print("\nCharacter-level statistics:")
    
    # Generate longer sample
    sample = evaluator.generate_samples(
        ["To be or not to be"],
        max_length=200,
        temperature=0.8,
        top_k=40
    )[0]
    
    # Count spaces (proxy for word boundaries)
    num_spaces = sample.count(' ')
    num_newlines = sample.count('\n')
    avg_word_length = len(sample) / (num_spaces + 1) if num_spaces > 0 else len(sample)
    
    print(f"  Generated {len(sample)} characters")
    print(f"  Approximate words: {num_spaces + 1}")
    print(f"  Newlines: {num_newlines}")
    print(f"  Avg word length: {avg_word_length:.1f}")
    
    print(f"\nSample output:\n{sample[:300]}...")
    
    # ========================================================================
    # STEP 9: SAVE MODEL
    # ========================================================================
    print("\n" + "=" * 80)
    print("STEP 9: SAVING MODEL")
    print("=" * 80)
    
    save_dir = "./shakespeare_rc_llm"
    model.save(save_dir)
    tokenizer.save(f"{save_dir}/tokenizer.json")
    
    print(f"\nModel saved to: {save_dir}")
    print("\nTo load and use the model:")
    print(f"  from rc_llm import RCLLM")
    print(f"  model = RCLLM.load('{save_dir}')")
    
    # ========================================================================
    # SUMMARY
    # ========================================================================
    print("\n" + "=" * 80)
    print("TRAINING SUMMARY")
    print("=" * 80)
    
    print(f"""
Configuration:
  • Vocabulary size: {actual_vocab_size}
  • Reservoir size: {config.total_reservoir_size:,} neurons
  • Training sequences: {len(train_sequences)}
  • Training time: {results['train_time']:.1f} seconds

Performance:
  • Training accuracy: {results['train_stats']['train_accuracy']:.4f}
  • Validation accuracy: {val_accuracy:.4f}
  • Validation perplexity: {val_perplexity:.2f}

Model Size:
  • Readout parameters: {config.vocab_size * config.total_reservoir_size:,}
  • Reservoir parameters: Fixed (not learned)
  • Total trainable: ~{config.vocab_size * config.total_reservoir_size * 4 / 1024 / 1024:.1f} MB

Key Insights:
  • No gradient descent used - only ridge regression
  • Training is fast and deterministic
  • Quality depends on reservoir size and dynamics
  • Can be improved with larger reservoirs and more data
    """)
    
    print("=" * 80)
    print("TRAINING COMPLETE!")
    print("=" * 80)
    print(f"\nNext steps:")
    print(f"  1. Try inference: python inference_rc_llm.py --model-dir {save_dir}")
    print(f"  2. Evaluate further: python evaluate_rc_llm.py --model-dir {save_dir}")
    print(f"  3. Train on larger dataset with more reservoirs")


if __name__ == '__main__':
    main()
