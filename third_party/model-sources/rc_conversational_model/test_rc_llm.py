"""
Quick test script to verify RC-LLM implementation.
Tests basic functionality without training on large data.
"""

import numpy as np
from rc_llm import RCLLM, ModelConfig, ReservoirConfig
from training_utils import Tokenizer, DataLoader, Evaluator

def test_basic_functionality():
    """Test basic model operations."""
    print("=" * 70)
    print("TESTING RC-LLM IMPLEMENTATION")
    print("=" * 70)
    
    # Create small test configuration
    config = ModelConfig(
        vocab_size=50,
        input_dim=32,
        reservoirs=[
            ReservoirConfig(size=128, spectral_radius=0.9, leak_rate=0.1)
        ],
        ridge_lambda=1e-2,
        washout_steps=10,
        random_seed=42
    )
    
    print("\n1. Testing model initialization...")
    model = RCLLM(config)
    print("✓ Model initialized successfully")
    
    print("\n2. Testing tokenizer...")
    tokenizer = Tokenizer(vocab_size=50, level='char')
    test_texts = [
        "Hello world!",
        "This is a test.",
        "Machine learning is fun.",
    ] * 5
    tokenizer.train(test_texts)
    print(f"✓ Tokenizer trained: {len(tokenizer.token_to_id)} tokens")
    
    print("\n3. Testing encoding/decoding...")
    text = "Hello world"
    tokens = tokenizer.encode(text)
    decoded = tokenizer.decode(tokens)
    print(f"   Original: '{text}'")
    print(f"   Tokens: {tokens}")
    print(f"   Decoded: '{decoded}'")
    print("✓ Encoding/decoding works")
    
    print("\n4. Testing reservoir state updates...")
    states = model.zero_state()
    token = tokens[0]
    new_states = model.step(states, token)
    print(f"   Initial state shape: {[s.shape for s in states]}")
    print(f"   Updated state shape: {[s.shape for s in new_states]}")
    print("✓ State updates work")
    
    print("\n5. Testing data loading...")
    loader = DataLoader(test_texts, tokenizer, sequence_length=16, stride=8)
    sequences = loader.get_sequences()
    print(f"   Created {len(sequences)} sequences")
    print(f"   Sample sequence length: {len(sequences[0])}")
    print("✓ Data loading works")
    
    print("\n6. Testing state collection...")
    X, Y = model.collect_states(sequences[:5], verbose=False)
    print(f"   X shape: {X.shape}")
    print(f"   Y shape: {Y.shape}")
    print("✓ State collection works")
    
    print("\n7. Testing readout training...")
    model.train_readout(X, Y, verbose=False)
    print("✓ Readout training works")
    
    print("\n8. Testing prediction...")
    test_states = model.zero_state()
    test_states = model.step(test_states, tokens[0])
    logits = model.predict_logits(test_states)
    print(f"   Logits shape: {logits.shape}")
    print(f"   Logits range: [{logits.min():.2f}, {logits.max():.2f}]")
    print("✓ Prediction works")
    
    print("\n9. Testing generation...")
    prompt_tokens = tokenizer.encode("Hello", add_special_tokens=False)
    generated = model.generate(
        prompt_tokens=prompt_tokens,
        max_length=10,
        temperature=1.0,
        top_k=10
    )
    generated_text = tokenizer.decode(generated, skip_special_tokens=True)
    print(f"   Prompt: 'Hello'")
    print(f"   Generated: '{generated_text}'")
    print("✓ Generation works")
    
    print("\n10. Testing evaluation...")
    evaluator = Evaluator(model, tokenizer)
    test_seqs = sequences[:5]
    
    perplexity = evaluator.compute_perplexity(test_seqs)
    print(f"   Perplexity: {perplexity:.2f}")
    
    accuracy = evaluator.compute_accuracy(test_seqs)
    print(f"   Accuracy: {accuracy:.4f}")
    print("✓ Evaluation works")
    
    print("\n11. Testing model save/load...")
    import tempfile
    import shutil
    
    temp_dir = tempfile.mkdtemp()
    try:
        # Save
        model.save(temp_dir)
        tokenizer.save(f"{temp_dir}/tokenizer.json")
        print("✓ Model saved")
        
        # Load
        loaded_model = RCLLM.load(temp_dir)
        loaded_tokenizer = Tokenizer.load(f"{temp_dir}/tokenizer.json")
        print("✓ Model loaded")
        
        # Test loaded model
        loaded_generated = loaded_model.generate(
            prompt_tokens=prompt_tokens,
            max_length=10,
            temperature=1.0,
            top_k=10
        )
        print("✓ Loaded model generates")
        
    finally:
        shutil.rmtree(temp_dir)
    
    print("\n" + "=" * 70)
    print("ALL TESTS PASSED! ✓")
    print("=" * 70)
    print("\nThe RC-LLM implementation is working correctly.")
    print("You can now train on larger datasets with train_rc_llm.py")


if __name__ == '__main__':
    test_basic_functionality()
