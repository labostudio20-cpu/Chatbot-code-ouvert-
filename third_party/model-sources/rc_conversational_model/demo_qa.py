"""
Quick demo of Q&A functionality.

This demonstrates the Q&A interface using a simple model.
"""

from rc_llm import RCLLM, ModelConfig, ReservoirConfig
from training_utils import Tokenizer, DataLoader, train_model
from qa_interface import QAInterface


def create_qa_training_data():
    """Create simple Q&A training data."""
    qa_pairs = [
        "Q: What is the sky?\nA: The sky is blue and vast.",
        "Q: What is water?\nA: Water is a clear liquid.",
        "Q: What is fire?\nA: Fire is hot and bright.",
        "Q: What is earth?\nA: Earth is solid ground.",
        "Q: What is wind?\nA: Wind is moving air.",
        "Q: What is rain?\nA: Rain is water falling from clouds.",
        "Q: What is snow?\nA: Snow is frozen water crystals.",
        "Q: What is thunder?\nA: Thunder is the sound of lightning.",
        "Q: What is a tree?\nA: A tree is a tall plant with branches.",
        "Q: What is grass?\nA: Grass is a green plant that covers the ground.",
        "Q: What is a flower?\nA: A flower is a colorful plant.",
        "Q: What is the sun?\nA: The sun is a bright star in the sky.",
        "Q: What is the moon?\nA: The moon orbits the earth.",
        "Q: What are stars?\nA: Stars are distant suns in space.",
        "Q: What is day?\nA: Day is when the sun shines.",
        "Q: What is night?\nA: Night is when it is dark.",
    ]
    
    # Repeat to get more training data
    return qa_pairs * 20


def main():
    print("=" * 70)
    print("Q&A INTERFACE DEMO")
    print("=" * 70)
    
    print("\n1. Creating Q&A training data...")
    qa_texts = create_qa_training_data()
    print(f"   Created {len(qa_texts)} Q&A examples")
    
    print("\n2. Training tokenizer...")
    tokenizer = Tokenizer(vocab_size=200, level='char')
    tokenizer.train(qa_texts)
    print(f"   Vocabulary size: {len(tokenizer.token_to_id)}")
    
    print("\n3. Creating data loader...")
    loader = DataLoader(qa_texts, tokenizer, sequence_length=64, stride=32)
    sequences = loader.get_sequences()
    print(f"   Training sequences: {len(sequences)}")
    
    print("\n4. Initializing model...")
    config = ModelConfig(
        vocab_size=len(tokenizer.token_to_id),
        input_dim=64,
        reservoirs=[ReservoirConfig(size=512, leak_rate=0.1)],
        ridge_lambda=1e-2,
        washout_steps=20
    )
    model = RCLLM(config)
    
    print("\n5. Training model...")
    train_model(model, sequences, verbose=False)
    print("   ✓ Training complete!")
    
    print("\n6. Creating Q&A interface...")
    qa = QAInterface(model, tokenizer)
    
    print("\n" + "=" * 70)
    print("TESTING Q&A INTERFACE")
    print("=" * 70)
    
    # Test questions
    test_questions = [
        "What is water?",
        "What is fire?",
        "What is the sun?",
        "What is rain?",
        "What is a tree?",
    ]
    
    print("\nTrying different prompt styles:\n")
    
    for style in ['simple', 'instructive', 'conversational']:
        print(f"\n{'='*70}")
        print(f"STYLE: {style.upper()}")
        print('='*70)
        
        for question in test_questions[:3]:  # First 3 questions
            answer = qa.ask(
                question,
                style=style,
                max_length=50,
                temperature=0.5,
                return_full=False
            )
            
            print(f"\nQ: {question}")
            print(f"A: {answer}")
    
    print("\n" + "=" * 70)
    print("DEMO COMPLETE")
    print("=" * 70)
    print("\nKey observations:")
    print("  • Different styles produce different outputs")
    print("  • Model trained on Q&A format performs better for Q&A")
    print("  • Lower temperature (0.5) gives more focused answers")
    print("  • Quality depends on training data and model size")
    print("\nTo use Q&A with your own model:")
    print("  1. Train on Q&A formatted data")
    print("  2. Use: python qa_interface.py --model-dir ./your_model")


if __name__ == '__main__':
    main()
