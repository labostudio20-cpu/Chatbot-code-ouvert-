"""
Interactive inference script for RC-LLM.

Load a trained model and generate text interactively.
"""

import argparse
from pathlib import Path

from rc_llm import RCLLM
from training_utils import Tokenizer, Evaluator


def interactive_generation(model, tokenizer, args):
    """Run interactive text generation loop."""
    print("\n" + "=" * 70)
    print("INTERACTIVE GENERATION MODE")
    print("=" * 70)
    print("Enter prompts to generate text. Type 'quit' or 'exit' to stop.")
    print("Commands:")
    print("  /temp <value>  - Set temperature (default: 0.8)")
    print("  /len <value>   - Set max length (default: 50)")
    print("  /topk <value>  - Set top-k (default: 40)")
    print("  /topp <value>  - Set top-p (default: None)")
    print("=" * 70)
    
    temperature = args.temperature
    max_length = args.max_length
    top_k = args.top_k
    top_p = args.top_p
    
    evaluator = Evaluator(model, tokenizer)
    
    while True:
        try:
            prompt = input("\nPrompt: ").strip()
            
            if prompt.lower() in ['quit', 'exit', 'q']:
                print("Exiting...")
                break
            
            # Handle commands
            if prompt.startswith('/temp '):
                temperature = float(prompt.split()[1])
                print(f"Temperature set to {temperature}")
                continue
            elif prompt.startswith('/len '):
                max_length = int(prompt.split()[1])
                print(f"Max length set to {max_length}")
                continue
            elif prompt.startswith('/topk '):
                top_k = int(prompt.split()[1])
                print(f"Top-k set to {top_k}")
                continue
            elif prompt.startswith('/topp '):
                value = prompt.split()[1]
                top_p = None if value.lower() == 'none' else float(value)
                print(f"Top-p set to {top_p}")
                continue
            
            if not prompt:
                continue
            
            # Generate
            samples = evaluator.generate_samples(
                [prompt],
                max_length=max_length,
                temperature=temperature,
                top_k=top_k
            )
            
            print(f"\nGenerated:\n{samples[0]}")
            
        except KeyboardInterrupt:
            print("\nExiting...")
            break
        except Exception as e:
            print(f"Error: {e}")


def batch_generation(model, tokenizer, prompts_file, args):
    """Generate text for prompts from a file."""
    print("\n" + "=" * 70)
    print("BATCH GENERATION MODE")
    print("=" * 70)
    
    # Load prompts
    with open(prompts_file, 'r') as f:
        prompts = [line.strip() for line in f if line.strip()]
    
    print(f"Loaded {len(prompts)} prompts from {prompts_file}")
    
    evaluator = Evaluator(model, tokenizer)
    
    # Generate for each prompt
    for i, prompt in enumerate(prompts):
        print(f"\n{'=' * 70}")
        print(f"Prompt {i+1}/{len(prompts)}: '{prompt}'")
        print("=" * 70)
        
        samples = evaluator.generate_samples(
            [prompt],
            max_length=args.max_length,
            temperature=args.temperature,
            top_k=args.top_k
        )
        
        print(f"Generated:\n{samples[0]}")


def main():
    parser = argparse.ArgumentParser(description='RC-LLM Inference')
    parser.add_argument('--model-dir', type=str, required=True,
                       help='Directory containing saved model')
    parser.add_argument('--mode', type=str, default='interactive',
                       choices=['interactive', 'batch'],
                       help='Inference mode')
    parser.add_argument('--prompts-file', type=str, default=None,
                       help='File with prompts (for batch mode)')
    parser.add_argument('--temperature', type=float, default=0.8,
                       help='Sampling temperature')
    parser.add_argument('--max-length', type=int, default=50,
                       help='Maximum generation length')
    parser.add_argument('--top-k', type=int, default=40,
                       help='Top-k sampling')
    parser.add_argument('--top-p', type=float, default=None,
                       help='Top-p (nucleus) sampling')
    
    args = parser.parse_args()
    
    print("=" * 70)
    print("RC-LLM INFERENCE")
    print("=" * 70)
    
    # Load model
    print(f"\nLoading model from {args.model_dir}...")
    model = RCLLM.load(args.model_dir)
    
    # Load tokenizer
    tokenizer_path = Path(args.model_dir) / "tokenizer.json"
    print(f"Loading tokenizer from {tokenizer_path}...")
    tokenizer = Tokenizer.load(str(tokenizer_path))
    
    print("\nModel loaded successfully!")
    print(f"Vocabulary size: {len(tokenizer.token_to_id)}")
    print(f"Total reservoir size: {model.config.total_reservoir_size}")
    
    # Run inference
    if args.mode == 'interactive':
        interactive_generation(model, tokenizer, args)
    elif args.mode == 'batch':
        if args.prompts_file is None:
            print("Error: --prompts-file required for batch mode")
            return
        batch_generation(model, tokenizer, args.prompts_file, args)


if __name__ == '__main__':
    main()
