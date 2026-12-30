"""
Question-Answering Interface for RC-LLM.

This script provides a Q&A interface that formats questions properly
and extracts answers from the model's generation.
"""

import argparse
from pathlib import Path
import re

from rc_llm import RCLLM
from training_utils import Tokenizer, Evaluator


class QAInterface:
    """Question-answering interface for RC-LLM."""
    
    def __init__(self, model: RCLLM, tokenizer: Tokenizer):
        self.model = model
        self.tokenizer = tokenizer
        self.evaluator = Evaluator(model, tokenizer)
    
    def format_qa_prompt(self, question: str, style: str = 'simple') -> str:
        """
        Format a question into a prompt that encourages answering.
        
        Args:
            question: The user's question
            style: Prompt style ('simple', 'instructive', 'conversational')
        
        Returns:
            Formatted prompt string
        """
        if style == 'simple':
            # Simple format
            return f"Q: {question}\nA:"
        
        elif style == 'instructive':
            # More instructive format
            return f"Question: {question}\nAnswer:"
        
        elif style == 'conversational':
            # Conversational format
            return f"User: {question}\nAssistant:"
        
        elif style == 'direct':
            # Just the question (for models trained on direct Q&A)
            return question
        
        else:
            raise ValueError(f"Unknown style: {style}")
    
    def extract_answer(self, generated_text: str, question: str, style: str = 'simple') -> str:
        """
        Extract the answer portion from generated text.
        
        Args:
            generated_text: Full generated text
            question: Original question
            style: Prompt style used
        
        Returns:
            Extracted answer
        """
        # Remove the question part
        if style == 'simple':
            # Split on "A:" and take everything after
            parts = generated_text.split("A:", 1)
            if len(parts) > 1:
                answer = parts[1]
            else:
                answer = generated_text
        
        elif style == 'instructive':
            parts = generated_text.split("Answer:", 1)
            if len(parts) > 1:
                answer = parts[1]
            else:
                answer = generated_text
        
        elif style == 'conversational':
            parts = generated_text.split("Assistant:", 1)
            if len(parts) > 1:
                answer = parts[1]
            else:
                answer = generated_text
        
        else:
            # For 'direct' style, the whole generation is the answer
            answer = generated_text.replace(question, "", 1)
        
        # Clean up the answer
        answer = answer.strip()
        
        # Stop at next question marker if present
        for marker in ["\nQ:", "\nQuestion:", "\nUser:", "\n\n"]:
            if marker in answer:
                answer = answer.split(marker)[0]
        
        # Truncate at first double newline (end of paragraph)
        if "\n\n" in answer:
            answer = answer.split("\n\n")[0]
        
        return answer.strip()
    
    def ask(self, 
            question: str,
            style: str = 'simple',
            max_length: int = 100,
            temperature: float = 0.7,
            top_k: int = 40,
            top_p: float = None,
            return_full: bool = False) -> str:
        """
        Ask a question and get an answer.
        
        Args:
            question: The question to ask
            style: Prompt formatting style
            max_length: Maximum tokens to generate
            temperature: Sampling temperature
            top_k: Top-k sampling
            top_p: Top-p (nucleus) sampling
            return_full: If True, return full generation instead of extracted answer
        
        Returns:
            Answer string
        """
        # Format the question
        prompt = self.format_qa_prompt(question, style)
        
        # Generate
        generated = self.evaluator.generate_samples(
            [prompt],
            max_length=max_length,
            temperature=temperature,
            top_k=top_k
        )[0]
        
        if return_full:
            return generated
        
        # Extract answer
        answer = self.extract_answer(generated, question, style)
        
        return answer
    
    def batch_ask(self, 
                  questions: list,
                  style: str = 'simple',
                  max_length: int = 100,
                  temperature: float = 0.7,
                  top_k: int = 40) -> list:
        """
        Ask multiple questions.
        
        Args:
            questions: List of questions
            style: Prompt formatting style
            max_length: Maximum tokens to generate
            temperature: Sampling temperature
            top_k: Top-k sampling
        
        Returns:
            List of answers
        """
        answers = []
        for question in questions:
            answer = self.ask(
                question,
                style=style,
                max_length=max_length,
                temperature=temperature,
                top_k=top_k
            )
            answers.append(answer)
        
        return answers


def interactive_qa(qa_interface: QAInterface, args):
    """Run interactive Q&A session."""
    print("\n" + "=" * 70)
    print("RC-LLM QUESTION-ANSWERING INTERFACE")
    print("=" * 70)
    print("Ask questions and get answers from the model.")
    print("\nCommands:")
    print("  /style <type>  - Set prompt style (simple/instructive/conversational/direct)")
    print("  /temp <value>  - Set temperature (default: 0.7)")
    print("  /len <value>   - Set max length (default: 100)")
    print("  /topk <value>  - Set top-k (default: 40)")
    print("  /full          - Toggle full output (default: extract answer only)")
    print("  /help          - Show this help")
    print("  quit/exit      - Exit")
    print("=" * 70)
    
    style = args.style
    temperature = args.temperature
    max_length = args.max_length
    top_k = args.top_k
    return_full = False
    
    while True:
        try:
            question = input("\n❓ Question: ").strip()
            
            if question.lower() in ['quit', 'exit', 'q']:
                print("Goodbye!")
                break
            
            # Handle commands
            if question.startswith('/style '):
                style = question.split()[1]
                print(f"Prompt style set to: {style}")
                continue
            elif question.startswith('/temp '):
                temperature = float(question.split()[1])
                print(f"Temperature set to: {temperature}")
                continue
            elif question.startswith('/len '):
                max_length = int(question.split()[1])
                print(f"Max length set to: {max_length}")
                continue
            elif question.startswith('/topk '):
                top_k = int(question.split()[1])
                print(f"Top-k set to: {top_k}")
                continue
            elif question == '/full':
                return_full = not return_full
                print(f"Full output: {'ON' if return_full else 'OFF'}")
                continue
            elif question == '/help':
                print("\nCommands:")
                print("  /style <type>  - simple, instructive, conversational, direct")
                print("  /temp <value>  - temperature (0.1-2.0)")
                print("  /len <value>   - max tokens (10-500)")
                print("  /topk <value>  - top-k sampling (1-100)")
                print("  /full          - toggle full/extracted output")
                continue
            
            if not question:
                continue
            
            # Get answer
            print(f"\n💭 Thinking... (style={style}, temp={temperature})")
            
            answer = qa_interface.ask(
                question,
                style=style,
                max_length=max_length,
                temperature=temperature,
                top_k=top_k,
                return_full=return_full
            )
            
            print(f"\n✅ Answer: {answer}")
            
        except KeyboardInterrupt:
            print("\nGoodbye!")
            break
        except Exception as e:
            print(f"❌ Error: {e}")


def batch_qa_from_file(qa_interface: QAInterface, questions_file: str, args):
    """Process questions from a file."""
    print("\n" + "=" * 70)
    print("BATCH Q&A MODE")
    print("=" * 70)
    
    # Load questions
    with open(questions_file, 'r') as f:
        questions = [line.strip() for line in f if line.strip()]
    
    print(f"Loaded {len(questions)} questions from {questions_file}")
    
    # Get answers
    print(f"\nGenerating answers (style={args.style}, temp={args.temperature})...\n")
    
    for i, question in enumerate(questions, 1):
        print(f"\n{'='*70}")
        print(f"Question {i}/{len(questions)}: {question}")
        print('='*70)
        
        answer = qa_interface.ask(
            question,
            style=args.style,
            max_length=args.max_length,
            temperature=args.temperature,
            top_k=args.top_k
        )
        
        print(f"Answer: {answer}")
    
    # Save to file if requested
    if args.output_file:
        with open(args.output_file, 'w') as f:
            for question, answer in zip(questions, 
                qa_interface.batch_ask(questions, args.style, args.max_length, 
                                      args.temperature, args.top_k)):
                f.write(f"Q: {question}\n")
                f.write(f"A: {answer}\n")
                f.write("-" * 70 + "\n")
        print(f"\n✅ Answers saved to {args.output_file}")


def main():
    parser = argparse.ArgumentParser(description='RC-LLM Question Answering')
    parser.add_argument('--model-dir', type=str, required=True,
                       help='Directory containing saved model')
    parser.add_argument('--mode', type=str, default='interactive',
                       choices=['interactive', 'batch', 'single'],
                       help='Q&A mode')
    parser.add_argument('--question', type=str, default=None,
                       help='Single question (for single mode)')
    parser.add_argument('--questions-file', type=str, default=None,
                       help='File with questions (for batch mode)')
    parser.add_argument('--output-file', type=str, default=None,
                       help='Output file for batch mode')
    parser.add_argument('--style', type=str, default='simple',
                       choices=['simple', 'instructive', 'conversational', 'direct'],
                       help='Prompt formatting style')
    parser.add_argument('--temperature', type=float, default=0.7,
                       help='Sampling temperature')
    parser.add_argument('--max-length', type=int, default=100,
                       help='Maximum generation length')
    parser.add_argument('--top-k', type=int, default=40,
                       help='Top-k sampling')
    
    args = parser.parse_args()
    
    print("=" * 70)
    print("RC-LLM Q&A SYSTEM")
    print("=" * 70)
    
    # Load model
    print(f"\nLoading model from {args.model_dir}...")
    model = RCLLM.load(args.model_dir)
    
    # Load tokenizer
    tokenizer_path = Path(args.model_dir) / "tokenizer.json"
    print(f"Loading tokenizer from {tokenizer_path}...")
    tokenizer = Tokenizer.load(str(tokenizer_path))
    
    print("\n✅ Model loaded successfully!")
    
    # Create Q&A interface
    qa_interface = QAInterface(model, tokenizer)
    
    # Run appropriate mode
    if args.mode == 'interactive':
        interactive_qa(qa_interface, args)
    
    elif args.mode == 'batch':
        if args.questions_file is None:
            print("Error: --questions-file required for batch mode")
            return
        batch_qa_from_file(qa_interface, args.questions_file, args)
    
    elif args.mode == 'single':
        if args.question is None:
            print("Error: --question required for single mode")
            return
        
        print(f"\nQuestion: {args.question}")
        answer = qa_interface.ask(
            args.question,
            style=args.style,
            max_length=args.max_length,
            temperature=args.temperature,
            top_k=args.top_k
        )
        print(f"Answer: {answer}")


if __name__ == '__main__':
    main()
