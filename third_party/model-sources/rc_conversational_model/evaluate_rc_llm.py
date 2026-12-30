"""
Evaluation script for RC-LLM with comprehensive diagnostics.
"""

import numpy as np
from scipy import linalg
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt

from rc_llm import RCLLM
from training_utils import Tokenizer, DataLoader, Evaluator, load_text_file, split_text_into_documents


def analyze_reservoir_dynamics(model, sequences, num_samples=100):
    """
    Analyze reservoir state dynamics.
    
    Args:
        model: RC-LLM model
        sequences: Token sequences
        num_samples: Number of sequences to analyze
    
    Returns:
        Dictionary with analysis results
    """
    print("\nAnalyzing reservoir dynamics...")
    
    # Sample sequences
    sample_seqs = sequences[:num_samples]
    
    # Collect states
    all_states = []
    for seq in sample_seqs:
        states = model.zero_state()
        for token in seq:
            states = model.step(states, token)
            concat_state = model.get_concatenated_state(states)
            all_states.append(concat_state)
    
    # Convert to array
    state_matrix = np.array(all_states).T  # (N, T)
    
    # Compute statistics
    results = {}
    
    # 1. State activation statistics
    results['mean_activation'] = np.mean(np.abs(state_matrix))
    results['std_activation'] = np.std(state_matrix)
    results['max_activation'] = np.max(np.abs(state_matrix))
    
    # 2. Saturation analysis (for tanh)
    saturation = np.mean(np.abs(state_matrix) > 0.9)
    results['saturation_rate'] = saturation
    
    # 3. Autocorrelation of reservoir units
    autocorr = []
    for i in range(min(100, state_matrix.shape[0])):  # Sample units
        unit_signal = state_matrix[i, :]
        if len(unit_signal) > 10:
            # Compute autocorrelation at lag 1
            corr = np.corrcoef(unit_signal[:-1], unit_signal[1:])[0, 1]
            if not np.isnan(corr):
                autocorr.append(corr)
    results['mean_autocorr'] = np.mean(autocorr) if autocorr else 0.0
    
    # 4. Singular value spectrum
    try:
        U, s, Vt = linalg.svd(state_matrix[:, :1000], full_matrices=False)
        results['singular_values'] = s
        results['effective_rank'] = np.sum(s > 0.01 * s[0])
    except:
        results['singular_values'] = None
        results['effective_rank'] = None
    
    print(f"  Mean activation: {results['mean_activation']:.4f}")
    print(f"  Saturation rate: {results['saturation_rate']:.4f}")
    print(f"  Mean autocorrelation: {results['mean_autocorr']:.4f}")
    if results['effective_rank'] is not None:
        print(f"  Effective rank: {results['effective_rank']}")
    
    return results


def plot_diagnostics(results, save_path):
    """Plot diagnostic results."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # 1. Singular values
    if results['reservoir_dynamics']['singular_values'] is not None:
        sv = results['reservoir_dynamics']['singular_values']
        axes[0, 0].semilogy(sv[:100], 'b-', linewidth=2)
        axes[0, 0].set_xlabel('Index')
        axes[0, 0].set_ylabel('Singular Value')
        axes[0, 0].set_title('Singular Value Spectrum')
        axes[0, 0].grid(True, alpha=0.3)
    
    # 2. Perplexity comparison
    metrics = ['Train Perplexity', 'Val Perplexity']
    values = [
        results.get('train_perplexity', 0),
        results.get('val_perplexity', 0)
    ]
    if values[0] > 0 and values[1] > 0:
        axes[0, 1].bar(metrics, values, color=['blue', 'orange'])
        axes[0, 1].set_ylabel('Perplexity')
        axes[0, 1].set_title('Perplexity Comparison')
        axes[0, 1].grid(True, alpha=0.3, axis='y')
    
    # 3. Accuracy comparison
    metrics = ['Train Accuracy', 'Val Accuracy']
    values = [
        results.get('train_accuracy', 0),
        results.get('val_accuracy', 0)
    ]
    if values[0] > 0 and values[1] > 0:
        axes[1, 0].bar(metrics, values, color=['blue', 'orange'])
        axes[1, 0].set_ylabel('Accuracy')
        axes[1, 0].set_title('Next-Token Accuracy')
        axes[1, 0].set_ylim([0, 1])
        axes[1, 0].grid(True, alpha=0.3, axis='y')
    
    # 4. Reservoir statistics
    rd = results['reservoir_dynamics']
    stats = ['Mean Act.', 'Saturation', 'Autocorr']
    values = [
        rd['mean_activation'],
        rd['saturation_rate'],
        rd['mean_autocorr']
    ]
    axes[1, 1].bar(stats, values, color=['green', 'red', 'purple'])
    axes[1, 1].set_ylabel('Value')
    axes[1, 1].set_title('Reservoir Statistics')
    axes[1, 1].grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\nDiagnostic plots saved to {save_path}")


def main():
    parser = argparse.ArgumentParser(description='Evaluate RC-LLM')
    parser.add_argument('--model-dir', type=str, required=True,
                       help='Directory containing saved model')
    parser.add_argument('--test-file', type=str, default=None,
                       help='Text file for testing')
    parser.add_argument('--max-chars', type=int, default=100000,
                       help='Maximum characters to load')
    parser.add_argument('--seq-length', type=int, default=128,
                       help='Sequence length')
    parser.add_argument('--num-samples', type=int, default=200,
                       help='Number of test samples')
    parser.add_argument('--analyze-reservoir', action='store_true',
                       help='Analyze reservoir dynamics')
    parser.add_argument('--generate-samples', action='store_true',
                       help='Generate text samples')
    parser.add_argument('--output-dir', type=str, default='./eval_results',
                       help='Directory for output files')
    
    args = parser.parse_args()
    
    print("=" * 70)
    print("RC-LLM EVALUATION")
    print("=" * 70)
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load model
    print(f"\nLoading model from {args.model_dir}...")
    model = RCLLM.load(args.model_dir)
    
    # Load tokenizer
    tokenizer_path = Path(args.model_dir) / "tokenizer.json"
    print(f"Loading tokenizer from {tokenizer_path}...")
    tokenizer = Tokenizer.load(str(tokenizer_path))
    
    # Prepare test data
    if args.test_file is not None:
        print(f"\nLoading test data from {args.test_file}...")
        text = load_text_file(args.test_file, max_chars=args.max_chars)
        texts = split_text_into_documents(text, doc_length=1000, overlap=100)
    else:
        print("\nUsing sample test data...")
        texts = [
            "The quick brown fox jumps over the lazy dog.",
            "Machine learning models can learn patterns from data.",
            "Natural language understanding is a challenging task.",
        ] * 10
    
    print(f"Loaded {len(texts)} test documents")
    
    # Create data loader
    test_loader = DataLoader(texts, tokenizer, 
                            sequence_length=args.seq_length,
                            stride=args.seq_length)
    test_sequences = test_loader.get_sequences()
    print(f"Created {len(test_sequences)} test sequences")
    
    # Sample sequences for evaluation
    num_eval = min(args.num_samples, len(test_sequences))
    eval_sequences = test_sequences[:num_eval]
    print(f"Evaluating on {num_eval} sequences")
    
    # Initialize evaluator
    evaluator = Evaluator(model, tokenizer)
    
    results = {}
    
    # Compute perplexity
    print("\n" + "=" * 70)
    print("COMPUTING PERPLEXITY")
    print("=" * 70)
    perplexity = evaluator.compute_perplexity(eval_sequences)
    print(f"Test perplexity: {perplexity:.2f}")
    results['test_perplexity'] = perplexity
    
    # Compute accuracy
    print("\n" + "=" * 70)
    print("COMPUTING ACCURACY")
    print("=" * 70)
    accuracy = evaluator.compute_accuracy(eval_sequences)
    print(f"Test accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    results['test_accuracy'] = accuracy
    
    # Analyze reservoir dynamics
    if args.analyze_reservoir:
        print("\n" + "=" * 70)
        print("RESERVOIR DYNAMICS ANALYSIS")
        print("=" * 70)
        dynamics = analyze_reservoir_dynamics(model, eval_sequences, num_samples=50)
        results['reservoir_dynamics'] = dynamics
    
    # Generate samples
    if args.generate_samples:
        print("\n" + "=" * 70)
        print("GENERATION SAMPLES")
        print("=" * 70)
        
        prompts = [
            "The future of",
            "In recent years",
            "Scientists have discovered",
            "The main challenge is",
            "According to research",
        ]
        
        samples = evaluator.generate_samples(
            prompts,
            max_length=30,
            temperature=0.8,
            top_k=40
        )
        
        for prompt, sample in zip(prompts, samples):
            print(f"\nPrompt: '{prompt}'")
            print(f"Generated: '{sample}'")
        
        # Save samples
        samples_file = output_dir / "generated_samples.txt"
        with open(samples_file, 'w') as f:
            for prompt, sample in zip(prompts, samples):
                f.write(f"Prompt: {prompt}\n")
                f.write(f"Generated: {sample}\n")
                f.write("-" * 70 + "\n")
        print(f"\nSamples saved to {samples_file}")
    
    # Create diagnostic plots
    if args.analyze_reservoir:
        print("\n" + "=" * 70)
        print("CREATING DIAGNOSTIC PLOTS")
        print("=" * 70)
        plot_path = output_dir / "diagnostics.png"
        plot_diagnostics(results, plot_path)
    
    # Save results
    results_file = output_dir / "evaluation_results.txt"
    with open(results_file, 'w') as f:
        f.write("RC-LLM EVALUATION RESULTS\n")
        f.write("=" * 70 + "\n\n")
        f.write(f"Model directory: {args.model_dir}\n")
        f.write(f"Test sequences: {num_eval}\n\n")
        f.write(f"Test perplexity: {results['test_perplexity']:.2f}\n")
        f.write(f"Test accuracy: {results['test_accuracy']:.4f}\n")
        
        if 'reservoir_dynamics' in results:
            f.write("\n" + "=" * 70 + "\n")
            f.write("RESERVOIR DYNAMICS\n")
            f.write("=" * 70 + "\n")
            rd = results['reservoir_dynamics']
            f.write(f"Mean activation: {rd['mean_activation']:.4f}\n")
            f.write(f"Saturation rate: {rd['saturation_rate']:.4f}\n")
            f.write(f"Mean autocorrelation: {rd['mean_autocorr']:.4f}\n")
            if rd['effective_rank'] is not None:
                f.write(f"Effective rank: {rd['effective_rank']}\n")
    
    print(f"\nResults saved to {results_file}")
    
    print("\n" + "=" * 70)
    print("EVALUATION COMPLETE")
    print("=" * 70)


if __name__ == '__main__':
    main()
