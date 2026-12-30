"""
Training pipeline for RC-LLM with data loading and evaluation.
"""

import numpy as np
from typing import List, Tuple, Optional, Dict, Any
from pathlib import Path
import time
from collections import Counter
import re


class Tokenizer:
    """Simple character or word-level tokenizer."""
    
    def __init__(self, vocab_size: int = 8000, level: str = 'word'):
        """
        Initialize tokenizer.
        
        Args:
            vocab_size: Maximum vocabulary size
            level: 'char' or 'word'
        """
        self.vocab_size = vocab_size
        self.level = level
        self.token_to_id = {}
        self.id_to_token = {}
        
        # Special tokens
        self.PAD_TOKEN = '<PAD>'
        self.UNK_TOKEN = '<UNK>'
        self.BOS_TOKEN = '<BOS>'
        self.EOS_TOKEN = '<EOS>'
        
        self.pad_id = 0
        self.unk_id = 1
        self.bos_id = 2
        self.eos_id = 3
        
    def train(self, texts: List[str]):
        """Build vocabulary from texts."""
        print(f"Training {self.level}-level tokenizer on {len(texts)} texts...")
        
        # Count tokens
        if self.level == 'char':
            all_tokens = ''.join(texts)
            token_counts = Counter(all_tokens)
        else:  # word level
            all_tokens = []
            for text in texts:
                tokens = self._tokenize_text(text)
                all_tokens.extend(tokens)
            token_counts = Counter(all_tokens)
        
        # Reserve first 4 IDs for special tokens
        self.token_to_id = {
            self.PAD_TOKEN: self.pad_id,
            self.UNK_TOKEN: self.unk_id,
            self.BOS_TOKEN: self.bos_id,
            self.EOS_TOKEN: self.eos_id,
        }
        
        # Add most common tokens
        most_common = token_counts.most_common(self.vocab_size - 4)
        for idx, (token, count) in enumerate(most_common):
            self.token_to_id[token] = idx + 4
        
        # Build reverse mapping
        self.id_to_token = {v: k for k, v in self.token_to_id.items()}
        
        print(f"Vocabulary size: {len(self.token_to_id)}")
        print(f"Unique tokens in data: {len(token_counts)}")
        if len(token_counts) > len(self.token_to_id):
            print(f"Warning: {len(token_counts) - len(self.token_to_id)} tokens "
                  f"will be mapped to <UNK>")
    
    def _tokenize_text(self, text: str) -> List[str]:
        """Split text into tokens."""
        if self.level == 'char':
            return list(text)
        else:
            # Simple word tokenization
            # Keep punctuation as separate tokens
            text = re.sub(r'([.!?,;:])', r' \1 ', text)
            tokens = text.split()
            return tokens
    
    def encode(self, text: str, add_special_tokens: bool = True) -> List[int]:
        """Convert text to token IDs."""
        tokens = self._tokenize_text(text)
        
        token_ids = []
        if add_special_tokens:
            token_ids.append(self.bos_id)
        
        for token in tokens:
            token_ids.append(self.token_to_id.get(token, self.unk_id))
        
        if add_special_tokens:
            token_ids.append(self.eos_id)
        
        return token_ids
    
    def decode(self, token_ids: List[int], skip_special_tokens: bool = True) -> str:
        """Convert token IDs to text."""
        tokens = []
        for token_id in token_ids:
            if skip_special_tokens and token_id in [self.pad_id, self.bos_id, 
                                                     self.eos_id]:
                continue
            token = self.id_to_token.get(token_id, self.UNK_TOKEN)
            tokens.append(token)
        
        if self.level == 'char':
            return ''.join(tokens)
        else:
            # Join words, handling punctuation
            text = ' '.join(tokens)
            # Remove spaces before punctuation
            text = re.sub(r' ([.!?,;:])', r'\1', text)
            return text
    
    def save(self, path: str):
        """Save tokenizer vocabulary."""
        import json
        data = {
            'vocab_size': self.vocab_size,
            'level': self.level,
            'token_to_id': self.token_to_id,
        }
        with open(path, 'w') as f:
            json.dump(data, f)
        print(f"Tokenizer saved to {path}")
    
    @classmethod
    def load(cls, path: str) -> 'Tokenizer':
        """Load tokenizer vocabulary."""
        import json
        with open(path, 'r') as f:
            data = json.load(f)
        
        tokenizer = cls(vocab_size=data['vocab_size'], level=data['level'])
        tokenizer.token_to_id = data['token_to_id']
        tokenizer.id_to_token = {int(v): k for k, v in tokenizer.token_to_id.items()}
        
        print(f"Tokenizer loaded from {path}")
        return tokenizer


class DataLoader:
    """Data loader for text datasets."""
    
    def __init__(self, 
                 texts: List[str],
                 tokenizer: Tokenizer,
                 sequence_length: int = 128,
                 stride: Optional[int] = None):
        """
        Initialize data loader.
        
        Args:
            texts: List of text strings
            tokenizer: Tokenizer instance
            sequence_length: Length of token sequences
            stride: Stride for sliding window (default: sequence_length)
        """
        self.texts = texts
        self.tokenizer = tokenizer
        self.sequence_length = sequence_length
        self.stride = stride if stride is not None else sequence_length
        
        self.sequences = self._create_sequences()
    
    def _create_sequences(self) -> List[List[int]]:
        """Create fixed-length sequences from texts."""
        print(f"Creating sequences (length={self.sequence_length}, stride={self.stride})...")
        
        sequences = []
        for text_idx, text in enumerate(self.texts):
            # Encode text
            token_ids = self.tokenizer.encode(text, add_special_tokens=True)
            
            # Create sliding windows
            for i in range(0, len(token_ids) - self.sequence_length + 1, self.stride):
                seq = token_ids[i:i + self.sequence_length]
                if len(seq) == self.sequence_length:
                    sequences.append(seq)
            
            if (text_idx + 1) % 1000 == 0:
                print(f"  Processed {text_idx + 1}/{len(self.texts)} texts")
        
        print(f"Created {len(sequences)} sequences")
        return sequences
    
    def get_sequences(self) -> List[List[int]]:
        """Get all sequences."""
        return self.sequences
    
    def __len__(self) -> int:
        return len(self.sequences)


class Evaluator:
    """Evaluation utilities for RC-LLM."""
    
    def __init__(self, model, tokenizer):
        """
        Initialize evaluator.
        
        Args:
            model: RC-LLM model
            tokenizer: Tokenizer instance
        """
        self.model = model
        self.tokenizer = tokenizer
    
    def compute_perplexity(self, sequences: List[List[int]]) -> float:
        """
        Compute perplexity on a set of sequences.
        
        Args:
            sequences: List of token sequences
        
        Returns:
            Perplexity value
        """
        total_log_prob = 0.0
        total_tokens = 0
        
        for seq in sequences:
            if len(seq) < 2:
                continue
            
            # Initialize states
            states = self.model.zero_state()
            
            # Process sequence
            for i, token in enumerate(seq[:-1]):
                # Update states
                states = self.model.step(states, token)
                
                # Get logits for next token
                logits = self.model.predict_logits(states)
                
                # Compute log probability of true next token
                target_token = seq[i + 1]
                logits_max = np.max(logits)
                log_sum_exp = np.log(np.sum(np.exp(logits - logits_max)))
                log_prob = logits[target_token] - logits_max - log_sum_exp
                
                total_log_prob += log_prob
                total_tokens += 1
        
        # Compute perplexity
        avg_log_prob = total_log_prob / total_tokens
        perplexity = np.exp(-avg_log_prob)
        
        return float(perplexity)
    
    def compute_accuracy(self, sequences: List[List[int]]) -> float:
        """
        Compute next-token prediction accuracy.
        
        Args:
            sequences: List of token sequences
        
        Returns:
            Accuracy (fraction correct)
        """
        correct = 0
        total = 0
        
        for seq in sequences:
            if len(seq) < 2:
                continue
            
            # Initialize states
            states = self.model.zero_state()
            
            # Process sequence
            for i, token in enumerate(seq[:-1]):
                # Update states
                states = self.model.step(states, token)
                
                # Predict next token
                logits = self.model.predict_logits(states)
                pred_token = np.argmax(logits)
                
                # Check if correct
                target_token = seq[i + 1]
                if pred_token == target_token:
                    correct += 1
                total += 1
        
        return correct / total if total > 0 else 0.0
    
    def generate_samples(self, 
                        prompts: List[str],
                        max_length: int = 50,
                        temperature: float = 0.8,
                        top_k: int = 40) -> List[str]:
        """
        Generate text samples from prompts.
        
        Args:
            prompts: List of prompt strings
            max_length: Maximum generation length
            temperature: Sampling temperature
            top_k: Top-k sampling
        
        Returns:
            List of generated texts
        """
        samples = []
        for prompt in prompts:
            # Encode prompt
            prompt_tokens = self.tokenizer.encode(prompt, add_special_tokens=False)
            
            # Generate
            generated_tokens = self.model.generate(
                prompt_tokens=prompt_tokens,
                max_length=max_length,
                temperature=temperature,
                top_k=top_k
            )
            
            # Decode
            generated_text = self.tokenizer.decode(generated_tokens, 
                                                  skip_special_tokens=True)
            samples.append(generated_text)
        
        return samples


def load_text_file(filepath: str, max_chars: Optional[int] = None) -> str:
    """Load text from file."""
    with open(filepath, 'r', encoding='utf-8') as f:
        text = f.read()
    
    if max_chars is not None:
        text = text[:max_chars]
    
    return text


def split_text_into_documents(text: str, 
                              doc_length: int = 1000,
                              overlap: int = 100) -> List[str]:
    """
    Split a large text into overlapping documents.
    
    Args:
        text: Input text
        doc_length: Target document length in characters
        overlap: Overlap between documents
    
    Returns:
        List of document strings
    """
    documents = []
    start = 0
    
    while start < len(text):
        end = start + doc_length
        doc = text[start:end]
        documents.append(doc)
        start = end - overlap
    
    return documents


def train_model(model,
               train_sequences: List[List[int]],
               val_sequences: Optional[List[List[int]]] = None,
               verbose: bool = True) -> Dict[str, Any]:
    """
    Train the RC-LLM model.
    
    Args:
        model: RC-LLM model
        train_sequences: Training sequences
        val_sequences: Validation sequences (optional)
        verbose: Print progress
    
    Returns:
        Dictionary with training results
    """
    start_time = time.time()
    
    # Collect states
    if verbose:
        print("=" * 60)
        print("TRAINING RC-LLM")
        print("=" * 60)
    
    X, Y = model.collect_states(train_sequences, verbose=verbose)
    
    # Train readout
    train_stats = model.train_readout(X, Y, verbose=verbose)
    
    train_time = time.time() - start_time
    
    results = {
        'train_time': train_time,
        'train_stats': train_stats,
    }
    
    # Evaluate on validation set if provided
    if val_sequences is not None and verbose:
        print("\n" + "=" * 60)
        print("VALIDATION")
        print("=" * 60)
        
        evaluator = Evaluator(model, None)  # We'll only use perplexity
        
        # Sample validation sequences for efficiency
        val_sample = val_sequences[:min(100, len(val_sequences))]
        
        print("Computing validation perplexity...")
        val_perplexity = evaluator.compute_perplexity(val_sample)
        print(f"Validation perplexity: {val_perplexity:.2f}")
        
        print("Computing validation accuracy...")
        val_accuracy = evaluator.compute_accuracy(val_sample)
        print(f"Validation accuracy: {val_accuracy:.4f}")
        
        results['val_perplexity'] = val_perplexity
        results['val_accuracy'] = val_accuracy
    
    if verbose:
        print("\n" + "=" * 60)
        print(f"Training completed in {train_time:.1f} seconds")
        print("=" * 60)
    
    return results
