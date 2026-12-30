"""
Reservoir Computing Language Model (RC-LLM)
A language model using Echo State Networks and linear readouts - no deep learning.
"""

import numpy as np
from scipy import sparse
from scipy.sparse import linalg as sp_linalg
from typing import Optional, Tuple, List, Dict, Any
import pickle
import json
from pathlib import Path
from dataclasses import dataclass, asdict
import warnings

warnings.filterwarnings('ignore', category=sparse.SparseEfficiencyWarning)


@dataclass
class ReservoirConfig:
    """Configuration for a single reservoir."""
    size: int = 4096
    spectral_radius: float = 0.9
    sparsity: float = 0.02
    input_scaling: float = 0.5
    leak_rate: float = 0.1
    activation: str = 'tanh'  # 'tanh', 'sin', 'relu'
    bias_scaling: float = 0.0
    
    
@dataclass
class ModelConfig:
    """Complete model configuration."""
    vocab_size: int = 8000
    input_dim: int = 128
    reservoirs: List[ReservoirConfig] = None
    ridge_lambda: float = 1e-3
    washout_steps: int = 100
    random_seed: int = 42
    use_bias: bool = True
    
    def __post_init__(self):
        if self.reservoirs is None:
            # Default: single reservoir
            self.reservoirs = [ReservoirConfig()]
    
    @property
    def total_reservoir_size(self) -> int:
        return sum(r.size for r in self.reservoirs)
    
    def save(self, path: str):
        """Save configuration to JSON."""
        config_dict = asdict(self)
        with open(path, 'w') as f:
            json.dump(config_dict, f, indent=2)
    
    @classmethod
    def load(cls, path: str) -> 'ModelConfig':
        """Load configuration from JSON."""
        with open(path, 'r') as f:
            config_dict = json.load(f)
        # Reconstruct ReservoirConfig objects
        if 'reservoirs' in config_dict:
            config_dict['reservoirs'] = [
                ReservoirConfig(**r) for r in config_dict['reservoirs']
            ]
        return cls(**config_dict)


class Reservoir:
    """Single Echo State Network reservoir."""
    
    def __init__(self, config: ReservoirConfig, input_dim: int, seed: int):
        self.config = config
        self.input_dim = input_dim
        self.rng = np.random.RandomState(seed)
        
        # Initialize reservoir matrix (sparse)
        self.W_res = self._init_reservoir_matrix()
        
        # Initialize input matrix
        self.W_in = self._init_input_matrix()
        
        # Initialize bias
        self.bias = self._init_bias()
        
        # Activation function
        self.activation = self._get_activation()
    
    def _init_reservoir_matrix(self) -> sparse.csr_matrix:
        """Initialize sparse recurrent weight matrix."""
        N = self.config.size
        density = self.config.sparsity
        
        # Create sparse random matrix
        W = sparse.random(N, N, density=density, 
                         random_state=self.rng,
                         data_rvs=lambda s: self.rng.uniform(-1, 1, size=s))
        
        # Scale to desired spectral radius
        eigenvalues = sp_linalg.eigs(W, k=1, which='LM', return_eigenvectors=False)
        current_radius = np.abs(eigenvalues[0])
        W = W * (self.config.spectral_radius / current_radius)
        
        return W.tocsr()
    
    def _init_input_matrix(self) -> np.ndarray:
        """Initialize input weight matrix."""
        N = self.config.size
        scale = self.config.input_scaling
        return self.rng.uniform(-scale, scale, size=(N, self.input_dim))
    
    def _init_bias(self) -> np.ndarray:
        """Initialize bias vector."""
        if self.config.bias_scaling > 0:
            return self.rng.uniform(-self.config.bias_scaling, 
                                   self.config.bias_scaling, 
                                   size=self.config.size)
        return np.zeros(self.config.size)
    
    def _get_activation(self):
        """Return activation function."""
        if self.config.activation == 'tanh':
            return np.tanh
        elif self.config.activation == 'sin':
            return np.sin
        elif self.config.activation == 'relu':
            return lambda x: np.maximum(0, x)
        else:
            raise ValueError(f"Unknown activation: {self.config.activation}")
    
    def step(self, state: np.ndarray, input_vec: np.ndarray) -> np.ndarray:
        """
        Update reservoir state.
        
        Args:
            state: Current state (N,)
            input_vec: Input vector (input_dim,)
        
        Returns:
            New state (N,)
        """
        alpha = self.config.leak_rate
        
        # Compute pre-activation
        pre = self.W_res @ state + self.W_in @ input_vec + self.bias
        
        # Apply leaky integration
        new_state = (1 - alpha) * state + alpha * self.activation(pre)
        
        return new_state
    
    def zero_state(self) -> np.ndarray:
        """Return zero initial state."""
        return np.zeros(self.config.size)


class RCLLM:
    """Reservoir Computing Language Model."""
    
    def __init__(self, config: ModelConfig):
        self.config = config
        self.rng = np.random.RandomState(config.random_seed)
        
        # Initialize embedding matrix (random)
        self.embedding = self._init_embedding()
        
        # Initialize reservoirs
        self.reservoirs = []
        for i, res_config in enumerate(config.reservoirs):
            seed = config.random_seed + i + 1
            reservoir = Reservoir(res_config, config.input_dim, seed)
            self.reservoirs.append(reservoir)
        
        # Readout weights (to be trained)
        self.W_out = None
        self.bias_out = None
        
        print(f"Initialized RC-LLM:")
        print(f"  Vocabulary size: {config.vocab_size}")
        print(f"  Input dimension: {config.input_dim}")
        print(f"  Number of reservoirs: {len(self.reservoirs)}")
        print(f"  Total reservoir size: {config.total_reservoir_size}")
        print(f"  Readout parameters: {config.vocab_size * config.total_reservoir_size:,}")
    
    def _init_embedding(self) -> np.ndarray:
        """Initialize random embedding matrix."""
        scale = 1.0 / np.sqrt(self.config.input_dim)
        return self.rng.normal(0, scale, 
                              size=(self.config.input_dim, self.config.vocab_size))
    
    def get_embedding(self, token: int) -> np.ndarray:
        """Get embedding vector for a token."""
        return self.embedding[:, token]
    
    def zero_state(self) -> List[np.ndarray]:
        """Get zero state for all reservoirs."""
        return [res.zero_state() for res in self.reservoirs]
    
    def step(self, states: List[np.ndarray], token: int) -> List[np.ndarray]:
        """
        Update all reservoir states with a new token.
        
        Args:
            states: List of current states
            token: Input token ID
        
        Returns:
            List of new states
        """
        input_vec = self.get_embedding(token)
        new_states = []
        for reservoir, state in zip(self.reservoirs, states):
            new_state = reservoir.step(state, input_vec)
            new_states.append(new_state)
        return new_states
    
    def get_concatenated_state(self, states: List[np.ndarray]) -> np.ndarray:
        """Concatenate states from all reservoirs."""
        return np.concatenate(states)
    
    def collect_states(self, 
                      token_sequences: List[List[int]], 
                      verbose: bool = True) -> Tuple[np.ndarray, np.ndarray]:
        """
        Collect reservoir states and targets from token sequences.
        
        Args:
            token_sequences: List of token ID sequences
            verbose: Print progress
        
        Returns:
            X: State matrix (total_reservoir_size, num_samples)
            Y: Target matrix (vocab_size, num_samples) as sparse
        """
        N = self.config.total_reservoir_size
        V = self.config.vocab_size
        washout = self.config.washout_steps
        
        # First pass: count samples
        total_samples = 0
        for seq in token_sequences:
            if len(seq) > washout + 1:
                total_samples += len(seq) - washout - 1
        
        if verbose:
            print(f"Collecting states from {len(token_sequences)} sequences")
            print(f"Expected samples (after washout): {total_samples:,}")
        
        # Allocate arrays
        X = np.zeros((N, total_samples), dtype=np.float32)
        # Use sparse matrix for Y to save memory
        Y_rows = []
        Y_cols = []
        
        sample_idx = 0
        for seq_idx, seq in enumerate(token_sequences):
            if len(seq) <= washout + 1:
                continue
            
            # Reset reservoir states
            states = self.zero_state()
            
            # Process sequence
            for t, token in enumerate(seq[:-1]):  # All but last token
                # Update states
                states = self.step(states, token)
                
                # Collect after washout
                if t >= washout:
                    concat_state = self.get_concatenated_state(states)
                    X[:, sample_idx] = concat_state
                    
                    # Target is next token
                    target_token = seq[t + 1]
                    Y_rows.append(target_token)
                    Y_cols.append(sample_idx)
                    
                    sample_idx += 1
            
            if verbose and (seq_idx + 1) % 100 == 0:
                print(f"  Processed {seq_idx + 1}/{len(token_sequences)} sequences, "
                      f"{sample_idx:,} samples collected")
        
        # Create sparse Y matrix
        Y_data = np.ones(len(Y_rows), dtype=np.float32)
        Y = sparse.csr_matrix((Y_data, (Y_rows, Y_cols)), 
                             shape=(V, total_samples))
        
        if verbose:
            print(f"State collection complete: X shape {X.shape}, Y shape {Y.shape}")
        
        return X, Y
    
    def train_readout(self, 
                     X: np.ndarray, 
                     Y: sparse.csr_matrix,
                     lambda_reg: Optional[float] = None,
                     verbose: bool = True) -> Dict[str, float]:
        """
        Train linear readout using ridge regression.
        
        Args:
            X: State matrix (N, M)
            Y: Target matrix (V, M) sparse
            lambda_reg: Regularization parameter (uses config default if None)
            verbose: Print progress
        
        Returns:
            Dictionary with training statistics
        """
        if lambda_reg is None:
            lambda_reg = self.config.ridge_lambda
        
        N, M = X.shape
        V = Y.shape[0]
        
        if verbose:
            print(f"\nTraining readout with ridge regression:")
            print(f"  State dimension: {N}")
            print(f"  Training samples: {M:,}")
            print(f"  Vocabulary size: {V}")
            print(f"  Regularization λ: {lambda_reg}")
        
        # Compute X @ X^T + lambda * I
        if verbose:
            print("  Computing X @ X^T...")
        
        # Use chunked computation to manage memory
        chunk_size = 1000
        XXT = np.zeros((N, N), dtype=np.float32)
        for i in range(0, M, chunk_size):
            end_i = min(i + chunk_size, M)
            X_chunk = X[:, i:end_i]
            XXT += X_chunk @ X_chunk.T
        
        # Add regularization
        XXT += lambda_reg * np.eye(N, dtype=np.float32)
        
        if verbose:
            print("  Computing X @ Y^T...")
        
        # Compute X @ Y^T
        XYT = X @ Y.T.toarray()  # Convert sparse to dense for this operation
        
        if verbose:
            print("  Solving linear system...")
        
        # Solve (X @ X^T + lambda * I) @ W_out^T = X @ Y^T
        try:
            W_out_T = np.linalg.solve(XXT, XYT)
            self.W_out = W_out_T.T
        except np.linalg.LinAlgError:
            if verbose:
                print("  Direct solve failed, using least squares...")
            W_out_T = np.linalg.lstsq(XXT, XYT, rcond=None)[0]
            self.W_out = W_out_T.T
        
        # Compute bias (mean of targets)
        if self.config.use_bias:
            self.bias_out = np.array(Y.mean(axis=1)).flatten()
        else:
            self.bias_out = np.zeros(V)
        
        if verbose:
            print(f"  Readout shape: {self.W_out.shape}")
        
        # Compute training statistics
        stats = self._compute_training_stats(X, Y)
        
        return stats
    
    def _compute_training_stats(self, 
                                X: np.ndarray, 
                                Y: sparse.csr_matrix) -> Dict[str, float]:
        """Compute accuracy and loss on training data."""
        # Sample a subset for efficiency
        M = X.shape[1]
        sample_size = min(10000, M)
        indices = self.rng.choice(M, sample_size, replace=False)
        
        X_sample = X[:, indices]
        
        # Get predictions
        logits = self.W_out @ X_sample + self.bias_out[:, np.newaxis]
        predictions = np.argmax(logits, axis=0)
        
        # Get true labels
        Y_sample = Y[:, indices]
        true_labels = np.array([Y_sample[:, i].indices[0] 
                               for i in range(sample_size)])
        
        # Compute accuracy
        accuracy = np.mean(predictions == true_labels)
        
        # Compute cross-entropy loss (approximation)
        logits_max = np.max(logits, axis=0, keepdims=True)
        logits_stable = logits - logits_max
        log_sum_exp = np.log(np.sum(np.exp(logits_stable), axis=0))
        
        true_logits = logits[true_labels, np.arange(sample_size)]
        log_probs = true_logits - logits_max.flatten() - log_sum_exp
        loss = -np.mean(log_probs)
        
        return {
            'train_accuracy': float(accuracy),
            'train_loss': float(loss),
            'train_perplexity': float(np.exp(loss))
        }
    
    def predict_logits(self, states: List[np.ndarray]) -> np.ndarray:
        """
        Predict next-token logits given reservoir states.
        
        Args:
            states: List of current reservoir states
        
        Returns:
            Logits (vocab_size,)
        """
        if self.W_out is None:
            raise RuntimeError("Model not trained. Call train_readout first.")
        
        concat_state = self.get_concatenated_state(states)
        logits = self.W_out @ concat_state + self.bias_out
        return logits
    
    def generate(self,
                prompt_tokens: List[int],
                max_length: int = 100,
                temperature: float = 1.0,
                top_k: Optional[int] = None,
                top_p: Optional[float] = None,
                return_states: bool = False) -> List[int]:
        """
        Generate tokens autoregressively.
        
        Args:
            prompt_tokens: Initial token sequence
            max_length: Maximum number of tokens to generate
            temperature: Sampling temperature
            top_k: Top-k sampling (None = disabled)
            top_p: Nucleus sampling (None = disabled)
            return_states: If True, also return final states
        
        Returns:
            Generated token sequence (includes prompt)
        """
        if self.W_out is None:
            raise RuntimeError("Model not trained. Call train_readout first.")
        
        # Initialize states
        states = self.zero_state()
        
        # Process prompt
        for token in prompt_tokens:
            states = self.step(states, token)
        
        # Generate
        generated = list(prompt_tokens)
        for _ in range(max_length):
            # Get logits
            logits = self.predict_logits(states)
            
            # Apply temperature
            logits = logits / temperature
            
            # Sample
            token = self._sample_token(logits, top_k, top_p)
            generated.append(token)
            
            # Update states
            states = self.step(states, token)
        
        if return_states:
            return generated, states
        return generated
    
    def _sample_token(self, 
                     logits: np.ndarray, 
                     top_k: Optional[int] = None,
                     top_p: Optional[float] = None) -> int:
        """Sample token from logits with optional top-k or top-p."""
        # Top-k filtering
        if top_k is not None:
            indices_to_remove = logits < np.partition(logits, -top_k)[-top_k]
            logits[indices_to_remove] = -np.inf
        
        # Convert to probabilities
        logits_max = np.max(logits)
        exp_logits = np.exp(logits - logits_max)
        probs = exp_logits / np.sum(exp_logits)
        
        # Top-p (nucleus) filtering
        if top_p is not None:
            sorted_indices = np.argsort(probs)[::-1]
            sorted_probs = probs[sorted_indices]
            cumsum_probs = np.cumsum(sorted_probs)
            
            # Remove tokens with cumulative probability above threshold
            remove_indices = cumsum_probs > top_p
            # Keep at least one token
            if np.any(~remove_indices):
                remove_indices[0] = False
            
            indices_to_remove = sorted_indices[remove_indices]
            probs[indices_to_remove] = 0
            probs = probs / np.sum(probs)
        
        # Sample
        token = self.rng.choice(len(probs), p=probs)
        return int(token)
    
    def save(self, path: str):
        """Save model to disk."""
        save_path = Path(path)
        save_path.mkdir(parents=True, exist_ok=True)
        
        # Save config
        self.config.save(str(save_path / "config.json"))
        
        # Save embedding and readout
        model_data = {
            'embedding': self.embedding,
            'W_out': self.W_out,
            'bias_out': self.bias_out
        }
        
        with open(save_path / "model.pkl", 'wb') as f:
            pickle.dump(model_data, f)
        
        # Save reservoir weights (sparse)
        for i, reservoir in enumerate(self.reservoirs):
            res_data = {
                'W_res': reservoir.W_res,
                'W_in': reservoir.W_in,
                'bias': reservoir.bias
            }
            with open(save_path / f"reservoir_{i}.pkl", 'wb') as f:
                pickle.dump(res_data, f)
        
        print(f"Model saved to {path}")
    
    @classmethod
    def load(cls, path: str) -> 'RCLLM':
        """Load model from disk."""
        load_path = Path(path)
        
        # Load config
        config = ModelConfig.load(str(load_path / "config.json"))
        
        # Create model
        model = cls(config)
        
        # Load embedding and readout
        with open(load_path / "model.pkl", 'rb') as f:
            model_data = pickle.load(f)
        
        model.embedding = model_data['embedding']
        model.W_out = model_data['W_out']
        model.bias_out = model_data['bias_out']
        
        # Load reservoir weights
        for i in range(len(model.reservoirs)):
            with open(load_path / f"reservoir_{i}.pkl", 'rb') as f:
                res_data = pickle.load(f)
            model.reservoirs[i].W_res = res_data['W_res']
            model.reservoirs[i].W_in = res_data['W_in']
            model.reservoirs[i].bias = res_data['bias']
        
        print(f"Model loaded from {path}")
        return model
