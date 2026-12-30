# RC-LLM Quick Start Guide

## Installation (30 seconds)

```bash
pip install numpy scipy matplotlib
```

## Test Installation (1 minute)

```bash
python test_rc_llm.py
```

Expected output: "ALL TESTS PASSED! ✓"

## Train Your First Model (2 minutes)

### Option 1: Tiny Demo (fastest)
```bash
python train_rc_llm.py \
    --data-size tiny \
    --vocab-size 500 \
    --reservoir-size 512 \
    --seq-length 32 \
    --save-dir ./tiny_model
```

### Option 2: Shakespeare Example (complete demo)
```bash
python example_shakespeare.py
```

### Option 3: Your Own Text
```bash
python train_rc_llm.py \
    --text-file your_text.txt \
    --max-chars 100000 \
    --vocab-size 2000 \
    --reservoir-size 2048 \
    --save-dir ./my_model
```

## Generate Text (30 seconds)

**Option 1: Interactive Generation**
```bash
python inference_rc_llm.py \
    --model-dir ./my_model \
    --mode interactive
```

**Option 2: Question-Answering**
```bash
python qa_interface.py --model-dir ./my_model
```

Type questions and get answers. Type `quit` to exit.

## Files Overview

| File | Purpose |
|------|---------|
| `rc_llm.py` | Core model (ESN + ridge regression) |
| `training_utils.py` | Data loading, tokenization, evaluation |
| `train_rc_llm.py` | Training script |
| `inference_rc_llm.py` | Interactive generation |
| `evaluate_rc_llm.py` | Evaluation and diagnostics |
| `test_rc_llm.py` | Unit tests |
| `example_shakespeare.py` | Complete end-to-end example |

## Key Features

✓ **No Deep Learning** - No backprop, no gradients  
✓ **Fast Training** - Ridge regression (closed-form)  
✓ **Interpretable** - Clear reservoir dynamics  
✓ **Scalable** - From 512 to 50K+ neurons  
✓ **Complete** - Training, inference, evaluation  

## Architecture at a Glance

```
Text → Tokenizer → Embeddings (random/linear)
                        ↓
                   Reservoir(s) - Echo State Network
                   [Fixed random recurrent weights]
                        ↓
                   Linear Readout - Ridge Regression
                   [Only trainable component]
                        ↓
                   Next Token Logits → Sample → Generate
```

## Hyperparameters That Matter Most

1. **Reservoir Size** (1K-50K): Bigger = better memory, slower training
2. **Number of Reservoirs** (1-5): Multiple = multi-scale memory
3. **Spectral Radius** (0.7-1.2): Higher = longer memory
4. **Leak Rate** (0.05-0.5): Lower = slower dynamics, longer memory
5. **Ridge Lambda** (1e-4 to 1): Higher = more regularization

## Typical Performance

| Config | Train Time | Quality | Use Case |
|--------|-----------|---------|----------|
| Tiny (512) | 1-2 min | Basic | Testing |
| Small (2K) | 5-10 min | Decent | Experiments |
| Medium (8K) | 20-40 min | Good | Research |
| Large (20K+) | 1-3 hours | Better | Production |

Note: Quality won't match transformers but demonstrates the approach.

## Troubleshooting

**Out of memory?**
- Reduce `--reservoir-size`
- Reduce `--seq-length`

**Poor quality?**
- Increase `--reservoir-size`
- Add `--num-reservoirs 3`
- Lower `--leak-rate` (e.g., 0.05)

**Singular matrix error?**
- Increase `--ridge-lambda` (e.g., 1e-2)

## What Makes This Different

Unlike LLMs with billions of learned parameters:
- **Fixed reservoir**: Random weights never change
- **Linear learning**: Only readout layer trained
- **No optimization**: Closed-form ridge regression
- **Fast**: Minutes instead of days/weeks
- **Interpretable**: Clear dynamical systems analysis

## Next Steps

1. ✓ Run tests: `python test_rc_llm.py`
2. ✓ Try demo: `python example_shakespeare.py`
3. ✓ Train on your data: Use `train_rc_llm.py`
4. ✓ Read full docs: See `README.md`

## Getting Help

Check `README.md` for:
- Detailed configuration options
- Advanced features
- Memory requirements
- Technical details
- API documentation

## Credits

Based on Echo State Networks (Jaeger, 2001) and Reservoir Computing principles.
Implementation provides research-grade baseline without deep learning.
