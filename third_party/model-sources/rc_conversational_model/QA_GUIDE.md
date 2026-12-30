# Question-Answering with RC-LLM

## Overview

The `qa_interface.py` script provides a dedicated question-answering interface for RC-LLM. While the base model does autoregressive generation (continuing text), this interface:

1. **Formats questions** properly to encourage answers
2. **Extracts answers** from generated text
3. **Provides multiple modes** (interactive, batch, single)
4. **Supports different prompt styles** for better results

## Quick Start

### Interactive Q&A

```bash
python qa_interface.py --model-dir ./my_model
```

Then just type questions:

```
❓ Question: What is machine learning?
✅ Answer: Machine learning is a subset of artificial intelligence...

❓ Question: How does it work?
✅ Answer: It works by learning patterns from data...
```

### Single Question

```bash
python qa_interface.py \
    --model-dir ./my_model \
    --mode single \
    --question "What is the capital of France?"
```

### Batch Questions

Create a file `questions.txt`:
```
What is machine learning?
How does it work?
What are neural networks?
```

Then run:
```bash
python qa_interface.py \
    --model-dir ./my_model \
    --mode batch \
    --questions-file questions.txt \
    --output-file answers.txt
```

## Prompt Styles

Different styles work better for models trained on different data:

### Simple (Default)
```
Q: What is AI?
A: [model generates answer]
```

Good for: General Q&A, clean format

### Instructive
```
Question: What is AI?
Answer: [model generates answer]
```

Good for: Formal Q&A, instructional content

### Conversational
```
User: What is AI?
Assistant: [model generates answer]
```

Good for: Chat-like interactions, dialogue data

### Direct
```
What is AI? [model generates answer]
```

Good for: Models trained on direct text completion

## Usage Examples

### Example 1: Interactive with Custom Settings

```bash
python qa_interface.py \
    --model-dir ./my_model \
    --style conversational \
    --temperature 0.5 \
    --max-length 150
```

In the session:
```
❓ Question: Explain quantum computing
💭 Thinking... (style=conversational, temp=0.5)
✅ Answer: Quantum computing uses quantum mechanical phenomena...
```

### Example 2: Adjust Settings on the Fly

```bash
python qa_interface.py --model-dir ./my_model
```

```
❓ Question: /style instructive
Prompt style set to: instructive

❓ Question: /temp 0.3
Temperature set to: 0.3

❓ Question: What is photosynthesis?
✅ Answer: Photosynthesis is the process by which plants...
```

### Example 3: See Full Generation

```bash
python qa_interface.py --model-dir ./my_model
```

```
❓ Question: /full
Full output: ON

❓ Question: What is gravity?
✅ Answer: Q: What is gravity?
A: Gravity is a fundamental force that attracts objects with mass...
```

### Example 4: Batch Processing

```bash
# Create questions file
cat > science_questions.txt << EOF
What is DNA?
How does evolution work?
What causes climate change?
EOF

# Process all questions
python qa_interface.py \
    --model-dir ./my_model \
    --mode batch \
    --questions-file science_questions.txt \
    --output-file science_answers.txt \
    --temperature 0.6
```

## Important Notes

### Model Training Matters

⚠️ **The quality of Q&A depends heavily on training data:**

- Model trained on Q&A pairs → Good Q&A performance
- Model trained on general text → Moderate Q&A performance  
- Model trained on stories → Poor Q&A performance

### Tips for Better Q&A

1. **Train on Q&A data**: Include question-answer pairs in training
2. **Use appropriate style**: Match the format to your training data
3. **Lower temperature**: Use 0.5-0.7 for more focused answers
4. **Adjust length**: Set `max_length` based on expected answer length
5. **Try multiple styles**: Different formats may work better

### Training for Q&A

If you want to specifically train a Q&A model:

```python
# Prepare Q&A formatted training data
qa_texts = [
    "Q: What is AI?\nA: Artificial intelligence is...",
    "Q: How does it work?\nA: It works by...",
    # ... more Q&A pairs
]

# Train normally with train_rc_llm.py
python train_rc_llm.py \
    --text-file qa_data.txt \
    --vocab-size 8000 \
    --reservoir-size 4096 \
    --save-dir ./qa_model
```

Then use with Q&A interface:
```bash
python qa_interface.py --model-dir ./qa_model --style simple
```

## Command Reference

### Interactive Mode Commands

| Command | Description | Example |
|---------|-------------|---------|
| `/style <type>` | Change prompt style | `/style conversational` |
| `/temp <value>` | Set temperature | `/temp 0.5` |
| `/len <value>` | Set max length | `/len 200` |
| `/topk <value>` | Set top-k | `/topk 20` |
| `/full` | Toggle full output | `/full` |
| `/help` | Show help | `/help` |
| `quit` or `exit` | Exit | `quit` |

### Command-Line Arguments

```bash
python qa_interface.py \
    --model-dir MODEL_DIR      # Required: path to saved model
    --mode MODE                # interactive/batch/single (default: interactive)
    --question "QUESTION"      # For single mode
    --questions-file FILE      # For batch mode
    --output-file FILE         # Save batch results
    --style STYLE              # simple/instructive/conversational/direct
    --temperature TEMP         # 0.1-2.0 (default: 0.7)
    --max-length LEN           # Max tokens (default: 100)
    --top-k K                  # Top-k sampling (default: 40)
```

## How It Works

### 1. Question Formatting

Input: `"What is AI?"`

Formatted prompt (simple style):
```
Q: What is AI?
A:
```

### 2. Generation

The model generates autoregressive continuation:
```
Q: What is AI?
A: Artificial intelligence is the simulation of human intelligence 
processes by machines, especially computer systems.
```

### 3. Answer Extraction

The interface extracts just the answer part:
```
Artificial intelligence is the simulation of human intelligence 
processes by machines, especially computer systems.
```

## Limitations

1. **Not a true Q&A system**: This is generation, not retrieval or reasoning
2. **Quality varies**: Depends on training data and model size
3. **No context memory**: Each question is independent (unless you build it in)
4. **No fact-checking**: Model may generate plausible but incorrect answers

## Integration into Your Code

```python
from qa_interface import QAInterface
from rc_llm import RCLLM
from training_utils import Tokenizer

# Load model
model = RCLLM.load('./my_model')
tokenizer = Tokenizer.load('./my_model/tokenizer.json')

# Create Q&A interface
qa = QAInterface(model, tokenizer)

# Ask a question
answer = qa.ask("What is machine learning?", 
                style='simple', 
                temperature=0.7)
print(answer)

# Ask multiple questions
questions = [
    "What is AI?",
    "How does it work?",
    "What are its applications?"
]
answers = qa.batch_ask(questions, style='instructive')
for q, a in zip(questions, answers):
    print(f"Q: {q}")
    print(f"A: {a}\n")
```

## Advanced: Multi-Turn Conversations

For conversations with context, you can modify the approach:

```python
# Maintain conversation history
conversation_history = ""

# First turn
question1 = "What is AI?"
prompt1 = conversation_history + f"Q: {question1}\nA:"
# Generate and get answer1
conversation_history += f"Q: {question1}\nA: {answer1}\n"

# Second turn (with context)
question2 = "How is it used?"
prompt2 = conversation_history + f"Q: {question2}\nA:"
# Generate with context
```

This gives the model access to previous Q&A pairs.

## Summary

The Q&A interface makes RC-LLM easy to use for question-answering:

✅ Simple interactive mode  
✅ Batch processing support  
✅ Multiple prompt styles  
✅ Answer extraction  
✅ Easy integration  

Just remember: quality depends on your training data!
