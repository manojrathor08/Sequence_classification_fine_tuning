# BERT Sequence Classification Fine-tuning

A simple implementation for fine-tuning BERT on sequence classification tasks using Hugging Face Transformers. This notebook fine-tunes BERT-base-uncased on the MRPC dataset from the GLUE benchmark.

## Features

- Fine-tuning BERT for binary classification (paraphrase detection)
- Progress bars for training and evaluation
- Optimized data loading with parallel workers
- Automatic evaluation with accuracy and F1 score metrics

## Requirements

- Python 3.8+
- PyTorch
- CUDA-capable GPU (recommended) or CPU

## Installation

Install the required packages:

```bash
pip install transformers datasets evaluate accelerate torch numpy tqdm
```

Or use the requirements file:

```bash
pip install -r requirements.txt
```

## Usage

Open the notebook `sequence_classifcation_fine_tuning.ipynb` in Jupyter or Google Colab and run all cells. The notebook will:

1. Check GPU availability
2. Install required packages
3. Load and preprocess the MRPC dataset
4. Fine-tune BERT for 10 epochs
5. Display training progress with accuracy and F1 scores

### Key Parameters

You can adjust these in the notebook:

- `model_ckpt`: Model checkpoint (default: `'bert-base-uncased'`)
- `batch_size`: Batch size (default: `32`)
- `num_epochs`: Number of epochs (default: `10`)
- `learning_rate`: Learning rate (default: `5e-5`)
- `weight_decay`: Weight decay (default: `0.01`)

## Dataset

Uses the MRPC (Microsoft Research Paraphrase Corpus) dataset from GLUE:
- Task: Binary classification (paraphrase detection)
- Train: 3,668 examples
- Validation: 408 examples
- Test: 1,725 examples

## Implementation Details

The notebook follows a standard fine-tuning workflow:

1. Load and tokenize the MRPC dataset
2. Set up BERT model with classification head
3. Configure optimizer (AdamW) and learning rate scheduler
4. Train with progress tracking
5. Evaluate on validation set after each epoch

### Optimizations

- Parallel data loading with multiple workers
- Dynamic batch padding for memory efficiency
- Progress bars for training and evaluation
- Weight decay regularization

## Expected Results

After training for 10 epochs, you should see:
- Accuracy: ~86-87%
- F1 Score: ~90-91%

## Project Structure

```
├── sequence_classifcation_fine_tuning.ipynb  # Main notebook
├── requirements.txt                          # Dependencies
├── README.md                                 # This file
├── .gitignore                                # Git ignore rules
└── LICENSE                                   # MIT License
```

## GPU Requirements

- Minimum: 4GB VRAM (reduce batch_size to 16 if needed)
- Recommended: 8GB+ VRAM
- CPU training works but is much slower

## Notes

- First run will download the BERT model and dataset (~500MB)
- The code can be easily adapted for other GLUE tasks
- Training takes about 10-15 minutes on a Tesla T4 GPU

## License

MIT License - see LICENSE file for details.

## Acknowledgments

- Hugging Face for the Transformers library
- GLUE Benchmark for the MRPC dataset

