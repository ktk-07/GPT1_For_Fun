# Setup Guide

This guide will help you set up the environment and run the GPT-1 implementation from scratch.

## Prerequisites

- Python 3.8 or higher
- CUDA-capable GPU (recommended for training, but CPU will work for evaluation)
- Git

## Step 1: Clone the Repository

```bash
git clone <repository-url>
cd gpt1_for_fun
```

## Step 2: Create a Virtual Environment

### Option A: Using Conda (Recommended)

```bash
# Create a new conda environment
conda create -n gpt1_env python=3.11

# Activate the environment
conda activate gpt1_env
```

### Option B: Using venv

```bash
# Create a virtual environment
python -m venv gpt1_env

# Activate the environment
# On Linux/Mac:
source gpt1_env/bin/activate
# On Windows:
gpt1_env\Scripts\activate
```

## Step 3: Install Dependencies

```bash
# Install PyTorch (choose the appropriate version for your system)
# For CUDA 11.8:
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# For CUDA 12.1:
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# For CPU only:
pip install torch torchvision torchaudio

# Install other required packages
pip install transformers datasets huggingface_hub
pip install numpy pandas matplotlib tqdm
pip install jupyter ipywidgets
pip install python-dotenv
pip install typing_extensions
```

### Alternative: Install from requirements.txt (if available)

```bash
pip install -r requirements.txt
```

## Step 4: Set Up Hugging Face Token (Optional but Recommended)

Some datasets require authentication. To use Hugging Face datasets:

1. Create a Hugging Face account at [https://huggingface.co](https://huggingface.co)
2. Generate a token at [https://huggingface.co/settings/tokens](https://huggingface.co/settings/tokens)
3. Create a `.env` file in the project root:

```bash
# Create .env file
touch .env
```

4. Add your token to the `.env` file:

```
HF_TOKEN=your_huggingface_token_here
```

**Note**: The `.env` file is already in `.gitignore`, so your token won't be committed.

Alternatively, you can login directly:

```bash
huggingface-cli login
```

## Step 5: Verify Installation

Test that everything is installed correctly:

```bash
python -c "import torch; import transformers; import datasets; print('All packages installed successfully!')"
```

Check CUDA availability (if using GPU):

```bash
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
```

## Step 6: Run the Notebooks

### Start Jupyter Notebook

```bash
jupyter notebook
```

Or if you prefer JupyterLab:

```bash
jupyter lab
```

### Notebook Execution Order

1. **`testing_sublayers.ipynb`** (Optional)
   - Tests individual components
   - Good for understanding the architecture

2. **`training_with_prebuilt_tokenizer.ipynb`**
   - Main training notebook
   - Trains the GPT-1 model on open-phi/textbooks dataset
   - Saves checkpoints every 10 epochs

3. **`testing_eval.ipynb`**
   - Comprehensive evaluation notebook
   - Evaluates on multiple benchmarks:
     - Open-Phi Textbooks (in-domain)
     - WikiText-2 (standard benchmark)
     - HellaSwag (commonsense reasoning)
   - Requires trained model checkpoints

### Running Training

1. Open `notebook/training_with_prebuilt_tokenizer.ipynb`
2. Make sure you're in the `notebook/` directory context (the notebook adds parent directory to path)
3. Run cells sequentially
4. Training will save checkpoints as `.pt` files in the `notebook/` directory

### Running Evaluation

1. Open `notebook/testing_eval.ipynb`
2. Ensure you have model checkpoints (`.pt` files) in the `notebook/` directory
3. Run cells sequentially
4. Results will be displayed with plots and metrics

## Project Structure

```
gpt1_for_fun/
├── custom_gpt1.py          # Main model class
├── gpt1_layer.py           # Decoder layer
├── gpt1_sublayers.py       # Sublayers (attention, FFN, etc.)
├── gpt1_utils.py           # Utility functions
├── notebook/
│   ├── training_with_prebuilt_tokenizer.ipynb
│   ├── testing_sublayers.ipynb
│   ├── testing_eval.ipynb
│   └── *.pt                # Model checkpoints (generated)
├── README.md
├── SETUP.md
└── .env                     # Hugging Face token (create this)
```

## Configuration

### Model Hyperparameters

Default configuration (can be modified in notebooks):
- **Embedding dimension**: 768
- **Number of layers**: 2 (configurable)
- **Attention heads**: 12
- **Feedforward inner dimension**: 3072
- **Max sequence length**: 512
- **Batch size**: 32
- **Learning rate**: 2.5e-4 (with warmup and cosine annealing)

### Training Settings

- **Epochs**: 300
- **Warmup steps**: 2,000
- **Weight decay**: 0.01
- **Dropout**: 0.1
- **Checkpoint frequency**: Every 10 epochs

## Troubleshooting

### CUDA Out of Memory

If you encounter CUDA out of memory errors:
- Reduce batch size (e.g., from 32 to 16 or 8)
- Reduce max sequence length
- Use gradient accumulation

### Dataset Download Issues

If datasets fail to download:
- Check your internet connection
- Verify your Hugging Face token is set correctly
- Try downloading datasets manually:
  ```python
  from datasets import load_dataset
  ds = load_dataset("open-phi/textbooks")
  ```

### Import Errors

If you get import errors:
- Make sure you're running notebooks from the correct directory
- Check that the parent directory is in Python path (notebooks handle this automatically)
- Verify all packages are installed: `pip list`

### Jupyter Widgets Warning

If you see tqdm widget warnings:
```bash
pip install --upgrade ipywidgets
jupyter nbextension enable --py widgetsnbextension
```

## System Requirements

### Minimum Requirements
- **RAM**: 8GB
- **Storage**: 5GB free space
- **GPU**: Optional (CPU training is very slow)

### Recommended Requirements
- **RAM**: 16GB+
- **Storage**: 10GB+ free space
- **GPU**: NVIDIA GPU with 8GB+ VRAM (for reasonable training speed)
- **CUDA**: 11.8 or 12.1

## Next Steps

1. Read the [README.md](README.md) for project overview
2. Start with `testing_sublayers.ipynb` to understand the components
3. Run `training_with_prebuilt_tokenizer.ipynb` to train a model
4. Evaluate with `testing_eval.ipynb`

## Getting Help

- Check the code comments in the Python files
- Review the original GPT-1 paper (linked in README.md)
- Examine the notebook cells for detailed explanations

## Notes

- Training on CPU will be very slow (hours to days for 300 epochs)
- GPU training is highly recommended
- The 2-layer model is smaller than the original 12-layer GPT-1, so expect different performance
- Checkpoints are saved automatically during training
