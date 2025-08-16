# Base Model Preparation

## Overview
This directory contains the LLaMA2-13B base model for CoT LoRA training.

## Model Information
- **Model**: LLaMA2-13B (meta-llama/Llama-2-13b-hf)
- **Size**: ~13 billion parameters
- **Quantization**: 4-bit (NF4) for RTX 4090 compatibility
- **Memory Usage**: ~20GB (optimized for RTX 4090)

## Access Requirements
To download the LLaMA2 model, you need:
1. **Hugging Face Account**: Create at https://huggingface.co
2. **Access Request**: Request access to LLaMA2 at https://huggingface.co/meta-llama/Llama-2-13b-hf
3. **Access Token**: Set as environment variable `HF_TOKEN`

## Setup Instructions

### 1. Set Environment Variable
```bash
export HF_TOKEN="your_huggingface_token_here"
```

### 2. Run Model Preparation
```bash
python3 scripts/model_preparation.py
```

### 3. Verify Model
```bash
python3 scripts/verify_lora_config.py
```

## Model Configuration
The model is configured with aggressive quantization to fit in RTX 4090:

```yaml
# Key settings
load_in_4bit: true
bnb_4bit_compute_dtype: "float16"
bnb_4bit_use_double_quant: true
bnb_4bit_quant_type: "nf4"
max_memory: {0: "20GB"}
gradient_checkpointing: true
use_cache: false
```

## Expected Files
After successful download:
- `config.json` - Model configuration
- `tokenizer.model` - Tokenizer model
- `tokenizer_config.json` - Tokenizer configuration
- `special_tokens_map.json` - Special tokens mapping
- Multiple `.safetensors` files - Model weights
- `model_info.txt` - Model information summary

## Memory Optimization
- **4-bit Quantization**: Reduces memory usage by ~75%
- **Gradient Checkpointing**: Trades compute for memory
- **Disabled Cache**: Saves memory during training
- **Flash Attention**: More memory-efficient attention

## Troubleshooting
- **Out of Memory**: Reduce batch size or use more aggressive quantization
- **Access Denied**: Ensure you have LLaMA2 access and valid token
- **Download Failed**: Check internet connection and token validity

## Next Steps
Once the base model is ready:
1. Verify LoRA configuration
2. Prepare training data
3. Start LoRA fine-tuning 