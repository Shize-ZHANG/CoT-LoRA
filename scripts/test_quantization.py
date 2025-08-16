#!/usr/bin/env python3
"""
Quantization Test Script
Test 4-bit quantization with a small model before using LLaMA2-13B
"""

import os
import sys
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def test_4bit_quantization():
    """Test 4-bit quantization with a small model"""
    logger.info("Testing 4-bit quantization...")
    
    try:
        # Test with a small model first
        model_name = "microsoft/DialoGPT-small"  # Small model for testing
        
        logger.info(f"Loading small model: {model_name}")
        
        # Load tokenizer
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        tokenizer.pad_token = tokenizer.eos_token
        
        # Load model with 4-bit quantization
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16,
            device_map="auto",
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4"
        )
        
        logger.info("✓ 4-bit quantization test successful")
        
        # Test inference
        test_input = "Hello, how are you?"
        inputs = tokenizer(test_input, return_tensors="pt")
        
        # Move inputs to GPU
        inputs = {k: v.to(model.device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = model.generate(
                inputs["input_ids"],
                max_length=50,
                num_return_sequences=1,
                pad_token_id=tokenizer.eos_token_id
            )
        
        response = tokenizer.decode(outputs[0], skip_special_tokens=True)
        logger.info(f"✓ Test inference successful: {response}")
        
        # Check memory usage
        if torch.cuda.is_available():
            gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
            allocated_memory = torch.cuda.memory_allocated(0) / 1024**3
            logger.info(f"✓ GPU memory: {allocated_memory:.1f}GB / {gpu_memory:.1f}GB")
        
        return True
        
    except Exception as e:
        logger.error(f"✗ 4-bit quantization test failed: {e}")
        return False

def test_llama2_access():
    """Test if we can access LLaMA2 model"""
    logger.info("Testing LLaMA2 model access...")
    
    token = os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN")
    
    if not token:
        logger.warning("No Hugging Face token found")
        logger.info("Please set HF_TOKEN environment variable")
        return False
    
    try:
        from huggingface_hub import model_info
        info = model_info("meta-llama/Llama-2-13b-hf", token=token)
        logger.info("✓ LLaMA2 model access confirmed")
        return True
    except Exception as e:
        logger.error(f"✗ Cannot access LLaMA2 model: {e}")
        return False

def main():
    """Main function"""
    logger.info("=" * 60)
    logger.info("Quantization and Model Access Test")
    logger.info("=" * 60)
    
    # Test 4-bit quantization
    if not test_4bit_quantization():
        logger.error("4-bit quantization test failed")
        sys.exit(1)
    
    # Test LLaMA2 access
    if not test_llama2_access():
        logger.warning("LLaMA2 access not available")
        logger.info("You may need to request access at: https://huggingface.co/meta-llama/Llama-2-13b-hf")
    
    logger.info("\n" + "=" * 60)
    logger.info("All tests completed!")
    logger.info("=" * 60)

if __name__ == "__main__":
    main() 