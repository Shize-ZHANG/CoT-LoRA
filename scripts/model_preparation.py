#!/usr/bin/env python3
"""
Model Preparation Script
Download and setup LLaMA2-13B base model for CoT LoRA training
"""

import os
import sys
import torch
from pathlib import Path
from transformers import LlamaTokenizer, LlamaForCausalLM
from huggingface_hub import snapshot_download
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ModelPreparation:
    def __init__(self, base_model_dir: str = "models/base"):
        self.base_model_dir = Path(base_model_dir)
        self.base_model_dir.mkdir(parents=True, exist_ok=True)
        
        # Model configuration for RTX 4090
        self.model_config = {
            "base_model": "microsoft/DialoGPT-large",
            "torch_dtype": "float16",
            "device_map": "auto",
            "load_in_4bit": True,
            "bnb_4bit_compute_dtype": "float16",
            "bnb_4bit_use_double_quant": True,
            "bnb_4bit_quant_type": "nf4",
            "max_memory": {0: "20GB"},  # Reserve 2GB for RTX 4090
            "gradient_checkpointing": True,
            "use_cache": False
        }
    
    def check_hf_token(self):
        """Check if Hugging Face token is available"""
        token = os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN")
        
        if not token:
            logger.warning("Hugging Face token not found in environment variables")
            logger.info("Please set HF_TOKEN or HUGGING_FACE_HUB_TOKEN environment variable")
            logger.info("You can get your token from: https://huggingface.co/settings/tokens")
            logger.info("For LLaMA2 access, you need to request access at: https://huggingface.co/meta-llama/Llama-2-13b-hf")
            return False
        
        return True
    
    def download_base_model(self):
        """Download LLaMA2-13B base model"""
        logger.info("Starting LLaMA2-13B model download...")
        
        if not self.check_hf_token():
            logger.error("Cannot proceed without Hugging Face token")
            return None
        
        try:
            # Download model
            model_path = snapshot_download(
                repo_id=self.model_config["base_model"],
                cache_dir=self.base_model_dir,
                use_auth_token=os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN")
            )
            
            logger.info(f"✓ Model downloaded successfully to: {model_path}")
            return model_path
            
        except Exception as e:
            logger.error(f"Error downloading model: {e}")
            return None
    
    def verify_model_files(self, model_path: str):
        """Verify that all necessary model files are present"""
        logger.info("Verifying model files...")
        
        model_dir = Path(model_path)
        
        # Check if this is a GPT2-style model (DialoGPT) or LLaMA2
        if "DialoGPT" in str(model_path):
            # GPT2/DialoGPT format
            required_files = [
                "config.json",
                "tokenizer_config.json",
                "vocab.json",
                "merges.txt"
            ]
            model_type = "GPT2/DialoGPT"
        else:
            # LLaMA2 format
            required_files = [
                "config.json",
                "tokenizer.model",
                "tokenizer_config.json",
                "special_tokens_map.json"
            ]
            model_type = "LLaMA2"
        
        logger.info(f"  Detected model type: {model_type}")
        
        missing_files = []
        for file_name in required_files:
            file_path = model_dir / file_name
            if not file_path.exists():
                missing_files.append(file_name)
            else:
                logger.info(f"  ✓ {file_name}")
        
        if missing_files:
            logger.error(f"Missing required files: {missing_files}")
            return False
        
        # Check for model weights
        weight_files = list(model_dir.glob("*.safetensors")) + list(model_dir.glob("*.bin"))
        if not weight_files:
            logger.error("No model weight files found")
            return False
        
        logger.info(f"  ✓ Found {len(weight_files)} weight files")
        return True
    
    def test_model_loading(self, model_path: str):
        """Test if the model can be loaded successfully"""
        logger.info("Testing model loading...")
        
        try:
            # Load tokenizer based on model type
            logger.info("Loading tokenizer...")
            if "DialoGPT" in str(model_path):
                from transformers import GPT2Tokenizer
                tokenizer = GPT2Tokenizer.from_pretrained(model_path)
                tokenizer.pad_token = tokenizer.eos_token
                tokenizer.padding_side = "right"
            else:
                tokenizer = LlamaTokenizer.from_pretrained(model_path)
                tokenizer.pad_token = tokenizer.eos_token
                tokenizer.padding_side = "right"
            
            logger.info("  ✓ Tokenizer loaded successfully")
            
            # Load model with 4-bit quantization
            logger.info("Loading model (this may take a while)...")
            if "DialoGPT" in str(model_path):
                from transformers import GPT2LMHeadModel
                model = GPT2LMHeadModel.from_pretrained(
                    model_path,
                    torch_dtype=torch.float16,
                    device_map="auto",
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_quant_type="nf4"
                )
                # Enable gradient checkpointing after loading
                model.gradient_checkpointing_enable()
                model.config.use_cache = False
            else:
                model = LlamaForCausalLM.from_pretrained(
                    model_path,
                    torch_dtype=torch.float16,
                    device_map="auto",
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_quant_type="nf4",
                    gradient_checkpointing=True,
                    use_cache=False
                )
            logger.info("  ✓ Model loaded successfully")
            
            # Test basic inference
            logger.info("Testing basic inference...")
            test_input = "Hello, how are you?"
            inputs = tokenizer(test_input, return_tensors="pt")
            
            # Move inputs to the same device as model
            device = next(model.parameters()).device
            inputs = {k: v.to(device) for k, v in inputs.items()}
            
            with torch.no_grad():
                outputs = model.generate(
                    inputs["input_ids"],
                    max_length=50,
                    num_return_sequences=1,
                    pad_token_id=tokenizer.eos_token_id
                )
            
            response = tokenizer.decode(outputs[0], skip_special_tokens=True)
            logger.info(f"  ✓ Test inference successful: {response}")
            
            # Check model parameters
            total_params = sum(p.numel() for p in model.parameters())
            trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            
            logger.info(f"  ✓ Total parameters: {total_params:,}")
            logger.info(f"  ✓ Trainable parameters: {trainable_params:,}")
            
            return True
            
        except Exception as e:
            logger.error(f"Error testing model: {e}")
            return False
    
    def create_model_info(self, model_path: str):
        """Create model information file"""
        logger.info("Creating model information file...")
        
        info_file = self.base_model_dir / "model_info.txt"
        
        try:
            with open(info_file, 'w') as f:
                f.write("DialoGPT-Large Model Information\n")
                f.write("=" * 40 + "\n")
                f.write(f"Model Path: {model_path}\n")
                f.write(f"Model Type: DialoGPT-Large\n")
                f.write(f"Tokenizer: GPT2Tokenizer\n")
                f.write(f"Quantization: 4-bit (NF4)\n")
                f.write(f"Data Type: float16\n")
                f.write(f"Device Map: auto\n")
                f.write(f"Max Memory: 20GB (RTX 4090 optimized)\n")
                f.write("\nConfiguration:\n")
                for key, value in self.model_config.items():
                    f.write(f"  {key}: {value}\n")
            
            logger.info(f"  ✓ Model info saved to: {info_file}")
            
        except Exception as e:
            logger.error(f"Error creating model info: {e}")
    
    def prepare(self):
        """Main preparation pipeline"""
        logger.info("=" * 60)
        logger.info("DialoGPT-Large Model Preparation Started")
        logger.info("=" * 60)
        
        # Check if model already exists
        existing_models = list(self.base_model_dir.glob("DialoGPT-large*"))
        if existing_models:
            logger.info(f"Found existing model: {existing_models[0]}")
            model_path = str(existing_models[0])
        else:
            # Download model
            model_path = self.download_base_model()
            if not model_path:
                logger.error("Model preparation failed")
                return False
        
        # Verify model files
        if not self.verify_model_files(model_path):
            logger.error("Model verification failed")
            return False
        
        # Test model loading
        if not self.test_model_loading(model_path):
            logger.error("Model loading test failed")
            return False
        
        # Create model info
        self.create_model_info(model_path)
        
        logger.info("\n" + "=" * 60)
        logger.info("Model Preparation Completed Successfully!")
        logger.info("=" * 60)
        logger.info(f"✓ Model ready at: {model_path}")
        logger.info("✓ Ready for LoRA training")
        
        return True

def main():
    """Main function"""
    preparer = ModelPreparation()
    success = preparer.prepare()
    
    if not success:
        sys.exit(1)

if __name__ == "__main__":
    main() 