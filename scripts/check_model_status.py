#!/usr/bin/env python3
"""
Model Status Check Script
Check the current status of model preparation and configuration
"""

import os
import sys
from pathlib import Path
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ModelStatusChecker:
    def __init__(self):
        self.base_model_dir = Path("models/base")
        self.config_dir = Path("configs")
        self.data_dir = Path("data/processed")
    
    def check_base_model(self):
        """Check if base model is available"""
        logger.info("Checking base model status...")
        
        if not self.base_model_dir.exists():
            logger.warning("  ⚠ Base model directory not found")
            return False
        
        # Check for available models (LLaMA2 or DialoGPT)
        llama2_dirs = list(self.base_model_dir.glob("Llama-2-13b-hf*"))
        dialogpt_dirs = list(self.base_model_dir.glob("models--microsoft--DialoGPT-large*"))
        
        if not llama2_dirs and not dialogpt_dirs:
            logger.warning("  ⚠ No base model found")
            logger.info("  Run: python3 scripts/model_preparation.py")
            return False
        
        if llama2_dirs:
            model_path = llama2_dirs[0]
            model_type = "LLaMA2-13B"
            required_files = [
                "config.json",
                "tokenizer.model", 
                "tokenizer_config.json",
                "special_tokens_map.json"
            ]
        else:
            # For DialoGPT, look in snapshots directory
            dialogpt_base = dialogpt_dirs[0]
            snapshot_dirs = list(dialogpt_base.glob("snapshots/*"))
            if not snapshot_dirs:
                logger.warning("  ⚠ DialoGPT model incomplete")
                return False
            model_path = snapshot_dirs[0]
            model_type = "DialoGPT-Large"
            required_files = [
                "config.json",
                "tokenizer_config.json",
                "vocab.json",
                "merges.txt"
            ]
        
        logger.info(f"  ✓ Found {model_type} model: {model_path.name}")
        
        missing_files = []
        for file_name in required_files:
            file_path = model_path / file_name
            if not file_path.exists():
                missing_files.append(file_name)
        
        if missing_files:
            logger.warning(f"  ⚠ Missing files: {missing_files}")
            return False
        
        # Check for model weights
        weight_files = list(model_path.glob("*.safetensors")) + list(model_path.glob("*.bin"))
        if not weight_files:
            logger.warning("  ⚠ No model weight files found")
            return False
        
        logger.info(f"  ✓ Model files complete ({len(weight_files)} weight files)")
        return True
    
    def check_configurations(self):
        """Check if configurations are ready"""
        logger.info("Checking configurations...")
        
        config_files = [
            "lora_config.yaml",
            "training_config.yaml",
            "model_config.yaml"
        ]
        
        missing_configs = []
        for config_file in config_files:
            config_path = self.config_dir / config_file
            if not config_path.exists():
                missing_configs.append(config_file)
        
        if missing_configs:
            logger.warning(f"  ⚠ Missing configs: {missing_configs}")
            return False
        
        logger.info("  ✓ All configuration files present")
        return True
    
    def check_data_preparation(self):
        """Check if data preparation is complete"""
        logger.info("Checking data preparation...")
        
        if not self.data_dir.exists():
            logger.warning("  ⚠ Processed data directory not found")
            return False
        
        required_data_files = [
            "train_data.json",
            "val_data.json", 
            "test_data.json",
            "data_analysis.json"
        ]
        
        missing_data = []
        for data_file in required_data_files:
            file_path = self.data_dir / data_file
            if not file_path.exists():
                missing_data.append(data_file)
        
        if missing_data:
            logger.warning(f"  ⚠ Missing data files: {missing_data}")
            return False
        
        logger.info("  ✓ All data files present")
        return True
    
    def check_environment(self):
        """Check environment variables and dependencies"""
        logger.info("Checking environment...")
        
        # Check HF token
        hf_token = os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN")
        if not hf_token:
            logger.warning("  ⚠ Hugging Face token not set")
            logger.info("  Set HF_TOKEN environment variable")
            return False
        
        logger.info("  ✓ Hugging Face token available")
        
        # Check GPU
        try:
            import torch
            if torch.cuda.is_available():
                gpu_name = torch.cuda.get_device_name(0)
                gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
                logger.info(f"  ✓ GPU: {gpu_name} ({gpu_memory:.1f}GB)")
            else:
                logger.warning("  ⚠ CUDA not available")
                return False
        except ImportError:
            logger.warning("  ⚠ PyTorch not available")
            return False
        
        return True
    
    def get_status_summary(self):
        """Get overall status summary"""
        logger.info("=" * 60)
        logger.info("Model Preparation Status Check")
        logger.info("=" * 60)
        
        checks = []
        
        checks.append(("Environment", self.check_environment()))
        checks.append(("Data Preparation", self.check_data_preparation()))
        checks.append(("Configurations", self.check_configurations()))
        checks.append(("Base Model", self.check_base_model()))
        
        # Summary
        logger.info("\n" + "=" * 60)
        logger.info("Status Summary:")
        logger.info("=" * 60)
        
        passed = 0
        total = len(checks)
        
        for check_name, result in checks:
            status = "✓ READY" if result else "✗ NOT READY"
            logger.info(f"{check_name}: {status}")
            if result:
                passed += 1
        
        logger.info(f"\nOverall Progress: {passed}/{total} components ready")
        
        if passed == total:
            logger.info("🎉 All components ready! You can start LoRA training.")
            return True
        elif passed >= 2:
            logger.info("⚠ Some components ready. Continue with model preparation.")
            return False
        else:
            logger.info("⚠ Most components missing. Start with environment setup.")
            return False

def main():
    """Main function"""
    checker = ModelStatusChecker()
    success = checker.get_status_summary()
    
    if not success:
        sys.exit(1)

if __name__ == "__main__":
    main() 