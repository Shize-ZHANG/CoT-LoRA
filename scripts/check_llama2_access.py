#!/usr/bin/env python3
"""
LLaMA2 Access Status Checker
Check access status and provide alternative models
"""

import os
import sys
from huggingface_hub import model_info, HfApi
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class LLaMA2AccessChecker:
    def __init__(self):
        self.token = os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN")
        self.api = HfApi(token=self.token)
        
        # Alternative models for CoT training
        self.alternative_models = [
            "microsoft/DialoGPT-large",
            "EleutherAI/pythia-6.9b",
            "facebook/opt-6.7b",
            "microsoft/DialoGPT-medium"
        ]
    
    def check_llama2_access(self):
        """Check LLaMA2 access status"""
        logger.info("Checking LLaMA2 access status...")
        
        try:
            info = model_info("meta-llama/Llama-2-13b-hf", token=self.token)
            logger.info("✓ LLaMA2 access granted!")
            logger.info(f"  Model: {info.modelId}")
            logger.info(f"  Last modified: {info.lastModified}")
            return True
        except Exception as e:
            if "403" in str(e) or "awaiting review" in str(e).lower():
                logger.warning("⚠ LLaMA2 access pending review")
                logger.info("  Your request is awaiting approval from Meta")
                logger.info("  This usually takes 1-7 days")
                logger.info("  Visit: https://huggingface.co/meta-llama/Llama-2-13b-hf")
                return False
            else:
                logger.error(f"✗ Error checking access: {e}")
                return False
    
    def check_alternative_models(self):
        """Check availability of alternative models"""
        logger.info("Checking alternative models...")
        
        available_models = []
        
        for model_name in self.alternative_models:
            try:
                info = model_info(model_name, token=self.token)
                available_models.append({
                    "name": model_name,
                    "size": info.safetensors.get("total", "Unknown") if info.safetensors else "Unknown",
                    "downloads": info.downloads,
                    "likes": info.likes
                })
                logger.info(f"  ✓ {model_name}")
            except Exception as e:
                logger.warning(f"  ⚠ {model_name}: {e}")
        
        return available_models
    
    def recommend_model(self, available_models):
        """Recommend the best alternative model"""
        if not available_models:
            return None
        
        # Sort by downloads and likes
        sorted_models = sorted(available_models, 
                              key=lambda x: (x.get("downloads", 0), x.get("likes", 0)), 
                              reverse=True)
        
        return sorted_models[0]
    
    def create_alternative_config(self, model_name):
        """Create configuration for alternative model"""
        logger.info(f"Creating configuration for {model_name}...")
        
        # Update model config
        model_config_path = "configs/model_config.yaml"
        if os.path.exists(model_config_path):
            with open(model_config_path, 'r') as f:
                content = f.read()
            
            # Replace LLaMA2 with alternative model
            content = content.replace("meta-llama/Llama-2-13b-hf", model_name)
            
            with open(model_config_path, 'w') as f:
                f.write(content)
            
            logger.info(f"  ✓ Updated {model_config_path}")
        
        # Create alternative model info
        alt_info_path = "models/base/alternative_model_info.txt"
        with open(alt_info_path, 'w') as f:
            f.write(f"Alternative Model Configuration\n")
            f.write("=" * 40 + "\n")
            f.write(f"Model: {model_name}\n")
            f.write(f"Reason: LLaMA2 access pending\n")
            f.write(f"Status: Ready for training\n")
            f.write(f"\nTo use LLaMA2 when access is granted:\n")
            f.write(f"1. Wait for Meta approval\n")
            f.write(f"2. Run: python3 scripts/model_preparation.py\n")
        
        logger.info(f"  ✓ Created {alt_info_path}")
    
    def check(self):
        """Main check function"""
        logger.info("=" * 60)
        logger.info("LLaMA2 Access Status Check")
        logger.info("=" * 60)
        
        if not self.token:
            logger.error("No HF_TOKEN found")
            return False
        
        # Check LLaMA2 access
        llama2_available = self.check_llama2_access()
        
        if llama2_available:
            logger.info("\n🎉 LLaMA2 is available! You can proceed with model download.")
            return True
        
        # Check alternatives
        logger.info("\nChecking alternative models...")
        available_models = self.check_alternative_models()
        
        if available_models:
            recommended = self.recommend_model(available_models)
            logger.info(f"\n💡 Recommended alternative: {recommended['name']}")
            logger.info(f"   Downloads: {recommended.get('downloads', 'Unknown')}")
            logger.info(f"   Likes: {recommended.get('likes', 'Unknown')}")
            
            # Create alternative configuration
            self.create_alternative_config(recommended['name'])
            
            logger.info("\n" + "=" * 60)
            logger.info("Alternative Model Setup Complete!")
            logger.info("=" * 60)
            logger.info("You can now:")
            logger.info("1. Use the alternative model for training")
            logger.info("2. Wait for LLaMA2 access approval")
            logger.info("3. Switch to LLaMA2 when available")
            
            return True
        else:
            logger.error("No alternative models available")
            return False

def main():
    """Main function"""
    checker = LLaMA2AccessChecker()
    success = checker.check()
    
    if not success:
        sys.exit(1)

if __name__ == "__main__":
    main() 