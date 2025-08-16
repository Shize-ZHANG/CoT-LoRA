#!/usr/bin/env python3
"""
LoRA Training Script for CoT (Chain-of-Thought) Model
Trains a LoRA model on the Break dataset using DialoGPT-large as base
"""

import os
import sys
import json
import logging
import argparse
from pathlib import Path
from typing import Dict, Any, Optional

import torch
import numpy as np
from datasets import Dataset, load_dataset
from transformers import (
    AutoTokenizer, 
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
    BitsAndBytesConfig
)
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
    TaskType
)
import yaml

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('logs/lora_training.log'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

class LoRATrainer:
    """LoRA Training Manager"""
    
    def __init__(self, config_dir: str = "configs"):
        self.config_dir = Path(config_dir)
        self.project_root = Path(__file__).parent.parent
        
        # Load configurations
        self.lora_config = self._load_config("lora_config.yaml")
        self.training_config = self._load_config("training_config.yaml")
        self.model_config = self._load_config("model_config.yaml")
        
        # Setup paths
        self.data_dir = self.project_root / "data" / "processed"
        self.model_dir = self.project_root / "models"
        self.base_model_dir = self.model_dir / "base"
        self.output_dir = self.model_dir / "checkpoints"
        self.logs_dir = self.project_root / "logs"
        
        # Ensure directories exist
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        
        # Training state
        self.model = None
        self.tokenizer = None
        self.trainer = None
        
        logger.info("LoRA Trainer initialized successfully")
    
    def _load_config(self, filename: str) -> Dict[str, Any]:
        """Load configuration file"""
        config_path = self.config_dir / filename
        if not config_path.exists():
            raise FileNotFoundError(f"Configuration file not found: {config_path}")
        
        with open(config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        
        logger.info(f"Loaded configuration: {filename}")
        return config
    
    def _find_base_model(self) -> Path:
        """Find the base model directory"""
        # Look for DialoGPT model
        dialogpt_dirs = list(self.base_model_dir.glob("models--microsoft--DialoGPT-large*"))
        if dialogpt_dirs:
            dialogpt_base = dialogpt_dirs[0]
            snapshot_dirs = list(dialogpt_base.glob("snapshots/*"))
            if snapshot_dirs:
                return snapshot_dirs[0]
        
        # Look for LLaMA2 model
        llama2_dirs = list(self.base_model_dir.glob("Llama-2-13b-hf*"))
        if llama2_dirs:
            return llama2_dirs[0]
        
        raise FileNotFoundError("No base model found")
    
    def load_base_model(self):
        """Load the base model and tokenizer"""
        logger.info("Loading base model and tokenizer...")
        
        model_path = self._find_base_model()
        logger.info(f"Found base model at: {model_path}")
        
        # Determine model type
        is_dialogpt = "DialoGPT" in str(model_path)
        
        # Load tokenizer
        if is_dialogpt:
            from transformers import GPT2Tokenizer
            self.tokenizer = GPT2Tokenizer.from_pretrained(model_path)
            self.tokenizer.pad_token = self.tokenizer.eos_token
            self.tokenizer.padding_side = "right"
        else:
            from transformers import LlamaTokenizer
            self.tokenizer = LlamaTokenizer.from_pretrained(model_path)
            self.tokenizer.pad_token = self.tokenizer.eos_token
            self.tokenizer.padding_side = "right"
        
        logger.info("✓ Tokenizer loaded successfully")
        
        # Load model with quantization
        logger.info("Loading model with 4-bit quantization...")
        
        # Create BitsAndBytesConfig
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4"
        )
        
        if is_dialogpt:
            from transformers import GPT2LMHeadModel
            self.model = GPT2LMHeadModel.from_pretrained(
                model_path,
                torch_dtype=torch.float16,
                device_map="auto",
                quantization_config=bnb_config
            )
            # Enable gradient checkpointing
            self.model.gradient_checkpointing_enable()
            self.model.config.use_cache = False
        else:
            from transformers import LlamaForCausalLM
            self.model = LlamaForCausalLM.from_pretrained(
                model_path,
                torch_dtype=torch.float16,
                device_map="auto",
                quantization_config=bnb_config,
                gradient_checkpointing=True,
                use_cache=False
            )
        
        logger.info("✓ Model loaded successfully")
        
        # Prepare model for k-bit training
        self.model = prepare_model_for_kbit_training(self.model)
        logger.info("✓ Model prepared for k-bit training")
    
    def setup_lora(self):
        """Setup LoRA configuration"""
        logger.info("Setting up LoRA configuration...")
        
        # Create LoRA config
        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            inference_mode=False,
            r=self.lora_config["r"],
            lora_alpha=self.lora_config["lora_alpha"],
            lora_dropout=self.lora_config["lora_dropout"],
            target_modules=self.lora_config["target_modules"],
            modules_to_save=self.lora_config.get("modules_to_save", []),
            bias=self.lora_config.get("bias", "none")
        )
        
        # Apply LoRA
        self.model = get_peft_model(self.model, lora_config)
        
        # Print trainable parameters
        self.model.print_trainable_parameters()
        
        logger.info("✓ LoRA configuration applied successfully")
    
    def load_dataset(self):
        """Load and prepare the dataset"""
        logger.info("Loading and preparing dataset...")
        
        # Load processed datasets
        train_data = self._load_json_data("train_data.json")
        val_data = self._load_json_data("val_data.json")
        
        # Convert to HuggingFace datasets
        train_dataset = Dataset.from_list(train_data)
        val_dataset = Dataset.from_list(val_data)
        
        logger.info(f"✓ Loaded {len(train_dataset)} training samples")
        logger.info(f"✓ Loaded {len(val_dataset)} validation samples")
        
        return train_dataset, val_dataset
    
    def _load_json_data(self, filename: str) -> list:
        """Load JSON data file"""
        file_path = self.data_dir / filename
        if not file_path.exists():
            raise FileNotFoundError(f"Data file not found: {file_path}")
        
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        return data
    
    def tokenize_function(self, examples):
        """Tokenize the examples"""
        # Combine instruction, input, and output
        texts = []
        for instruction, input_text, output in zip(
            examples["instruction"], 
            examples["input"], 
            examples["output"]
        ):
            # Format: instruction + input + output
            text = f"{instruction}\n\nInput: {input_text}\n\nOutput: {output}"
            texts.append(text)
        
        # Tokenize
        tokenized = self.tokenizer(
            texts,
            truncation=True,
            padding=False,
            max_length=512,
            return_tensors=None
        )
        
        # Add labels (same as input_ids for causal LM)
        tokenized["labels"] = tokenized["input_ids"].copy()
        
        return tokenized
    
    def setup_training(self, train_dataset, val_dataset):
        """Setup training configuration"""
        logger.info("Setting up training configuration...")
        
        # Tokenize datasets
        logger.info("Tokenizing datasets...")
        train_dataset = train_dataset.map(
            self.tokenize_function,
            batched=True,
            remove_columns=train_dataset.column_names
        )
        val_dataset = val_dataset.map(
            self.tokenize_function,
            batched=True,
            remove_columns=val_dataset.column_names
        )
        
        # Data collator
        data_collator = DataCollatorForLanguageModeling(
            tokenizer=self.tokenizer,
            mlm=False
        )
        
        # Training arguments
        training_args = TrainingArguments(
            output_dir=str(self.output_dir),
            **self.training_config
        )
        
        # Create trainer
        self.trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,
            data_collator=data_collator,
            tokenizer=self.tokenizer
        )
        
        logger.info("✓ Training configuration setup completed")
    
    def train(self):
        """Start training"""
        logger.info("Starting LoRA training...")
        logger.info("=" * 60)
        
        try:
            # Start training
            train_result = self.trainer.train()
            
            # Save final model
            logger.info("Training completed. Saving final model...")
            self.trainer.save_model()
            
            # Save training results
            metrics = train_result.metrics
            logger.info(f"Training completed with metrics: {metrics}")
            
            # Save metrics to file
            metrics_file = self.output_dir / "training_metrics.json"
            with open(metrics_file, 'w') as f:
                json.dump(metrics, f, indent=2)
            
            logger.info(f"✓ Training metrics saved to: {metrics_file}")
            logger.info("✓ LoRA training completed successfully!")
            
            return True
            
        except Exception as e:
            logger.error(f"Training failed: {e}")
            return False
    
    def run(self):
        """Run the complete training pipeline"""
        logger.info("=" * 60)
        logger.info("LoRA Training Pipeline Started")
        logger.info("=" * 60)
        
        try:
            # Step 1: Load base model
            self.load_base_model()
            
            # Step 2: Setup LoRA
            self.setup_lora()
            
            # Step 3: Load dataset
            train_dataset, val_dataset = self.load_dataset()
            
            # Step 4: Setup training
            self.setup_training(train_dataset, val_dataset)
            
            # Step 5: Start training
            success = self.train()
            
            if success:
                logger.info("🎉 LoRA training completed successfully!")
                return True
            else:
                logger.error("❌ LoRA training failed!")
                return False
                
        except Exception as e:
            logger.error(f"Training pipeline failed: {e}")
            return False

def main():
    """Main function"""
    parser = argparse.ArgumentParser(description="LoRA Training Script")
    parser.add_argument(
        "--config-dir", 
        default="configs",
        help="Directory containing configuration files"
    )
    
    args = parser.parse_args()
    
    # Create and run trainer
    trainer = LoRATrainer(config_dir=args.config_dir)
    success = trainer.run()
    
    if success:
        print("\n🎉 LoRA training completed successfully!")
        print(f"Checkpoints saved to: {trainer.output_dir}")
        print(f"Logs saved to: {trainer.logs_dir}")
    else:
        print("\n❌ LoRA training failed!")
        print("Check the logs for details")
        sys.exit(1)

if __name__ == "__main__":
    main() 