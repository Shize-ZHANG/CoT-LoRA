#!/usr/bin/env python3
"""
V4.1 Dataset Preparation Script
Converts query and gold_subtasks into CoT training format
"""

import os
import sys
import json
import logging
from pathlib import Path
from typing import Dict, List, Any
import random

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class V41DatasetPreparer:
    """Prepare V4.1 dataset for CoT training"""
    
    def __init__(self, data_dir: str = "../V4.1", output_dir: str = "data/v41_processed", max_train_samples: int = 300):
        self.data_dir = Path(data_dir)
        self.output_dir = Path(output_dir)
        self.max_train_samples = max_train_samples
        
        # Ensure output directory exists
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Dataset files
        self.dataset_files = [
            "test_singlechoice.json",
            "test_multichoice.json", 
            "test_report.json"
        ]
        
        logger.info(f"V4.1 Dataset Preparer initialized (max_train_samples: {max_train_samples})")
    
    def load_dataset(self, filename: str) -> List[Dict[str, Any]]:
        """Load dataset from JSON file"""
        file_path = self.data_dir / filename
        if not file_path.exists():
            raise FileNotFoundError(f"Dataset file not found: {file_path}")
        
        logger.info(f"Loading dataset: {filename}")
        
        data = []
        with open(file_path, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                try:
                    item = json.loads(line.strip())
                    data.append(item)
                except json.JSONDecodeError as e:
                    logger.warning(f"Error parsing line {line_num} in {filename}: {e}")
                    continue
        
        logger.info(f"Loaded {len(data)} samples from {filename}")
        return data
    
    def convert_to_cot_format(self, item: Dict[str, Any]) -> Dict[str, str]:
        """Convert a single item to CoT format"""
        query = item.get('query', '')
        gold_subtasks = item.get('gold_subtasks', [])
        
        # Build the instruction
        instruction = "Given the following database query, break it down into a step-by-step execution plan with specific tools and actions."
        
        # Build the input (query)
        input_text = f"Query: {query}"
        
        # Build the output (gold_subtasks)
        output_parts = []
        for i, subtask in enumerate(gold_subtasks, 1):
            subtask_id = subtask.get('subtask_id', f'step_{i}')
            tool = subtask.get('tool', 'unknown_tool')
            description = subtask.get('description', '')
            input_params = subtask.get('input', {})
            
            # Format the subtask
            step_text = f"Step {i}: {subtask_id}\n"
            step_text += f"Tool: {tool}\n"
            
            if input_params:
                step_text += f"Input Parameters: {json.dumps(input_params, ensure_ascii=False)}\n"
            
            step_text += f"Description: {description}"
            output_parts.append(step_text)
        
        output_text = "\n\n".join(output_parts)
        
        return {
            "instruction": instruction,
            "input": input_text,
            "output": output_text
        }
    
    def prepare_training_data(self) -> Dict[str, List[Dict[str, str]]]:
        """Prepare all training data"""
        logger.info("Starting V4.1 dataset preparation...")
        
        all_data = []
        
        # Load and process each dataset file
        for filename in self.dataset_files:
            try:
                data = self.load_dataset(filename)
                logger.info(f"Processing {len(data)} samples from {filename}")
                
                for item in data:
                    cot_item = self.convert_to_cot_format(item)
                    all_data.append(cot_item)
                    
            except Exception as e:
                logger.error(f"Error processing {filename}: {e}")
                continue
        
        logger.info(f"Total samples prepared: {len(all_data)}")
        
        # Shuffle data
        random.shuffle(all_data)
        
        # Split into train/validation/test with size limits
        total_samples = len(all_data)
        
        # Limit training samples
        train_size = min(self.max_train_samples, int(0.8 * total_samples))
        val_size = min(int(0.1 * train_size), int(0.1 * total_samples))  # 10% of train size
        test_size = min(int(0.1 * train_size), int(0.1 * total_samples))  # 10% of train size
        
        train_data = all_data[:train_size]
        val_data = all_data[train_size:train_size + val_size]
        test_data = all_data[train_size + val_size:train_size + val_size + test_size]
        
        return {
            "train": train_data,
            "validation": val_data,
            "test": test_data
        }
    
    def save_datasets(self, datasets: Dict[str, List[Dict[str, str]]]):
        """Save processed datasets"""
        logger.info("Saving processed datasets...")
        
        for split_name, data in datasets.items():
            output_file = self.output_dir / f"{split_name}_data.json"
            
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            
            logger.info(f"Saved {split_name} dataset: {len(data)} samples -> {output_file}")
    
    def generate_data_analysis(self, datasets: Dict[str, List[Dict[str, str]]]):
        """Generate data analysis report"""
        logger.info("Generating data analysis report...")
        
        analysis = {
            "dataset_info": {
                "name": "V4.1 CoT Dataset",
                "description": "Chain-of-Thought training data from V4.1 dataset",
                "total_samples": sum(len(data) for data in datasets.values()),
                "splits": {name: len(data) for name, data in datasets.items()}
            },
            "sample_analysis": {}
        }
        
        # Analyze sample lengths
        for split_name, data in datasets.items():
            instruction_lengths = [len(item['instruction']) for item in data]
            input_lengths = [len(item['input']) for item in data]
            output_lengths = [len(item['output']) for item in data]
            
            analysis["sample_analysis"][split_name] = {
                "instruction_length": {
                    "mean": sum(instruction_lengths) / len(instruction_lengths),
                    "min": min(instruction_lengths),
                    "max": max(instruction_lengths)
                },
                "input_length": {
                    "mean": sum(input_lengths) / len(input_lengths),
                    "min": min(input_lengths),
                    "max": max(input_lengths)
                },
                "output_length": {
                    "mean": sum(output_lengths) / len(output_lengths),
                    "min": min(output_lengths),
                    "max": max(output_lengths)
                }
            }
        
        # Save analysis
        analysis_file = self.output_dir / "data_analysis.json"
        with open(analysis_file, 'w', encoding='utf-8') as f:
            json.dump(analysis, f, ensure_ascii=False, indent=2)
        
        logger.info(f"Data analysis saved to: {analysis_file}")
        
        # Print summary
        print("\n" + "="*60)
        print("V4.1 Dataset Preparation Summary")
        print("="*60)
        print(f"Total samples: {analysis['dataset_info']['total_samples']}")
        for split_name, count in analysis['dataset_info']['splits'].items():
            print(f"{split_name.capitalize()}: {count} samples")
        
        print("\nSample length analysis:")
        for split_name, stats in analysis['sample_analysis'].items():
            print(f"\n{split_name.capitalize()}:")
            print(f"  Instruction: {stats['instruction_length']['mean']:.1f} chars (avg)")
            print(f"  Input: {stats['input_length']['mean']:.1f} chars (avg)")
            print(f"  Output: {stats['output_length']['mean']:.1f} chars (avg)")
        
        print("="*60)
    
    def run(self):
        """Run the complete preparation pipeline"""
        logger.info("Starting V4.1 dataset preparation pipeline...")
        
        try:
            # Step 1: Prepare training data
            datasets = self.prepare_training_data()
            
            # Step 2: Save datasets
            self.save_datasets(datasets)
            
            # Step 3: Generate analysis
            self.generate_data_analysis(datasets)
            
            logger.info("V4.1 dataset preparation completed successfully!")
            return True
            
        except Exception as e:
            logger.error(f"Dataset preparation failed: {e}")
            return False

def main():
    """Main function"""
    import argparse
    
    parser = argparse.ArgumentParser(description="V4.1 Dataset Preparation")
    parser.add_argument("--data-dir", default="../V4.1", help="Input data directory")
    parser.add_argument("--output-dir", default="data/v41_processed", help="Output directory")
    parser.add_argument("--max-train-samples", type=int, default=300, help="Maximum number of training samples")
    
    args = parser.parse_args()
    
    # Create preparer and run
    preparer = V41DatasetPreparer(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        max_train_samples=args.max_train_samples
    )
    
    success = preparer.run()
    
    if success:
        print("\n🎉 V4.1 dataset preparation completed!")
        print(f"Processed data saved to: {args.output_dir}")
    else:
        print("\n❌ V4.1 dataset preparation failed!")
        sys.exit(1)

if __name__ == "__main__":
    main() 