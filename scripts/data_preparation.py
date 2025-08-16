#!/usr/bin/env python3
"""
Break数据集预处理脚本
将Break数据集转换为CoT LoRA训练格式
"""

import os
import json
import pandas as pd
import random
from pathlib import Path
from typing import List, Dict, Any

class BreakDataProcessor:
    def __init__(self, data_dir: str = "data/raw"):
        self.data_dir = Path(data_dir)
        self.output_dir = Path("data/processed")
        self.output_dir.mkdir(exist_ok=True)
        
        # Data collection configuration
        self.data_collection_config = {
            "target_samples": 1000,  # Target sample count
            "quality_threshold": 0.8,  # Quality threshold
            "difficulty_levels": ["easy", "medium", "hard"],
            "task_types": ["single_choice", "multiple_choice", "report"]
        }
    
    def load_break_data(self) -> Dict[str, pd.DataFrame]:
        """Load Break dataset"""
        print("Loading Break dataset...")
        
        data_files = {
            "train": self.data_dir / "train.csv",
            "dev": self.data_dir / "dev.csv", 
            "test": self.data_dir / "test.csv"
        }
        
        datasets = {}
        for split, file_path in data_files.items():
            if file_path.exists():
                df = pd.read_csv(file_path)
                datasets[split] = df
                print(f"  ✓ Loaded {split} set: {len(df)} samples")
            else:
                print(f"  ✗ File not found: {file_path}")
        
        return datasets
    
    def analyze_data_quality(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Analyze data quality"""
        print("Analyzing data quality...")
        
        # Basic statistics
        total_samples = len(df)
        valid_samples = df.dropna().shape[0]
        
        # Check required fields
        required_fields = ['question_text', 'decomposition', 'operators']
        missing_fields = [field for field in required_fields if field not in df.columns]
        
        # Analyze decomposition step counts
        step_counts = df['decomposition'].str.count(';') + 1
        avg_steps = step_counts.mean()
        
        # Analyze operator distribution
        operator_counts = {}
        for operators_str in df['operators'].dropna():
            try:
                operators = eval(operators_str)
                for op in operators:
                    operator_counts[op] = operator_counts.get(op, 0) + 1
            except:
                continue
        
        quality_report = {
            "total_samples": total_samples,
            "valid_samples": valid_samples,
            "completeness_rate": valid_samples / total_samples,
            "missing_fields": missing_fields,
            "avg_steps": avg_steps,
            "operator_distribution": operator_counts,
            "step_count_distribution": step_counts.value_counts().to_dict()
        }
        
        print(f"  ✓ Total samples: {total_samples}")
        print(f"  ✓ Valid samples: {valid_samples}")
        print(f"  ✓ Completeness: {quality_report['completeness_rate']:.2%}")
        print(f"  ✓ Average steps: {avg_steps:.1f}")
        
        return quality_report
    
    def filter_high_quality_data(self, df: pd.DataFrame, min_steps: int = 2, max_steps: int = 8) -> pd.DataFrame:
        """Filter high quality data"""
        print("Filtering high quality data...")
        
        # Remove null values
        df_clean = df.dropna(subset=['question_text', 'decomposition', 'operators'])
        
        # Filter data with appropriate step counts
        step_counts = df_clean['decomposition'].str.count(';') + 1
        df_filtered = df_clean[
            (step_counts >= min_steps) & 
            (step_counts <= max_steps)
        ]
        
        # Filter meaningful decompositions
        df_filtered = df_filtered[
            df_filtered['decomposition'].str.len() > 10
        ]
        
        print(f"  ✓ Original data: {len(df)} samples")
        print(f"  ✓ After cleaning: {len(df_clean)} samples")
        print(f"  ✓ After filtering: {len(df_filtered)} samples")
        
        return df_filtered
    
    def convert_to_cot_format(self, df: pd.DataFrame) -> List[Dict[str, str]]:
        """Convert to CoT training format"""
        print("Converting to CoT training format...")
        
        cot_samples = []
        
        for _, row in df.iterrows():
            try:
                # Parse operators
                operators = eval(row['operators']) if isinstance(row['operators'], str) else []
                
                # Build CoT output
                cot_output = self._format_decomposition_as_cot(
                    row['decomposition'], 
                    operators,
                    row['question_text']
                )
                
                # Create training sample
                sample = {
                    "instruction": "Break down the following complex question into step-by-step subtasks:",
                    "input": row['question_text'],
                    "output": cot_output,
                    "metadata": {
                        "question_id": row['question_id'],
                        "operators": operators,
                        "step_count": row['decomposition'].count(';') + 1,
                        "source": "break_dataset"
                    }
                }
                
                cot_samples.append(sample)
                
            except Exception as e:
                print(f"  Warning: Error processing sample {row['question_id']}: {e}")
                continue
        
        print(f"  ✓ Successfully converted: {len(cot_samples)} samples")
        return cot_samples
    
    def _format_decomposition_as_cot(self, decomposition: str, operators: List[str], question: str) -> str:
        """Format decomposition as CoT reasoning steps"""
        steps = decomposition.split(';')
        
        cot_steps = []
        cot_steps.append("I need to break down this complex query into the following steps:\n")
        
        for i, step in enumerate(steps, 1):
            step = step.strip()
            if not step:
                continue
                
            # Get corresponding operator
            op = operators[i-1] if i-1 < len(operators) else "unknown"
            
            # Format step
            formatted_step = f"{i}. **{step}**\n"
            formatted_step += f"   - Operation type: {op}\n"
            formatted_step += f"   - Goal: Execute {step} operation\n"
            
            cot_steps.append(formatted_step)
        
        return "\n".join(cot_steps)
    
    def split_data(self, cot_samples: List[Dict], train_ratio: float = 0.8, 
                   val_ratio: float = 0.1, test_ratio: float = 0.1, 
                   random_seed: int = 42) -> Dict[str, List[Dict]]:
        """Split dataset"""
        print("Splitting dataset...")
        
        random.seed(random_seed)
        random.shuffle(cot_samples)
        
        total_samples = len(cot_samples)
        train_end = int(total_samples * train_ratio)
        val_end = train_end + int(total_samples * val_ratio)
        
        splits = {
            "train": cot_samples[:train_end],
            "val": cot_samples[train_end:val_end],
            "test": cot_samples[val_end:]
        }
        
        print(f"  ✓ Training set: {len(splits['train'])} samples")
        print(f"  ✓ Validation set: {len(splits['val'])} samples")
        print(f"  ✓ Test set: {len(splits['test'])} samples")
        
        return splits
    
    def save_processed_data(self, splits: Dict[str, List[Dict]]):
        """Save processed data"""
        print("Saving processed data...")
        
        for split_name, data in splits.items():
            output_file = self.output_dir / f"{split_name}_data.json"
            
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            
            print(f"  ✓ Saved {split_name} set: {output_file}")
    
    def create_sample_analysis(self, splits: Dict[str, List[Dict]]):
        """Create sample analysis report"""
        print("Creating sample analysis report...")
        
        analysis = {}
        
        for split_name, data in splits.items():
            split_analysis = {
                "sample_count": len(data),
                "avg_input_length": sum(len(sample['input']) for sample in data) / len(data),
                "avg_output_length": sum(len(sample['output']) for sample in data) / len(data),
                "operator_distribution": {},
                "step_count_distribution": {}
            }
            
            # Count operator distribution
            for sample in data:
                operators = sample['metadata']['operators']
                for op in operators:
                    split_analysis['operator_distribution'][op] = \
                        split_analysis['operator_distribution'].get(op, 0) + 1
                
                step_count = sample['metadata']['step_count']
                split_analysis['step_count_distribution'][step_count] = \
                    split_analysis['step_count_distribution'].get(step_count, 0) + 1
            
            analysis[split_name] = split_analysis
        
        # Save analysis report
        analysis_file = self.output_dir / "data_analysis.json"
        with open(analysis_file, 'w', encoding='utf-8') as f:
            json.dump(analysis, f, ensure_ascii=False, indent=2)
        
        print(f"  ✓ Saved analysis report: {analysis_file}")
        return analysis
    
    def process(self):
        """Main processing pipeline"""
        print("=" * 60)
        print("Break Dataset Preprocessing Started")
        print("=" * 60)
        
        # 1. Load data
        datasets = self.load_break_data()
        if not datasets:
            print("Error: Cannot load dataset")
            return
        
        # 2. Analyze training set quality
        train_df = datasets['train']
        quality_report = self.analyze_data_quality(train_df)
        
        # 3. Filter high quality data
        filtered_df = self.filter_high_quality_data(train_df)
        
        # 4. Convert to CoT format
        cot_samples = self.convert_to_cot_format(filtered_df)
        
        # 5. Split dataset
        splits = self.split_data(cot_samples)
        
        # 6. Save data
        self.save_processed_data(splits)
        
        # 7. Create analysis report
        analysis = self.create_sample_analysis(splits)
        
        print("\n" + "=" * 60)
        print("Data Preprocessing Completed!")
        print("=" * 60)
        print(f"✓ Total processed samples: {len(cot_samples)}")
        print(f"✓ Training set: {len(splits['train'])} samples")
        print(f"✓ Validation set: {len(splits['val'])} samples")
        print(f"✓ Test set: {len(splits['test'])} samples")
        print(f"✓ Output directory: {self.output_dir}")

def main():
    """主函数"""
    processor = BreakDataProcessor()
    processor.process()

if __name__ == "__main__":
    main() 