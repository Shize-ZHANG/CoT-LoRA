# Break Dataset Preprocessing Results

## Overview
This document summarizes the preprocessing of the Break dataset for CoT LoRA training.

## Dataset Information
- **Source**: [Break Dataset](https://github.com/allenai/Break) - A Question Understanding Benchmark
- **Original Size**: 60,150 samples (44,321 train + 7,760 dev + 8,069 test)
- **Processed Size**: 41,343 high-quality samples

## Data Format
Each sample contains:
```json
{
  "instruction": "Break down the following complex question into step-by-step subtasks:",
  "input": "Original question text",
  "output": "Step-by-step decomposition in CoT format",
  "metadata": {
    "question_id": "Original question ID",
    "operators": ["list", "of", "operators"],
    "step_count": "Number of decomposition steps",
    "source": "break_dataset"
  }
}
```

## Data Splits
- **Training Set**: 33,074 samples (80%)
- **Validation Set**: 4,134 samples (10%)
- **Test Set**: 4,135 samples (10%)

## Quality Metrics
- **Completeness**: 100% (all required fields present)
- **Average Steps**: 4.8 steps per question
- **Step Distribution**: 2-8 steps per question
- **Input Length**: ~60 characters average
- **Output Length**: ~566 characters average

## Operator Distribution
Most common operators:
1. **select**: 50,482 occurrences
2. **filter**: 35,232 occurrences  
3. **project**: 43,890 occurrences
4. **aggregate**: 17,331 occurrences
5. **boolean**: 11,236 occurrences

## Step Count Distribution
- **2 steps**: 4,335 samples
- **3 steps**: 10,251 samples
- **4 steps**: 9,565 samples
- **5 steps**: 7,775 samples
- **6 steps**: 4,618 samples
- **7 steps**: 3,007 samples
- **8 steps**: 1,612 samples

## Data Quality Features
- All samples have meaningful decompositions (>10 characters)
- Step counts are balanced (2-8 steps)
- Rich variety of question types and complexity levels
- Consistent formatting for CoT training

## Usage
These processed datasets are ready for:
- LoRA fine-tuning of language models
- Chain-of-Thought reasoning training
- Question decomposition tasks
- Multi-step reasoning evaluation

## Files
- `train_data.json`: Training dataset
- `val_data.json`: Validation dataset  
- `test_data.json`: Test dataset
- `data_analysis.json`: Detailed analysis report
- `README.md`: This documentation

## Next Steps
The processed data is ready for the LoRA training phase. 