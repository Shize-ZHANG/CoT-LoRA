#!/usr/bin/env python3
"""
环境验证脚本
检查CoT LoRA训练环境是否正确配置
"""

import os
import sys
import torch
import psutil
import json
from pathlib import Path

def check_python_version():
    """Check Python version"""
    version = sys.version_info
    print(f"✓ Python Version: {version.major}.{version.minor}.{version.micro}")
    
    if version.major == 3 and version.minor >= 11:
        print("  ✓ Python version meets requirements (>=3.11)")
        return True
    else:
        print("  ✗ Python version does not meet requirements (need >=3.11)")
        return False

def check_gpu():
    """Check GPU configuration"""
    if not torch.cuda.is_available():
        print("✗ CUDA not available")
        return False
    
    gpu_count = torch.cuda.device_count()
    print(f"✓ Detected {gpu_count} GPU(s)")
    
    for i in range(gpu_count):
        gpu_name = torch.cuda.get_device_name(i)
        gpu_memory = torch.cuda.get_device_properties(i).total_memory / 1024**3
        print(f"  GPU {i}: {gpu_name} ({gpu_memory:.1f}GB)")
    
    # Check for RTX 4090
    current_gpu = torch.cuda.get_device_name(0)
    if "RTX 4090" in current_gpu:
        print("  ✓ RTX 4090 detected, meets hardware requirements")
        return True
    else:
        print("  ⚠ RTX 4090 not detected, but other GPUs may be available")
        return True

def check_memory():
    """Check system memory"""
    memory = psutil.virtual_memory()
    total_gb = memory.total / 1024**3
    available_gb = memory.available / 1024**3
    
    print(f"✓ System Memory: {total_gb:.1f}GB total, {available_gb:.1f}GB available")
    
    if total_gb >= 32:
        print("  ✓ Memory meets requirements (>=32GB)")
        return True
    else:
        print("  ⚠ Memory may be insufficient (recommend >=32GB)")
        return False

def check_storage():
    """Check storage space"""
    current_path = Path.cwd()
    try:
        statvfs = os.statvfs(current_path)
        free_gb = (statvfs.f_frsize * statvfs.f_bavail) / 1024**3
        print(f"✓ Current directory free space: {free_gb:.1f}GB")
        
        if free_gb >= 100:
            print("  ✓ Storage space meets requirements (>=100GB)")
            return True
        else:
            print("  ⚠ Storage space may be insufficient (recommend >=100GB)")
            return False
    except:
        print("  ⚠ Cannot check storage space")
        return False

def check_dependencies():
    """Check dependencies"""
    required_packages = [
        "torch", "transformers", "peft", "accelerate", 
        "datasets", "bitsandbytes", "sentencepiece"
    ]
    
    print("✓ Checking dependencies:")
    all_available = True
    
    for package in required_packages:
        try:
            __import__(package)
            print(f"  ✓ {package}")
        except ImportError:
            print(f"  ✗ {package} - not installed")
            all_available = False
    
    return all_available

def check_directory_structure():
    """Check directory structure"""
    required_dirs = [
        "data/raw", "data/processed", "data/validation",
        "models/base", "models/lora_weights", "models/checkpoints",
        "scripts", "configs", "logs"
    ]
    
    print("✓ Checking directory structure:")
    all_exist = True
    
    for dir_path in required_dirs:
        if os.path.exists(dir_path):
            print(f"  ✓ {dir_path}")
        else:
            print(f"  ✗ {dir_path} - not found")
            all_exist = False
    
    return all_exist

def check_config_files():
    """Check configuration files"""
    config_files = [
        "configs/lora_config.yaml",
        "configs/training_config.yaml"
    ]
    
    print("✓ Checking configuration files:")
    all_exist = True
    
    
    for config_file in config_files:
        if os.path.exists(config_file):
            print(f"  ✓ {config_file}")
        else:
            print(f"  ✗ {config_file} - not found")
            all_exist = False
    
    return all_exist

def main():
    """Main function"""
    print("=" * 60)
    print("CoT LoRA Training Environment Verification")
    print("=" * 60)
    
    checks = []
    
    # Execute all checks
    checks.append(("Python Version", check_python_version()))
    checks.append(("GPU Configuration", check_gpu()))
    checks.append(("System Memory", check_memory()))
    checks.append(("Storage Space", check_storage()))
    checks.append(("Dependencies", check_dependencies()))
    checks.append(("Directory Structure", check_directory_structure()))
    checks.append(("Configuration Files", check_config_files()))
    
    # Summary
    print("\n" + "=" * 60)
    print("Check Results Summary:")
    print("=" * 60)
    
    passed = 0
    total = len(checks)
    
    for check_name, result in checks:
        status = "✓ PASS" if result else "✗ FAIL"
        print(f"{check_name}: {status}")
        if result:
            passed += 1
    
    print(f"\nOverall Result: {passed}/{total} checks passed")
    
    if passed == total:
        print("🎉 Environment configuration completed! Ready for next step: Data Preparation")
        return True
    else:
        print("⚠ Environment configuration incomplete, please resolve issues before continuing")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1) 