#!/usr/bin/env python3
"""
Training Monitor Script for LoRA Training
Monitors GPU usage, training progress, and logs
"""

import os
import sys
import time
import json
import logging
from pathlib import Path
from datetime import datetime
import subprocess
import psutil
import GPUtil

class TrainingMonitor:
    """Monitor training progress and system resources"""
    
    def __init__(self, log_dir: str = "logs", checkpoints_dir: str = "models/checkpoints"):
        self.log_dir = Path(log_dir)
        self.checkpoints_dir = Path(checkpoints_dir)
        self.log_file = self.log_dir / "lora_training.log"
        
        # Setup logging
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)
        
        # Monitoring state
        self.start_time = None
        self.last_checkpoint_time = None
        self.last_log_size = 0
        
    def start_monitoring(self):
        """Start the monitoring process"""
        self.start_time = datetime.now()
        self.logger.info("🚀 Training monitoring started")
        self.logger.info(f"Start time: {self.start_time.strftime('%Y-%m-%d %H:%M:%S')}")
        self.logger.info(f"Log file: {self.log_file}")
        self.logger.info(f"Checkpoints dir: {self.checkpoints_dir}")
        
        try:
            while True:
                self.monitor_iteration()
                time.sleep(30)  # Check every 30 seconds
                
        except KeyboardInterrupt:
            self.logger.info("Monitoring stopped by user")
        except Exception as e:
            self.logger.error(f"Monitoring error: {e}")
    
    def monitor_iteration(self):
        """Perform one monitoring iteration"""
        current_time = datetime.now()
        
        # System resources
        self.check_system_resources()
        
        # Training progress
        self.check_training_progress()
        
        # Checkpoint status
        self.check_checkpoints()
        
        # Log analysis
        self.analyze_logs()
        
        print("-" * 80)
    
    def check_system_resources(self):
        """Check system resource usage"""
        print(f"\n🖥️  System Resources - {datetime.now().strftime('%H:%M:%S')}")
        
        # CPU usage
        cpu_percent = psutil.cpu_percent(interval=1)
        print(f"CPU Usage: {cpu_percent:.1f}%")
        
        # Memory usage
        memory = psutil.virtual_memory()
        print(f"RAM Usage: {memory.percent:.1f}% ({memory.used/1024**3:.1f}GB / {memory.total/1024**3:.1f}GB)")
        
        # GPU usage
        try:
            gpus = GPUtil.getGPUs()
            for i, gpu in enumerate(gpus):
                print(f"GPU {i}: {gpu.name}")
                print(f"  Memory: {gpu.memoryUtil*100:.1f}% ({gpu.memoryUsed:.0f}MB / {gpu.memoryTotal:.0f}MB)")
                print(f"  Load: {gpu.load*100:.1f}%")
                print(f"  Temperature: {gpu.temperature:.1f}°C")
        except Exception as e:
            print(f"GPU monitoring error: {e}")
    
    def check_training_progress(self):
        """Check training progress from logs"""
        print(f"\n📊 Training Progress - {datetime.now().strftime('%H:%M:%S')}")
        
        if not self.log_file.exists():
            print("Training log file not found")
            return
        
        try:
            # Read recent log entries
            with open(self.log_file, 'r', encoding='utf-8') as f:
                lines = f.readlines()
            
            # Find recent training metrics
            recent_metrics = []
            for line in lines[-100:]:  # Last 100 lines
                if "eval_loss" in line or "train_loss" in line:
                    recent_metrics.append(line.strip())
            
            if recent_metrics:
                print("Recent metrics:")
                for metric in recent_metrics[-5:]:  # Last 5 metrics
                    print(f"  {metric}")
            else:
                print("No recent training metrics found")
                
            # Check if training is active
            if lines:
                last_line = lines[-1].strip()
                if "Training completed" in last_line:
                    print("🎉 Training completed!")
                elif "Training failed" in last_line:
                    print("❌ Training failed!")
                elif "epoch" in last_line.lower() or "step" in last_line.lower():
                    print(f"Training active - Last log: {last_line}")
                    
        except Exception as e:
            print(f"Error reading training log: {e}")
    
    def check_checkpoints(self):
        """Check checkpoint status"""
        print(f"\n💾 Checkpoints - {datetime.now().strftime('%H:%M:%S')}")
        
        if not self.checkpoints_dir.exists():
            print("Checkpoints directory not found")
            return
        
        try:
            # List checkpoint files
            checkpoint_files = list(self.checkpoints_dir.glob("checkpoint-*"))
            
            if checkpoint_files:
                print(f"Found {len(checkpoint_files)} checkpoints:")
                for checkpoint in sorted(checkpoint_files, key=lambda x: x.stat().st_mtime, reverse=True):
                    # Get file size and modification time
                    stat = checkpoint.stat()
                    size_mb = stat.st_size / (1024 * 1024)
                    mod_time = datetime.fromtimestamp(stat.st_mtime)
                    
                    print(f"  {checkpoint.name}: {size_mb:.1f}MB, {mod_time.strftime('%H:%M:%S')}")
                    
                    # Check if this is a new checkpoint
                    if self.last_checkpoint_time is None or stat.st_mtime > self.last_checkpoint_time:
                        self.last_checkpoint_time = stat.st_mtime
                        print(f"    ✨ New checkpoint detected!")
            else:
                print("No checkpoints found yet")
                
        except Exception as e:
            print(f"Error checking checkpoints: {e}")
    
    def analyze_logs(self):
        """Analyze training logs for insights"""
        print(f"\n📈 Log Analysis - {datetime.now().strftime('%H:%M:%S')}")
        
        if not self.log_file.exists():
            return
        
        try:
            current_size = self.log_file.stat().st_size
            
            # Check if log file has grown
            if current_size > self.last_log_size:
                growth = current_size - self.last_log_size
                print(f"Log file growth: +{growth} bytes")
                self.last_log_size = current_size
                
                # Read new content
                with open(self.log_file, 'r', encoding='utf-8') as f:
                    f.seek(max(0, current_size - 1000))  # Last 1KB
                    new_content = f.read()
                
                # Look for important events
                if "error" in new_content.lower():
                    print("⚠️  Errors detected in recent logs")
                if "warning" in new_content.lower():
                    print("⚠️  Warnings detected in recent logs")
                if "epoch" in new_content.lower():
                    print("🔄 Epoch progress detected")
                if "saving" in new_content.lower():
                    print("💾 Model saving detected")
                    
        except Exception as e:
            print(f"Error analyzing logs: {e}")
    
    def get_training_summary(self):
        """Get a summary of the training session"""
        if self.start_time is None:
            return "Monitoring not started"
        
        current_time = datetime.now()
        duration = current_time - self.start_time
        
        summary = {
            "start_time": self.start_time.strftime('%Y-%m-%d %H:%M:%S'),
            "current_time": current_time.strftime('%Y-%m-%d %H:%M:%S'),
            "duration": str(duration),
            "log_file": str(self.log_file),
            "checkpoints_dir": str(self.checkpoints_dir)
        }
        
        return summary

def main():
    """Main function"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Training Monitor")
    parser.add_argument("--log-dir", default="logs", help="Log directory")
    parser.add_argument("--checkpoints-dir", default="models/checkpoints", help="Checkpoints directory")
    
    args = parser.parse_args()
    
    # Create monitor
    monitor = TrainingMonitor(
        log_dir=args.log_dir,
        checkpoints_dir=args.checkpoints_dir
    )
    
    print("🔍 LoRA Training Monitor")
    print("=" * 50)
    print(f"Log directory: {args.log_dir}")
    print(f"Checkpoints directory: {args.checkpoints_dir}")
    print("Press Ctrl+C to stop monitoring")
    print("=" * 50)
    
    # Start monitoring
    monitor.start_monitoring()

if __name__ == "__main__":
    main() 