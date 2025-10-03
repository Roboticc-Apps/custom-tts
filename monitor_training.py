#!/usr/bin/env python3
"""
Simple Training Monitor for VITS
Shows real-time training progress, losses, and metrics
"""
import os
import glob
import time
import re

def find_latest_log():
    """Find the most recent trainer log file"""
    log_pattern = "recipes/ljspeech/vits_single_speaker_optimized/vits_ljspeech_single_speaker_optimized-*/trainer_0_log.txt"
    logs = glob.glob(log_pattern)
    if not logs:
        return None
    return max(logs, key=os.path.getmtime)

def extract_metrics(line):
    """Extract training metrics from log line"""
    metrics = {}

    # Match step number
    step_match = re.search(r'step:(\d+)', line)
    if step_match:
        metrics['step'] = int(step_match.group(1))

    # Match various losses
    patterns = {
        'loss': r'loss:([\d.]+)',
        'gen_loss': r'gen_loss:([\d.]+)',
        'disc_loss': r'disc_loss:([\d.]+)',
        'mel_loss': r'mel_loss:([\d.]+)',
        'dur_loss': r'dur_loss:([\d.]+)',
        'kl_loss': r'kl_loss:([\d.]+)',
    }

    for name, pattern in patterns.items():
        match = re.search(pattern, line)
        if match:
            metrics[name] = float(match.group(1))

    return metrics if metrics else None

def tail_file(filepath, num_lines=30):
    """Get last N lines from file"""
    try:
        with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
            return f.readlines()[-num_lines:]
    except:
        return []

def main():
    print("=" * 80)
    print("VITS Training Monitor")
    print("=" * 80)
    print("\nSearching for training logs...\n")

    log_file = find_latest_log()

    if not log_file:
        print("❌ No training logs found!")
        print("\nMake sure training is running in:")
        print("recipes/ljspeech/vits_single_speaker_optimized/")
        return

    print(f"✓ Found log: {os.path.basename(os.path.dirname(log_file))}")
    print(f"✓ Monitoring: {log_file}\n")
    print("=" * 80)

    last_metrics = None
    lines_seen = set()

    try:
        while True:
            lines = tail_file(log_file, 50)

            for line in lines:
                line_key = hash(line)
                if line_key in lines_seen:
                    continue
                lines_seen.add(line_key)

                # Print interesting lines
                if any(keyword in line.lower() for keyword in ['epoch', 'step:', 'loss', 'eval']):
                    metrics = extract_metrics(line)
                    if metrics and 'step' in metrics:
                        last_metrics = metrics
                        print(f"\n📊 Step {metrics['step']:,}")
                        if 'loss' in metrics:
                            print(f"   Total Loss:  {metrics['loss']:.4f}")
                        if 'gen_loss' in metrics:
                            print(f"   Gen Loss:    {metrics['gen_loss']:.4f}")
                        if 'disc_loss' in metrics:
                            print(f"   Disc Loss:   {metrics['disc_loss']:.4f}")
                        if 'mel_loss' in metrics:
                            print(f"   Mel Loss:    {metrics['mel_loss']:.4f}")
                        if 'dur_loss' in metrics:
                            print(f"   Dur Loss:    {metrics['dur_loss']:.4f}")
                        if 'kl_loss' in metrics:
                            print(f"   KL Loss:     {metrics['kl_loss']:.4f}")
                    elif 'epoch' in line.lower():
                        print(f"\n🎯 {line.strip()}")

            # Keep only recent lines
            if len(lines_seen) > 1000:
                lines_seen.clear()

            time.sleep(5)  # Check every 5 seconds

    except KeyboardInterrupt:
        print("\n\n" + "=" * 80)
        print("Monitoring stopped")
        if last_metrics:
            print(f"\nLast recorded step: {last_metrics.get('step', 'Unknown')}")
        print("=" * 80)

if __name__ == "__main__":
    main()
