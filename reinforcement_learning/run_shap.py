#!/usr/bin/env python3
"""
SHAP Analysis Launcher
======================

Top-level launcher for SHAP analysis. Run from the `reinforcement_learning` directory.

Quick Commands:
    python run_shap.py                     # Standard PPO analysis (1000 samples, 200 background)
    python run_shap.py --compare           # Compare all available algorithms (PPO, A2C, SAC, BDQ)
    python run_shap.py --algorithm a2c     # Analyze A2C
    python run_shap.py --algorithm sac     # Analyze SAC
    python run_shap.py --algorithm bdq     # Analyze BDQ (Branching Dueling Q-Network)
    python run_shap.py --fast              # Quick analysis (500 samples, 100 background)
    python run_shap.py --detailed         # Detailed analysis (5000 samples, 500 background)
"""

import os
import sys

def main():
    """Launch SHAP analysis"""
    
    # Check if we're in the right directory
    shap_analysis_path = os.path.join('shap_analysis', 'unified_shap_analysis.py')
    if not os.path.exists(shap_analysis_path):
        print("❌ Error: Must run from reinforcement_learning directory")
        print("   This script should be run from the directory containing shap_analysis/")
        return 1
    
    # Import and run directly (no subprocess needed)
    sys.path.insert(0, 'shap_analysis')
    try:
        from unified_shap_analysis import main as shap_main
        print("🧠 Launching SHAP Analysis...")
        print(f"📁 Working directory: {os.getcwd()}")
        print()
        return 0 if shap_main() else 1
    except ImportError as e:
        print(f"❌ Error importing unified_shap_analysis: {e}")
        return 1
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return 1

if __name__ == "__main__":
    sys.exit(main()) 