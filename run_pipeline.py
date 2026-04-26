"""
Run Pipeline: Master script to execute the full drowsiness detection pipeline.
Usage: python run_pipeline.py [extract|train|evaluate|dashboard|all]
"""
import sys
import os
import argparse

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def run_extract():
    """Step 1: Extract frames from videos."""
    print("\n" + "=" * 60)
    print("  STEP 1: Frame Extraction")
    print("=" * 60)
    from src.data_extractor import extract_all_frames
    stats = extract_all_frames()
    return stats is not None


def run_train():
    """Step 2: Train the CNN model."""
    print("\n" + "=" * 60)
    print("  STEP 2: Model Training")
    print("=" * 60)
    from src.train import train
    result = train()
    return result is not None


def run_evaluate():
    """Step 3: Evaluate and generate reports."""
    print("\n" + "=" * 60)
    print("  STEP 3: Model Evaluation")
    print("=" * 60)
    from src.evaluate import evaluate
    report = evaluate()
    return report is not None


def run_dashboard():
    """Step 4: Launch the web dashboard."""
    print("\n" + "=" * 60)
    print("  STEP 4: Launching Dashboard")
    print("=" * 60)
    from app import app
    print("\n  🌐 Open http://localhost:5000 in your browser")
    print("  Press Ctrl+C to stop\n")
    app.run(debug=False, host="0.0.0.0", port=5000, threaded=True)


def main():
    parser = argparse.ArgumentParser(
        description="Driver Drowsiness Detection System — Pipeline Runner"
    )
    parser.add_argument(
        "step",
        nargs="?",
        default="all",
        choices=["extract", "train", "evaluate", "dashboard", "all"],
        help="Which pipeline step to run (default: all)"
    )
    args = parser.parse_args()

    print("╔══════════════════════════════════════════════════════════╗")
    print("║     🛡️  DrowsiGuard AI — Driver Drowsiness Detection    ║")
    print("║     Sunglasses-Robust Multi-Modal Detection System      ║")
    print("╚══════════════════════════════════════════════════════════╝")

    if args.step == "extract":
        run_extract()
    elif args.step == "train":
        run_train()
    elif args.step == "evaluate":
        run_evaluate()
    elif args.step == "dashboard":
        run_dashboard()
    elif args.step == "all":
        print("\n  Running full pipeline: Extract → Train → Evaluate → Dashboard\n")

        # Step 1: Extract
        if not run_extract():
            print("\n[ERROR] Frame extraction failed. Aborting.")
            return

        # Step 2: Train
        if not run_train():
            print("\n[ERROR] Training failed. Aborting.")
            return

        # Step 3: Evaluate
        if not run_evaluate():
            print("\n[WARNING] Evaluation had issues, but continuing...")

        # Step 4: Dashboard
        print("\n  ✅ Pipeline complete! Launching dashboard...")
        run_dashboard()


if __name__ == "__main__":
    main()
