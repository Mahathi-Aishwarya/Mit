"""
TreeSight - Full Pipeline Runner
Run this to execute everything from data download to dashboard.
"""
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.download import download_all
from src.preprocess import preprocess_all
from src.ndvi import compute_ndvi
from src.lst import compute_lst
from src.segmentation import run_segmentation, run_ndvi_segmentation
from src.socioeconomic import aggregate_all
from src.scoring import compute_scores
from src.optimizer import optimize_knapsack


def main():
    print("=" * 70)
    print("  TREESIGHT - Urban Tree Equity Auditor Pipeline")
    print("  Target: Pune, Maharashtra, India")
    print("=" * 70)

    # Step 1: Download data
    print("\n\n>>> STEP 1: DATA DOWNLOAD <<<")
    results = download_all()

    missing = [k for k, v in results.items() if v is None]
    if "sentinel2" in missing:
        print("\nFATAL: Sentinel-2 data is required. Cannot continue.")
        print("Follow the manual download instructions above.")
        return False

    # Step 2: Preprocess
    print("\n\n>>> STEP 2: PREPROCESSING <<<")
    preprocess_all()

    # Step 3: NDVI
    print("\n\n>>> STEP 3: NDVI COMPUTATION <<<")
    compute_ndvi()

    # Step 4: LST
    print("\n\n>>> STEP 4: LST COMPUTATION <<<")
    compute_lst()

    # Step 5: Segmentation
    print("\n\n>>> STEP 5: LAND COVER SEGMENTATION <<<")
    try:
        run_segmentation()
    except Exception as e:
        print(f"DeepLabV3+ failed: {e}")
        print("Using NDVI-based segmentation as fallback...")
        run_ndvi_segmentation()

    # Step 6: Data fusion
    print("\n\n>>> STEP 6: DATA FUSION <<<")
    zones = aggregate_all()

    # Step 7: Scoring
    print("\n\n>>> STEP 7: IMPACT SCORING <<<")
    scored = compute_scores(zones)

    # Step 8: Optimization
    print("\n\n>>> STEP 8: BUDGET OPTIMIZATION <<<")
    optimize_knapsack(scored)

    print("\n" + "=" * 70)
    print("  PIPELINE COMPLETE!")
    print("  Run dashboard: streamlit run dashboard/app.py")
    print("=" * 70)

    return True


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
