#!/usr/bin/env python
"""Entry point: python run_pipeline.py [--quick] [--stages unit1,unit2,...] [--replicate N]"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from lastmile.pipeline import main  # noqa: E402

if __name__ == "__main__":
    main()
