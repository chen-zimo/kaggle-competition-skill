#!/usr/bin/env python3
"""Workspace convenience entry; skill remains self-contained when copied."""
import runpy
import sys
from pathlib import Path
scripts = Path(__file__).resolve().parents[1] / 'skills/kaggle-competition/scripts'
sys.path.insert(0,str(scripts))
runpy.run_path(str(scripts / 'kaggle.py'),run_name='__main__')
