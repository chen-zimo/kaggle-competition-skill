#!/usr/bin/env python3
import runpy
import sys
from pathlib import Path
sys.argv.insert(1,'init')
runpy.run_path(str(Path(__file__).with_name('kaggle_workflow.py')),run_name='__main__')
