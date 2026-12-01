"""refig.py - regenerate all figures from the cached blackboard (no retraining)."""
import os, sys, pickle
sys.path.insert(0, os.path.dirname(__file__))
from config import OUTPUT_DIR
from agents.base import Blackboard
import visualize

with open(os.path.join(OUTPUT_DIR, "_blackboard.pkl"), "rb") as f:
    bb = Blackboard(pickle.load(f))
visualize.generate_all(bb)
print("figures regenerated from cache.")
