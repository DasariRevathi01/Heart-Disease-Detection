import sys
import os

# 👇 VERY IMPORTANT (fix path issue)
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from evaluate import evaluate

if __name__ == "__main__":
    print("Starting Project...")
    evaluate()