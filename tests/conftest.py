import os
import sys

# The application resolves modules and data files (ICL datasets, the corporate
# ontology) relative to the repository root, so anchor both there.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
