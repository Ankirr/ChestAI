# Notebook Setup Instructions

## If you get "sklearn missing" error:

### Option 1: Run the installation cell in the notebook
1. Open the notebook `chest-x-ray-diagnosis-95-accuracy.ipynb`
2. Run Cell 0 (the first cell with pip install commands)
3. This will install scikit-learn and other required packages

### Option 2: Install via terminal
```bash
pip install scikit-learn matplotlib seaborn pandas tqdm tensorflow
```

### Option 3: Install all requirements
```bash
pip install -r requirements.txt
```

## Important Notes:

1. **Package Name**: The package is called `scikit-learn` but you import it as `sklearn`:
   ```python
   # Install: pip install scikit-learn
   # Import: import sklearn
   ```

2. **Virtual Environment**: If you're using a virtual environment (like `.venv`), make sure:
   - You've activated it before running the notebook
   - The Jupyter kernel is using the same Python environment
   - Install packages in the correct environment

3. **Jupyter Kernel**: Make sure your Jupyter notebook is using the correct Python kernel:
   - In Jupyter: Kernel → Change Kernel → Select the correct Python environment
   - The kernel should match where you installed the packages

## Verify Installation:

Run this in a notebook cell to verify:
```python
import sklearn
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
print("All packages imported successfully!")
print(f"sklearn version: {sklearn.__version__}")
print(f"tensorflow version: {tf.__version__}")
```

## Common Issues:

### Issue: "No module named 'sklearn'"
**Solution**: Install scikit-learn:
```bash
pip install scikit-learn
```

### Issue: "Module installed but not found in notebook"
**Solution**: 
1. Make sure the notebook kernel matches your Python environment
2. Restart the Jupyter kernel after installing packages
3. In Jupyter: Kernel → Restart Kernel

### Issue: "Different packages in terminal vs notebook"
**Solution**: 
1. Check which Python the notebook is using: `import sys; print(sys.executable)`
2. Install packages using that Python: `!{sys.executable} -m pip install scikit-learn`

