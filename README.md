# Artificial Neural Networks (ANN) - Regression and Classification

This project contains two PyTorch notebook implementations of Artificial Neural Networks:

- **Regression model** on a power plant dataset (`powerplant_data.csv`)
- **Classification model** on a date fruit dataset (`DateFruit_Dataset.csv`)

Both notebooks cover data loading, preprocessing, training, and evaluation.

## Project Structure

- `ANN_Model_regression.ipynb`: ANN for regression
- `ANN_MOdel_classification.ipynb`: ANN for multiclass classification
- `powerplant_data.csv`: dataset used in regression notebook
- `DateFruit_Dataset.csv`: dataset used in classification notebook
- `best_file.pt`: saved best model weights from regression training

## What Each Notebook Does

### 1) Regression (`ANN_Model_regression.ipynb`)

- Loads `powerplant_data.csv` with pandas
- Splits into train/test using `train_test_split`
- Applies feature scaling with `StandardScaler`
- Converts data into PyTorch tensors and DataLoaders
- Defines a feed-forward ANN using `torch.nn.Sequential`
- Trains with:
  - Loss: `MSELoss`
  - Optimizer: `Adam`
  - Epochs: `100`
- Saves best validation model to `best_file.pt`
- Evaluates with:
  - Training MSE: `21.215986251831055`
  - Testing MSE: `19.59814453125`
  - R2 Score: `0.9315095407930801`

### 2) Classification (`ANN_MOdel_classification.ipynb`)

- Loads `DateFruit_Dataset.csv` with pandas
- Encodes labels using `LabelEncoder`
- Splits into train/test using `train_test_split`
- Applies feature scaling with `StandardScaler`
- Converts data into tensors and DataLoaders
- Defines and trains a feed-forward classifier with PyTorch for `100` epochs
- Evaluates predictions on test set
- Reported result:
  - Total test samples: `180`
  - Correct predictions: `168`
  - Accuracy: `93.33%`

## Requirements

Install Python packages:

```bash
pip install torch pandas numpy scikit-learn matplotlib jupyter
```

## How to Run

1. Open this folder in Cursor or VS Code.
2. Create and activate a Python virtual environment (recommended).
3. Install requirements from the command above.
4. Start Jupyter:

   ```bash
   jupyter notebook
   ```

5. Run notebooks in this order (optional):
   - `ANN_Model_regression.ipynb`
   - `ANN_MOdel_classification.ipynb`

## Notes

- Ensure the CSV files are in the same folder as the notebooks before running.
- The classification notebook filename currently uses `MOdel` casing (`ANN_MOdel_classification.ipynb`).
- `best_file.pt` is used by the regression notebook to load the best saved model weights.

