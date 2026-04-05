import os
import glob
import pandas as pd
import numpy as np
import logging
from typing import Tuple, List, Dict
from sklearn.neural_network import MLPRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error

# Setting up logging
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

c_handler = logging.StreamHandler()
c_handler.setLevel(logging.INFO)
f_handler = logging.FileHandler('pipeline_output.txt')
f_handler.setLevel(logging.INFO)

formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
c_handler.setFormatter(formatter)
f_handler.setFormatter(formatter)

logger.addHandler(c_handler)
logger.addHandler(f_handler)

class DataPipeline:
    def __init__(self, data_dir: str):
        """
        Initialize the data pipeline.
        :param data_dir: Path to the directory containing dataset CSVs.
        """
        self.data_dir = data_dir
        self.csv_files = glob.glob(os.path.join(data_dir, "*.csv"))
        logger.info(f"Found {len(self.csv_files)} CSV files in {data_dir}")

    def load_and_split_data(self, filepath: str, target_cols: List[str], chronological: bool = True) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
        """
        Load a single CSV file and split it into 70% Train, 15% Validation, and 15% Test.
        :param filepath: Path to the CSV file.
        :param target_cols: A list of target column names to look for
        :param chronological: Whether to perform a sequential split (important for time-series).
        :return: X_train, X_val, X_test, y_train, y_val, y_test
        """
        try:
            logger.info(f"Loading data from {filepath}")
            # Note: For multi-GB files, we load using dask or in chunks, but for standard operation pandas is used.
            df = pd.read_csv(filepath)
            
            actual_target = None
            for col in target_cols:
                if col in df.columns:
                    actual_target = col
                    break
            
            if not actual_target:
                logger.warning(f"Target columns {target_cols} not found in {os.path.basename(filepath)}. Skipping file.")
                return None, None, None, None, None, None

            # Handle missing values
            df = df.dropna()

            X = df.drop(columns=[actual_target])
            # Drop any obvious non-numeric columns for the baseline model (to avoid categorical errors early on)
            X = X.select_dtypes(include=[np.number])
            y = df[actual_target]

            n = len(df)
            train_end = int(n * 0.70)
            val_end = int(n * 0.85)

            if chronological:
                # Sequential split maintaining temporal order
                X_train = X.iloc[:train_end]
                y_train = y.iloc[:train_end]

                X_val = X.iloc[train_end:val_end]
                y_val = y.iloc[train_end:val_end]

                X_test = X.iloc[val_end:]
                y_test = y.iloc[val_end:]
            else:
                # Random split (if order doesn't matter)
                from sklearn.model_selection import train_test_split
                
                # First split to get Train (70%) and Temp (30%)
                X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.30, random_state=42)
                
                # Split Temp into Validation (15% overall) and Test (15% overall) -> 50% of the Temp
                X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.50, random_state=42)

            logger.info(f"Split sizes -> Train: {len(X_train)} (70%), Val: {len(X_val)} (15%), Test: {len(X_test)} (15%)")
            return X_train, X_val, X_test, y_train, y_val, y_test
        
        except MemoryError:
            logger.error(f"MemoryError processing {filepath}: The file is too large for your local machine's RAM.")
            logger.info("---------------------------------------------------------")
            logger.info("GOOGLE COLAB INSTRUCTIONS:")
            logger.info("1. Go to https://colab.research.google.com/ and create a new notebook.")
            logger.info("2. Upload 'pipeline.py' and your 'datasets' folder to your Google Drive.")
            logger.info("3. Mount your Google Drive in Colab using:")
            logger.info("   from google.colab import drive")
            logger.info("   drive.mount('/content/drive')")
            logger.info("4. Run the script from the designated drive path.")
            logger.info("   !python '/content/drive/MyDrive/.../pipeline.py'")
            logger.info("If it still runs out of memory on Colab, you may need a Pro account or use chunks.")
            logger.info("---------------------------------------------------------")
            return None, None, None, None, None, None
        except Exception as e:
            logger.error(f"Error processing {filepath}: {str(e)}")
            return None, None, None, None, None, None


class ModelPipeline:
    def __init__(self):
        """
        Initialize the modeling pipeline containing templates for Regression and Neural Networks.
        """
        # Linear Regression for the Baseline Econometric Model
        self.regression_model = LinearRegression()
        
        # Multi-layer Perceptron representing the Neural Network Model
        self.nn_model = MLPRegressor(hidden_layer_sizes=(100, 50), max_iter=500, random_state=42)

    def calculate_metrics(self, y_true: np.ndarray, y_pred: np.ndarray, num_params: int = 0) -> Dict[str, float]:
        """
        Calculate error metrics: RMSE, MAE, AIC, BIC.
        Note: AIC and BIC are typically used for statistical likelihood models. For generic ML models, 
        we approximate them using the residual sum of squares (RSS).
        """
        n = len(y_true)
        if n == 0:
            return {}

        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        mae = mean_absolute_error(y_true, y_pred)
        
        # Calculate RSS for AIC/BIC
        rss = np.sum((y_true - y_pred) ** 2)
        
        # Approximated AIC and BIC formulas when assuming normally distributed errors
        if rss > 0 and n > num_params + 1:
            mse_approx = rss / n
            aic = n * np.log(mse_approx) + 2 * num_params
            bic = n * np.log(mse_approx) + num_params * np.log(n)
        else:
            aic = np.nan
            bic = np.nan

        return {
            'RMSE': rmse,
            'MAE': mae,
            'AIC': aic,
            'BIC': bic
        }

    def train_and_evaluate(self, X_train: pd.DataFrame, y_train: pd.Series, X_val: pd.DataFrame, y_val: pd.Series, model_type: str = 'regression') -> Dict:
        """
        Train a model and calculate validation metrics.
        """
        if model_type == 'regression':
            model = self.regression_model
            num_params = X_train.shape[1] + 1 # Coefficients + intercept
        elif model_type == 'neural_network':
            model = self.nn_model
            # Approximate number of parameters for a simple MLP for BIC/AIC (Weights + Biases)
            # This is a complex calculation in real NNs, we'll use a placeholder or simplified count
            num_params = (X_train.shape[1] * 100 + 100) + (100 * 50 + 50) + (50 * 1 + 1)
        else:
            raise ValueError("Invalid model_type. Choose 'regression' or 'neural_network'.")

        logger.info(f"Training {model_type} model...")
        model.fit(X_train, y_train)

        logger.info(f"Evaluating {model_type} model on validation set...")
        y_pred_val = model.predict(X_val)

        metrics = self.calculate_metrics(y_val, y_pred_val, num_params=num_params)
        logger.info(f"{model_type.capitalize()} Validation Metrics: {metrics}")
        
        return metrics

def run_project_pipeline(data_dir: str, target_cols: List[str] = ['PRODUCT_PRICE', 'Product_Price', 'retail_price', 'wholesale_price'], test_run: bool = True):
    """
    Main function to execute the full pipeline across datasets.
    """
    data_pipeline = DataPipeline(data_dir)
    model_pipeline = ModelPipeline()

    files_to_process = data_pipeline.csv_files
    if test_run:
        # Just grab the smallest file for the test run to ensure syntax and structure work
        logger.info("TEST RUN MODE ENABLED. Finding smallest file...")
        files_to_process = sorted(files_to_process, key=os.path.getsize)[:1]

    for filepath in files_to_process:
        logger.info(f"--- Processing File: {os.path.basename(filepath)} ---")
        
        X_train, X_val, X_test, y_train, y_val, y_test = data_pipeline.load_and_split_data(filepath, target_cols=target_cols)
        
        if X_train is not None and len(X_train) > 0:
            logger.info("Running Baseline Regression Model...")
            reg_metrics = model_pipeline.train_and_evaluate(X_train, y_train, X_val, y_val, model_type='regression')
            
            logger.info("Running Baseline Neural Network Model...")
            nn_metrics = model_pipeline.train_and_evaluate(X_train, y_train, X_val, y_val, model_type='neural_network')
        else:
            logger.warning("Data split failed or yielded empty sets.")

if __name__ == "__main__":
    # Ensure this points to the correct directory where the datasets map resides
    datasets_directory = "./datasets"
    
    # Change test_run to False to iterate through ALL 338 CSV files.
    run_project_pipeline(data_dir=datasets_directory, test_run=False)
