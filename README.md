# Tesla Stock Price Forecasting Using LSTM

## Project Overview
This project forecasts Tesla (TSLA) stock prices using a Long Short-Term Memory (LSTM) deep learning model. It was developed as part of the AI & Machine Learning program at HCL GUVI.

## Dataset
- **Source:** Historical Tesla (`TSLA`) stock price data retrieved using the `yfinance` Python library.
- **Period:** From `2010-06-29` onwards.
- **Features Used:** Closing price (`Close`) for univariate time series forecasting.

## Data Preprocessing
1. **Handling Missing Values:** Checked and cleaned the time series data indexed by date.
2. **Normalization:** Scaled the closing prices to a `[0, 1]` range using `MinMaxScaler` from `scikit-learn`.
3. **Train-Test Split:** Divided the dataset into **75% training** and **25% testing** sets.
4. **Sequence Generation:** Created sliding windows of **60 timesteps** (using the previous 60 days' prices to predict the next day's price).

## Model Architecture
Built a `Sequential` neural network using TensorFlow/Keras:
- **LSTM Layers** to capture temporal dependencies in stock price trends.
- **Dense Layer** to output the predicted closing price.
- **Training Configuration:**
  - Optimizer: Adam
  - Loss Function: Mean Squared Error (MSE)
  - Epochs: 100 (with `EarlyStopping` monitoring validation loss)
  - Batch Size: 32

## Results & Insights
- **Training Behavior:** With `EarlyStopping`, the model converged and stopped training around epoch 60, preventing overfitting.
- **Evaluation:** Model performance was evaluated using regression metrics (MAE, RMSE, MSE) and visualized by comparing actual vs. predicted stock prices.
- **Key Observation:** Using live `yfinance` data introduces split-adjusted prices and a larger row count compared to static legacy CSV datasets.

## How to Run the Project
1. Download the `.ipynb` notebook from this repository.
2. Open it in **Google Colab** or **Jupyter Notebook**.
3. Ensure the required libraries are installed:
   ```bash
   pip install yfinance numpy pandas matplotlib scikit-learn tensorflow
