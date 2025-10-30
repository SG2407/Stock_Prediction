import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential, save_model
from tensorflow.keras.layers import Dense, LSTM, Dropout
import os

# Load the dataset
def load_data(filepath):
    df = pd.read_csv(filepath)
    df['Date'] = pd.to_datetime(df['Date'])
    df.set_index('Date', inplace=True)
    return df

# Initial data preprocessing
def preprocess_data(df):
    # Handle missing values (if any) - forward fill or backward fill is common for time series
    df.ffill(inplace=True)
    df.bfill(inplace=True) # In case first values are NaN

    # Select relevant features. For simplicity, we'll start with 'Close' price.
    # Later, we can expand to 'Open', 'High', 'Low', 'Volume'
    data = df[['Close']]
    return data

if __name__ == "__main__":
    filepath = 'Data/3IINFOTECH.BO.csv'
    df = load_data(filepath)
    processed_data = preprocess_data(df)

    print("Original Data Head:")
    print(df.head())
    print("\nProcessed Data Head:")
    print(processed_data.head())
    print("\nProcessed Data Info:")
    processed_data.info()

    # Visualize the dataset
    plt.figure(figsize=(12, 6))
    plt.plot(processed_data['Close'])
    plt.title('Stock Close Price Over Time')
    plt.xlabel('Date')
    plt.ylabel('Close Price')
    plt.grid(True)
    plt.show()

    # Feature Scaling
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(processed_data)
    print("\nScaled Data Head (first 5 rows):")
    print(scaled_data[:5])

    # Function to create dataset for LSTM
    def create_dataset(dataset, look_back=1):
        X, Y = [], []
        for i in range(len(dataset) - look_back - 1):
            a = dataset[i:(i + look_back), 0]
            X.append(a)
            Y.append(dataset[i + look_back, 0])
        return np.array(X), np.array(Y)

    # Prepare data for training
    look_back = 60 # Using 60 previous days to predict the next day
    X, y = create_dataset(scaled_data, look_back)

    # Split into training and test sets
    train_size = int(len(X) * 0.8)
    test_size = len(X) - train_size
    X_train, X_test = X[0:train_size,:], X[train_size:len(X),:]
    y_train, y_test = y[0:train_size], y[train_size:len(y)]

    # Reshape input to be [samples, time steps, features] for LSTM
    X_train = np.reshape(X_train, (X_train.shape[0], X_train.shape[1], 1))
    X_test = np.reshape(X_test, (X_test.shape[0], X_test.shape[1], 1))

    print(f"\nX_train shape: {X_train.shape}")
    print(f"y_train shape: {y_train.shape}")
    print(f"X_test shape: {X_test.shape}")
    print(f"y_test shape: {y_test.shape}")

    # Model Development
    def build_lstm_model(look_back_window):
        model = Sequential()
        model.add(LSTM(units=50, return_sequences=True, input_shape=(look_back_window, 1)))
        model.add(Dropout(0.2))
        model.add(LSTM(units=50, return_sequences=False))
        model.add(Dropout(0.2))
        model.add(Dense(units=1))
        model.compile(optimizer='adam', loss='mean_squared_error')
        return model

    model = build_lstm_model(look_back)

    # Train the model
    print("\nTraining the LSTM model...")
    model.fit(X_train, y_train, epochs=100, batch_size=32)
    print("Model training complete.")

    # Make predictions
    train_predict = model.predict(X_train)
    test_predict = model.predict(X_test)

    # Inverse transform predictions to original scale
    train_predict_actual = scaler.inverse_transform(train_predict)
    y_train_actual = scaler.inverse_transform([y_train])
    test_predict_actual = scaler.inverse_transform(test_predict)
    y_test_actual = scaler.inverse_transform([y_test])

    # Result Visualization
    # Shift train predictions for plotting
    train_predict_plot = np.empty_like(scaled_data)
    train_predict_plot[:, :] = np.nan
    train_predict_plot[look_back:len(train_predict_actual) + look_back, :] = train_predict_actual

    # Shift test predictions for plotting
    test_predict_plot = np.empty_like(scaled_data)
    test_predict_plot[:, :] = np.nan
    test_predict_plot[look_back + train_size:look_back + train_size + test_size, :] = test_predict_actual

    # Plot baseline and predictions
    plt.figure(figsize=(16, 8))
    plt.plot(scaler.inverse_transform(scaled_data), label='Original Data')
    plt.plot(train_predict_plot, label='Train Predictions')
    plt.plot(test_predict_plot, label='Test Predictions')
    plt.title('Stock Price Prediction')
    plt.xlabel('Time')
    plt.ylabel('Stock Price')
    plt.legend()
    plt.show()

    # Evaluate the model
    from sklearn.metrics import mean_squared_error
    rmse = np.sqrt(mean_squared_error(y_test_actual[0], test_predict_actual[:,0]))
    print(f"\nTest RMSE: {rmse}")

def run_pipeline(filepath, look_back=60, epochs=100, batch_size=32):
    """
    Runs the complete stock price prediction pipeline.

    Args:
        filepath (str): Path to the CSV dataset.
        look_back (int): Number of previous time steps to use as input features.
        epochs (int): Number of epochs for model training.
        batch_size (int): Batch size for model training.
    """
    print(f"Starting stock prediction pipeline for {filepath} with look_back={look_back}")

    df = load_data(filepath)
    processed_data = preprocess_data(df)

    print("Original Data Head:")
    print(df.head())
    print("\nProcessed Data Head:")
    print(processed_data.head())
    print("\nProcessed Data Info:")
    processed_data.info()

    # Visualize the dataset
    plt.figure(figsize=(12, 6))
    plt.plot(processed_data['Close'])
    plt.title('Stock Close Price Over Time')
    plt.xlabel('Date')
    plt.ylabel('Close Price')
    plt.grid(True)
    plt.show()

    # Feature Scaling
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(processed_data)
    print("\nScaled Data Head (first 5 rows):")
    print(scaled_data[:5])

    # Function to create dataset for LSTM
    def create_dataset(dataset, look_back=1):
        X, Y = [], []
        for i in range(len(dataset) - look_back - 1):
            a = dataset[i:(i + look_back), 0]
            X.append(a)
            Y.append(dataset[i + look_back, 0])
        return np.array(X), np.array(Y)

    # Prepare data for training
    X, y = create_dataset(scaled_data, look_back)

    # Split into training and test sets
    train_size = int(len(X) * 0.8)
    test_size = len(X) - train_size
    X_train, X_test = X[0:train_size,:], X[train_size:len(X),:]
    y_train, y_test = y[0:train_size], y[train_size:len(y)]

    # Reshape input to be [samples, time steps, features] for LSTM
    X_train = np.reshape(X_train, (X_train.shape[0], X_train.shape[1], 1))
    X_test = np.reshape(X_test, (X_test.shape[0], X_test.shape[1], 1))

    print(f"\nX_train shape: {X_train.shape}")
    print(f"y_train shape: {y_train.shape}")
    print(f"X_test shape: {X_test.shape}")
    print(f"y_test shape: {y_test.shape}")

    # Model Development
    def build_lstm_model(look_back_window):
        model = Sequential()
        model.add(LSTM(units=50, return_sequences=True, input_shape=(look_back_window, 1)))
        model.add(Dropout(0.2))
        model.add(LSTM(units=50, return_sequences=False))
        model.add(Dropout(0.2))
        model.add(Dense(units=1))
        model.compile(optimizer='adam', loss='mean_squared_error')
        return model

    model = build_lstm_model(look_back)

    # Train the model
    print("\nTraining the LSTM model...")
    history = model.fit(X_train, y_train, epochs=epochs, batch_size=batch_size, verbose=1)
    print("Model training complete.")

    # Create results directory if it doesn't exist
    results_dir = 'results'
    os.makedirs(results_dir, exist_ok=True)

    # Plot training loss
    plt.figure(figsize=(12, 6))
    plt.plot(history.history['loss'], label='Training Loss')
    plt.title('Model Training Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.grid(True)
    plt.legend()
    plt.savefig(os.path.join(results_dir, 'training_loss.png'))
    plt.show()

    # Make predictions
    train_predict = model.predict(X_train)
    test_predict = model.predict(X_test)

    # Inverse transform predictions to original scale
    train_predict_actual = scaler.inverse_transform(train_predict)
    y_train_actual = scaler.inverse_transform([y_train])
    test_predict_actual = scaler.inverse_transform(test_predict)
    y_test_actual = scaler.inverse_transform([y_test])

    # Result Visualization
    # Shift train predictions for plotting
    train_predict_plot = np.empty_like(scaled_data)
    train_predict_plot[:, :] = np.nan
    train_predict_plot[look_back:len(train_predict_actual) + look_back, :] = train_predict_actual

    # Shift test predictions for plotting
    test_predict_plot = np.empty_like(scaled_data)
    test_predict_plot[:, :] = np.nan
    test_predict_plot[look_back + train_size:look_back + train_size + test_size, :] = test_predict_actual

    # Plot baseline and predictions
    plt.figure(figsize=(16, 8))
    plt.plot(scaler.inverse_transform(scaled_data), label='Original Data')
    plt.plot(train_predict_plot, label='Train Predictions')
    plt.plot(test_predict_plot, label='Test Predictions')
    plt.title('Stock Price Prediction')
    plt.xlabel('Time')
    plt.ylabel('Stock Price')
    plt.grid(True)
    plt.legend()
    plt.savefig(os.path.join(results_dir, 'stock_price_prediction.png'))
    plt.show()

    # Evaluate the model
    rmse = np.sqrt(mean_squared_error(y_test_actual[0], test_predict_actual[:,0]))
    print(f"\nTest RMSE: {rmse}")

    # Save the trained model
    model_path = os.path.join(results_dir, 'lstm_stock_predictor.keras')
    save_model(model, model_path)
    print(f"Model saved to {model_path}")

if __name__ == "__main__":
    # Example usage:
    # You can change the filepath, look_back, epochs, and batch_size here
    run_pipeline(filepath='Data/3IINFOTECH.BO.csv', look_back=60, epochs=10, batch_size=32)
