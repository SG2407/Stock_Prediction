import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import os

# Set page config
st.set_page_config(layout="wide", page_title="Random Forest Regressor App")

st.title("Satta Bazaar")

# --- Initialize session state variables ---
if 'model' not in st.session_state:
    st.session_state.model = None
if 'df' not in st.session_state:
    st.session_state.df = None
if 'target_column' not in st.session_state:
    st.session_state.target_column = None
if 'features' not in st.session_state:
    st.session_state.features = None
if 'X_train' not in st.session_state:
    st.session_state.X_train = None
if 'X_test' not in st.session_state:
    st.session_state.X_test = None
if 'y_train' not in st.session_state:
    st.session_state.y_train = None
if 'y_test' not in st.session_state:
    st.session_state.y_test = None
if 'predictions' not in st.session_state:
    st.session_state.predictions = None
if 'model_filename' not in st.session_state:
    st.session_state.model_filename = "random_forest_model.pkl"

# --- Sidebar for Navigation ---
st.sidebar.title("Navigation")
app_mode = st.sidebar.radio("Choose a section", ["Upload Data & Train Model", "Graphs & Analysis", "Predict with Model"])

# --- Section 1: Upload Data & Train Model ---
if app_mode == "Upload Data & Train Model":
    st.header("1. Upload Your CSV Data")
    uploaded_file = st.file_uploader("Choose a CSV file", type="csv")

    if uploaded_file is not None:
        st.session_state.df = pd.read_csv(uploaded_file)
        st.write("Data Preview:")
        st.dataframe(st.session_state.df.head())

        st.header("2. Select Target Column and Features")
        all_columns = st.session_state.df.columns.tolist()

        # Suggest target and feature columns
        suggested_target = None
        for col in ['Close', 'Adj Close', 'Target', 'Value']: # Common target names
            if col in all_columns:
                suggested_target = col
                break
        
        suggested_features = [col for col in all_columns if col not in ['Date', 'date', 'Unnamed: 0', suggested_target]] # Common non-feature names

        st.session_state.target_column = st.selectbox(
            "Select the target variable (y)", 
            all_columns, 
            index=all_columns.index(suggested_target) if suggested_target else 0
        )

        if st.session_state.target_column:
            available_features = [col for col in all_columns if col != st.session_state.target_column]
            st.session_state.features = st.multiselect(
                "Select feature variables (X)", 
                available_features, 
                default=[f for f in suggested_features if f in available_features]
            )

            if st.session_state.features:
                st.header("3. Train Random Forest Regressor Model")
                # Hardcoded Hyperparameters
                test_size = 0.2
                random_state = 42
                # Hardcoded Hyperparameters (more aggressive to combat overfitting)
                test_size = 0.2
                random_state = 42
                n_estimators = 50 # Reduced number of trees
                max_depth = 5 # Significantly reduced max depth
                min_samples_split = 10 # Increased min samples to split
                min_samples_leaf = 5 # Increased min samples in leaf
                max_features = 0.7 # Reduced max features to consider at each split (e.g., 70% of features)

                st.write(f"Using hardcoded hyperparameters: Test Size={test_size}, N_Estimators={n_estimators}, Max_Depth={max_depth}, Min_Samples_Split={min_samples_split}, Min_Samples_Leaf={min_samples_leaf}, Max_Features={max_features}")

                if st.button("Train Model"):
                    try:
                        # Prepare data
                        data_for_model = st.session_state.df[st.session_state.features + [st.session_state.target_column]].copy()
                        
                        # Drop rows with any NaN values in the selected features or target
                        initial_rows = len(data_for_model)
                        data_for_model.dropna(inplace=True)
                        if len(data_for_model) < initial_rows:
                            st.warning(f"Dropped {initial_rows - len(data_for_model)} rows due to missing values in selected features or target.")

                        X = data_for_model[st.session_state.features]
                        y = data_for_model[st.session_state.target_column]

                        # Handle categorical features if any
                        X = pd.get_dummies(X, drop_first=True)

                        # Check if X or y are empty after dropping NaNs
                        if X.empty or y.empty:
                            st.error("No data remaining after dropping rows with missing values. Please check your dataset or selections.")
                            st.stop() # Use st.stop() to halt execution in Streamlit

                        st.session_state.X_train, st.session_state.X_test, st.session_state.y_train, st.session_state.y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)

                        st.session_state.model = RandomForestRegressor(
                            n_estimators=n_estimators, 
                            max_depth=max_depth, 
                            min_samples_split=min_samples_split,
                            min_samples_leaf=min_samples_leaf,
                            max_features=max_features, # Added max_features
                            random_state=random_state
                        )
                        st.session_state.model.fit(st.session_state.X_train, st.session_state.y_train)

                        # Save the model
                        with open(st.session_state.model_filename, 'wb') as file:
                            pickle.dump(st.session_state.model, file)
                        st.success(f"Model trained and saved as {st.session_state.model_filename}!")

                        # Make predictions for evaluation
                        st.session_state.predictions = st.session_state.model.predict(st.session_state.X_test)
                        st.session_state.train_predictions = st.session_state.model.predict(st.session_state.X_train) # Store training predictions

                        # Display metrics
                        st.subheader("Model Evaluation:")
                        
                        # Metrics on Test Set
                        mse_test = mean_squared_error(st.session_state.y_test, st.session_state.predictions)
                        r2_test = r2_score(st.session_state.y_test, st.session_state.predictions)
                        st.write("--- **Test Set Metrics** ---")
                        st.write(f"Mean Squared Error: {mse_test:.2f}")
                        st.write(f"R-squared: {r2_test:.2f}")

                        # Metrics on Training Set (to check for overfitting)
                        mse_train = mean_squared_error(st.session_state.y_train, st.session_state.train_predictions)
                        r2_train = r2_score(st.session_state.y_train, st.session_state.train_predictions)
                        st.write("--- **Training Set Metrics** ---")
                        st.write(f"Mean Squared Error: {mse_train:.2f}")
                        st.write(f"R-squared: {r2_train:.2f}")

                        if r2_train > r2_test + 0.1: # Simple heuristic for significant overfitting
                            st.warning("Potential Overfitting Detected: Training R-squared is significantly higher than Test R-squared.")

                    except Exception as e:
                        st.error(f"An error occurred during model training: {e}")
            else:
                st.warning("Please select at least one feature variable.")
    else:
        st.info("Please upload a CSV file to get started.")

# --- Section 2: Graphs & Analysis ---
elif app_mode == "Graphs & Analysis":
    st.header("Graphs and Analysis")

    if os.path.exists(st.session_state.model_filename):
        with open(st.session_state.model_filename, 'rb') as file:
            st.session_state.model = pickle.load(file)
        st.success("Model loaded successfully for analysis.")

        # Check if data and predictions are available from session state
        if st.session_state.X_test is not None and st.session_state.y_test is not None and st.session_state.predictions is not None and st.session_state.train_predictions is not None and st.session_state.df is not None:
            
            # 1. Correlation Heatmap
            st.subheader("1. Correlation Heatmap of Features and Target")
            try:
                # Use the original dataframe for correlation, but only selected features and target
                correlation_data = st.session_state.df[st.session_state.features + [st.session_state.target_column]].copy()
                correlation_data = correlation_data.dropna() # Drop NaNs for correlation calculation
                fig_corr, ax_corr = plt.subplots(figsize=(12, 10))
                sns.heatmap(correlation_data.corr(), annot=True, cmap='coolwarm', fmt=".2f", ax=ax_corr)
                ax_corr.set_title("Feature and Target Correlation Heatmap")
                st.pyplot(fig_corr)
            except Exception as e:
                st.warning(f"Could not generate Correlation Heatmap: {e}")

            # 2. Time-series plot (Heartbeat type graph) - Actual vs. Predicted over time
            st.subheader("2. Actual vs. Predicted Values Over Time (Heartbeat Graph)")
            try:
                # Check for a 'Date' or 'date' column in the original dataframe
                date_col = None
                if 'Date' in st.session_state.df.columns:
                    date_col = 'Date'
                elif 'date' in st.session_state.df.columns:
                    date_col = 'date'

                if date_col and st.session_state.df[date_col].dtype == 'object':
                    temp_df = st.session_state.df.copy()
                    temp_df[date_col] = pd.to_datetime(temp_df[date_col], errors='coerce')
                    temp_df.dropna(subset=[date_col], inplace=True)
                    temp_df.set_index(date_col, inplace=True)
                    
                    # Align predictions with original dates
                    # This is a simplified approach; a more robust solution would involve
                    # mapping test set indices back to original dataframe indices.
                    # For now, we'll use the order of X_test.
                    
                    # Create a temporary DataFrame for plotting
                    plot_df = pd.DataFrame({
                        'Actual': st.session_state.y_test,
                        'Predicted': st.session_state.predictions
                    })
                    # Attempt to merge with original dates if possible, otherwise use index
                    if date_col in temp_df.columns: # Check if date_col is still a column after set_index
                        plot_df = plot_df.set_index(st.session_state.X_test.index) # Use X_test index to align
                        plot_df = plot_df.merge(temp_df[[date_col]], left_index=True, right_index=True)
                        plot_df.set_index(date_col, inplace=True)
                        plot_df.sort_index(inplace=True)
                    else:
                        plot_df.sort_index(inplace=True) # Sort by index if no date column

                    fig_ts, ax_ts = plt.subplots(figsize=(14, 7))
                    sns.lineplot(data=plot_df[['Actual', 'Predicted']], ax=ax_ts)
                    ax_ts.set_title("Actual vs. Predicted Values Over Time")
                    ax_ts.set_xlabel("Date" if date_col else "Index")
                    ax_ts.set_ylabel(st.session_state.target_column)
                    st.pyplot(fig_ts)
                else:
                    st.info("No suitable 'Date' column found or data not in time-series format for heartbeat graph. Showing index-based plot.")
                    plot_df = pd.DataFrame({
                        'Actual': st.session_state.y_test,
                        'Predicted': st.session_state.predictions
                    })
                    plot_df.sort_index(inplace=True)
                    fig_ts, ax_ts = plt.subplots(figsize=(14, 7))
                    sns.lineplot(data=plot_df[['Actual', 'Predicted']], ax=ax_ts)
                    ax_ts.set_title("Actual vs. Predicted Values (Index-based)")
                    ax_ts.set_xlabel("Index")
                    ax_ts.set_ylabel(st.session_state.target_column)
                    st.pyplot(fig_ts)

            except Exception as e:
                st.warning(f"Could not generate Time-series plot: {e}")

            # 3. Actual vs. Predicted on Training Data
            st.subheader("3. Actual vs. Predicted Values on Training Data")
            fig_train, ax_train = plt.subplots(figsize=(10, 6))
            sns.scatterplot(x=st.session_state.y_train, y=st.session_state.train_predictions, ax=ax_train)
            ax_train.plot([st.session_state.y_train.min(), st.session_state.y_train.max()], [st.session_state.y_train.min(), st.session_state.y_train.max()], 'r--', lw=2)
            ax_train.set_xlabel("Actual Values (Training)")
            ax_train.set_ylabel("Predicted Values (Training)")
            ax_train.set_title("Actual vs. Predicted Values on Training Data")
            st.pyplot(fig_train)

            # 4. Actual vs. Predicted on Testing Data (renamed from original "1. Actual vs. Predicted Values")
            st.subheader("4. Actual vs. Predicted Values on Testing Data")
            fig_test, ax_test = plt.subplots(figsize=(10, 6))
            sns.scatterplot(x=st.session_state.y_test, y=st.session_state.predictions, ax=ax_test)
            ax_test.plot([st.session_state.y_test.min(), st.session_state.y_test.max()], [st.session_state.y_test.min(), st.session_state.y_test.max()], 'r--', lw=2)
            ax_test.set_xlabel("Actual Values (Testing)")
            ax_test.set_ylabel("Predicted Values (Testing)")
            ax_test.set_title("Actual vs. Predicted Values on Testing Data")
            st.pyplot(fig_test)

            # 5. Residual Plot (renamed from original "2. Residual Plot")
            st.subheader("5. Residual Plot on Testing Data")
            residuals = st.session_state.y_test - st.session_state.predictions
            fig_res, ax_res = plt.subplots(figsize=(10, 6))
            sns.scatterplot(x=st.session_state.predictions, y=residuals, ax=ax_res)
            ax_res.axhline(y=0, color='r', linestyle='--')
            ax_res.set_xlabel("Predicted Values (Testing)")
            ax_res.set_ylabel("Residuals (Testing)")
            ax_res.set_title("Residual Plot on Testing Data")
            st.pyplot(fig_res)

            # 6. Feature Importance (renamed from original "3. Feature Importance")
            st.subheader("6. Feature Importance")
            if hasattr(st.session_state.model, 'feature_importances_') and st.session_state.X_train is not None:
                feature_importances = pd.Series(st.session_state.model.feature_importances_, index=st.session_state.X_train.columns).sort_values(ascending=False)
                fig_fi, ax_fi = plt.subplots(figsize=(12, 7))
                sns.barplot(x=feature_importances, y=feature_importances.index, ax=ax_fi)
                ax_fi.set_title("Feature Importances")
                ax_fi.set_xlabel("Importance")
                ax_fi.set_ylabel("Feature")
                st.pyplot(fig_fi)
            else:
                st.warning("Feature importances not available or model not trained with appropriate data.")
        else:
            st.warning("Please train the model first in 'Upload Data & Train Model' section to see graphs.")
    else:
        st.warning("No trained model found. Please train a model first.")

# --- Section 3: Predict with Model ---
elif app_mode == "Predict with Model":
    st.header("Predict with Trained Model")

    if os.path.exists(st.session_state.model_filename):
        with open(st.session_state.model_filename, 'rb') as file:
            st.session_state.model = pickle.load(file)
        st.success("Model loaded successfully for prediction.")

        # Assuming X_train columns are available from session state to get feature names
        if st.session_state.X_train is not None:
            st.subheader("Enter values for prediction:")
            input_data = {}
            for feature in st.session_state.X_train.columns: # Use X_train.columns to get feature names including one-hot encoded ones
                # Simple input for now, could be enhanced with type checking or specific widgets
                input_data[feature] = st.number_input(f"Enter value for {feature}", value=0.0)

            if st.button("Predict"):
                try:
                    # Create a DataFrame from input data, ensuring column order matches training
                    input_df = pd.DataFrame([input_data])
                    
                    # Ensure all columns from training are present, fill missing with 0 (for one-hot encoded)
                    # This is a crucial step if get_dummies was used during training
                    for col in st.session_state.X_train.columns:
                        if col not in input_df.columns:
                            input_df[col] = 0
                    input_df = input_df[st.session_state.X_train.columns] # Ensure column order

                    prediction = st.session_state.model.predict(input_df)
                    st.subheader("Prediction Result:")
                    st.success(f"The predicted value is: {prediction[0]:.2f}")
                except Exception as e:
                    st.error(f"An error occurred during prediction: {e}")
        else:
            st.warning("Model features not available. Please train the model first.")
    else:
        st.warning("No trained model found. Please train a model first in the 'Upload Data & Train Model' section.")
