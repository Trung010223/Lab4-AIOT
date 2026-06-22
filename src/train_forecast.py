from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor

# Deep learning imports
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from utils import (
    MODEL_DIR, OUTPUT_DIR, TARGET_COL, DATE_COL, FEATURE_COLUMNS, MODEL_VERSION,
    HORIZON_STEPS, HORIZON_MINUTES, load_dataset, make_supervised_frame, clean_supervised_frame,
    time_split, regression_metrics, build_forecast_log, save_json
)

MODEL_BUNDLE_PATH = MODEL_DIR / "forecast_model_bundle_v1.joblib"

# ==================== LSTM Model Definition ====================
class LSTMPredictor(nn.Module):
    def __init__(self, input_size, hidden_size=128, num_layers=3, dropout=0.2):
        super(LSTMPredictor, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.lstm = nn.LSTM(
            input_size, hidden_size, num_layers, 
            batch_first=True, dropout=dropout, bidirectional=True
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size * 2, 1)
        
    def forward(self, x):
        lstm_out, (hidden, cell) = self.lstm(x)
        last_output = lstm_out[:, -1, :]
        out = self.dropout(last_output)
        out = self.fc(out)
        return out.squeeze()

class GRUPredictor(nn.Module):
    def __init__(self, input_size, hidden_size=128, num_layers=3, dropout=0.2):
        super(GRUPredictor, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.gru = nn.GRU(
            input_size, hidden_size, num_layers, 
            batch_first=True, dropout=dropout, bidirectional=True
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size * 2, 1)
        
    def forward(self, x):
        gru_out, hidden = self.gru(x)
        last_output = gru_out[:, -1, :]
        out = self.dropout(last_output)
        out = self.fc(out)
        return out.squeeze()

def create_sequences(data, seq_length=20):
    """Create sequences for RNN models"""
    X, y = [], []
    for i in range(len(data) - seq_length):
        X.append(data[i:i+seq_length])
        y.append(data[i+seq_length])
    return np.array(X), np.array(y)

def train_pytorch_model(model, X_train, y_train, X_val, y_val, epochs=200, lr=0.001):
    """Train PyTorch model with improved settings"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    
    # Scale targets for better training
    target_scaler = StandardScaler()
    y_train_scaled = target_scaler.fit_transform(y_train.reshape(-1, 1)).flatten()
    y_val_scaled = target_scaler.transform(y_val.reshape(-1, 1)).flatten()
    
    X_train_t = torch.FloatTensor(X_train).to(device)
    y_train_t = torch.FloatTensor(y_train_scaled).to(device)
    X_val_t = torch.FloatTensor(X_val).to(device)
    y_val_t = torch.FloatTensor(y_val_scaled).to(device)
    
    train_dataset = TensorDataset(X_train_t, y_train_t)
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    # Fixed: removed verbose parameter
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=15, factor=0.5)
    
    best_val_loss = float('inf')
    patience_counter = 0
    best_model_state = None
    
    for epoch in range(epochs):
        model.train()
        train_loss = 0
        for batch_X, batch_y in train_loader:
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_loss += loss.item()
        
        model.eval()
        with torch.no_grad():
            val_pred = model(X_val_t)
            val_loss = criterion(val_pred, y_val_t).item()
        
        scheduler.step(val_loss)
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            best_model_state = model.state_dict().copy()
        else:
            patience_counter += 1
            if patience_counter >= 25:
                print(f"Early stopping at epoch {epoch}")
                break
        
        if (epoch + 1) % 20 == 0:
            print(f"Epoch {epoch+1}/{epochs}, Train Loss: {train_loss/len(train_loader):.6f}, Val Loss: {val_loss:.6f}")
    
    model.load_state_dict(best_model_state)
    return model, target_scaler

# ==================== Multi-step Forecasting ====================
def create_multi_step_sequences_scaled(data, target, input_steps=20, output_steps=HORIZON_STEPS):
    """Create sequences for multi-step forecasting with proper scaling"""
    X, y = [], []
    for i in range(len(data) - input_steps - output_steps + 1):
        X.append(data[i:i+input_steps])
        y.append(target[i+input_steps:i+input_steps+output_steps])
    return np.array(X), np.array(y)

class ImprovedMultiStepLSTM(nn.Module):
    def __init__(self, input_size, hidden_size=256, num_layers=3, output_steps=HORIZON_STEPS, dropout=0.3):
        super(ImprovedMultiStepLSTM, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.output_steps = output_steps
        
        self.lstm = nn.LSTM(
            input_size, hidden_size, num_layers, 
            batch_first=True, dropout=dropout, bidirectional=True
        )
        self.dropout = nn.Dropout(dropout)
        self.batch_norm = nn.BatchNorm1d(hidden_size * 2)
        self.fc1 = nn.Linear(hidden_size * 2, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, output_steps)
        self.relu = nn.ReLU()
        
    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        last_output = lstm_out[:, -1, :]
        out = self.dropout(last_output)
        out = self.batch_norm(out)
        out = self.relu(self.fc1(out))
        out = self.dropout(out)
        out = self.relu(self.fc2(out))
        out = self.fc3(out)
        return out

def train_multi_step_model(model, X_train, y_train, X_val, y_val, epochs=300, lr=0.0005):
    """Train multi-step model with improved architecture"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    
    # Scale features
    feature_scaler = StandardScaler()
    X_train_reshaped = X_train.reshape(-1, X_train.shape[-1])
    X_train_scaled = feature_scaler.fit_transform(X_train_reshaped).reshape(X_train.shape)
    X_val_scaled = feature_scaler.transform(X_val.reshape(-1, X_val.shape[-1])).reshape(X_val.shape)
    
    # Scale targets
    target_scaler = StandardScaler()
    y_train_scaled = target_scaler.fit_transform(y_train.reshape(-1, 1)).reshape(y_train.shape)
    y_val_scaled = target_scaler.transform(y_val.reshape(-1, 1)).reshape(y_val.shape)
    
    X_train_t = torch.FloatTensor(X_train_scaled).to(device)
    y_train_t = torch.FloatTensor(y_train_scaled).to(device)
    X_val_t = torch.FloatTensor(X_val_scaled).to(device)
    y_val_t = torch.FloatTensor(y_val_scaled).to(device)
    
    train_dataset = TensorDataset(X_train_t, y_train_t)
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    
    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    
    best_val_loss = float('inf')
    patience_counter = 0
    best_model_state = None
    
    for epoch in range(epochs):
        model.train()
        train_loss = 0
        for batch_X, batch_y in train_loader:
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_loss += loss.item()
        
        model.eval()
        with torch.no_grad():
            val_pred = model(X_val_t)
            val_loss = criterion(val_pred, y_val_t).item()
        
        scheduler.step()
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            best_model_state = model.state_dict().copy()
        else:
            patience_counter += 1
            if patience_counter >= 30:
                print(f"Early stopping at epoch {epoch}")
                break
        
        if (epoch + 1) % 30 == 0:
            print(f"Multi-step Epoch {epoch+1}/{epochs}, Train Loss: {train_loss/len(train_loader):.6f}, Val Loss: {val_loss:.6f}")
    
    model.load_state_dict(best_model_state)
    print(f"\n✓ Best validation loss: {best_val_loss:.6f}")
    return model, feature_scaler, target_scaler

def train_forecasting_models() -> dict:
    print("Loading dataset...")
    df = load_dataset()
    print(f"Dataset shape: {df.shape}")
    
    print("Creating supervised frame...")
    supervised = make_supervised_frame(df, horizon_steps=HORIZON_STEPS, include_target=True)
    supervised = clean_supervised_frame(supervised, FEATURE_COLUMNS, require_target=True)

    print("Splitting data...")
    train_df, test_df = time_split(supervised, train_ratio=0.75)
    X_train = train_df[FEATURE_COLUMNS]
    y_train = train_df["target_future"]
    X_test = test_df[FEATURE_COLUMNS]
    y_test = test_df["target_future"]
    
    print(f"Train shape: {X_train.shape}, Test shape: {X_test.shape}")

    # Baselines
    baseline_predictions = {
        "last_value_baseline": test_df[TARGET_COL].to_numpy(dtype=float),
        "moving_average_6_baseline": test_df["appliances_rolling_mean_6"].to_numpy(dtype=float),
    }

    # Traditional ML models
    models = {
        "linear_regression_v1": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LinearRegression())
        ]),
        "random_forest_v1": RandomForestRegressor(
            n_estimators=200, max_depth=15, min_samples_leaf=2,
            random_state=42, n_jobs=-1
        ),
        "gradient_boosting_advanced_v1": GradientBoostingRegressor(
            n_estimators=200, learning_rate=0.05, max_depth=4,
            min_samples_leaf=2, random_state=42
        ),
    }

    # ==================== Deep Learning Data Prep ====================
    print("\nPreparing data for deep learning...")
    
    feature_scaler = MinMaxScaler(feature_range=(-1, 1))
    X_train_scaled = feature_scaler.fit_transform(X_train)
    X_test_scaled = feature_scaler.transform(X_test)
    
    target_scaler = MinMaxScaler(feature_range=(-1, 1))
    y_train_scaled = target_scaler.fit_transform(y_train.values.reshape(-1, 1)).flatten()
    
    n_features = X_train_scaled.shape[1]
    print(f"Using {n_features} features for RNN models")
    
    seq_length = 20
    X_train_seq, y_train_seq = create_sequences(X_train_scaled, seq_length)
    X_test_seq, y_test_seq = create_sequences(X_test_scaled, seq_length)
    
    y_train_seq_aligned = y_train_scaled[seq_length:seq_length + len(y_train_seq)]
    y_test_seq_aligned = target_scaler.transform(y_test.values[seq_length:seq_length + len(y_test_seq)].reshape(-1, 1)).flatten()
    
    val_split = int(0.15 * len(X_train_seq))
    X_train_seq_final = X_train_seq[:-val_split]
    y_train_seq_final = y_train_seq_aligned[:-val_split]
    X_val_seq = X_train_seq[-val_split:]
    y_val_seq = y_train_seq_aligned[-val_split:]
    
    # ==================== Train LSTM ====================
    print("\nTraining LSTM model...")
    lstm_model = LSTMPredictor(input_size=n_features, hidden_size=128, num_layers=3)
    lstm_model, lstm_target_scaler = train_pytorch_model(
        lstm_model, X_train_seq_final, y_train_seq_final, 
        X_val_seq, y_val_seq, epochs=200, lr=0.001
    )
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lstm_model.eval()
    with torch.no_grad():
        X_test_tensor = torch.FloatTensor(X_test_seq).to(device)
        lstm_pred_scaled = lstm_model(X_test_tensor).cpu().numpy()
        lstm_pred = lstm_target_scaler.inverse_transform(lstm_pred_scaled.reshape(-1, 1)).flatten()
    
    lstm_predictions_full = np.full(len(X_test), np.nan)
    lstm_predictions_full[seq_length:seq_length + len(lstm_pred)] = lstm_pred
    
    # ==================== Train GRU ====================
    print("\nTraining GRU model...")
    gru_model = GRUPredictor(input_size=n_features, hidden_size=128, num_layers=3)
    gru_model, gru_target_scaler = train_pytorch_model(
        gru_model, X_train_seq_final, y_train_seq_final,
        X_val_seq, y_val_seq, epochs=200, lr=0.001
    )
    
    with torch.no_grad():
        gru_pred_scaled = gru_model(X_test_tensor).cpu().numpy()
        gru_pred = gru_target_scaler.inverse_transform(gru_pred_scaled.reshape(-1, 1)).flatten()
    
    gru_predictions_full = np.full(len(X_test), np.nan)
    gru_predictions_full[seq_length:seq_length + len(gru_pred)] = gru_pred
    
    # ==================== Train Multi-step LSTM ====================
    print("\nTraining Multi-step LSTM model...")
    
    input_steps = 20
    output_steps = HORIZON_STEPS
    
    X_train_multi, y_train_multi = create_multi_step_sequences_scaled(
        X_train_scaled, y_train_scaled, input_steps, output_steps
    )
    X_test_multi, y_test_multi = create_multi_step_sequences_scaled(
        X_test_scaled, target_scaler.transform(y_test.values.reshape(-1, 1)).flatten(), 
        input_steps, output_steps
    )
    
    if len(X_train_multi) > 0:
        val_split_multi = int(0.15 * len(X_train_multi))
        X_train_multi_final = X_train_multi[:-val_split_multi]
        y_train_multi_final = y_train_multi[:-val_split_multi]
        X_val_multi = X_train_multi[-val_split_multi:]
        y_val_multi = y_train_multi[-val_split_multi:]
        
        multi_lstm = ImprovedMultiStepLSTM(
            input_size=n_features, hidden_size=256, num_layers=3, 
            output_steps=output_steps, dropout=0.3
        )
        
        multi_lstm, multi_feature_scaler, multi_target_scaler = train_multi_step_model(
            multi_lstm, X_train_multi_final, y_train_multi_final,
            X_val_multi, y_val_multi, epochs=300, lr=0.0005
        )
        
        multi_lstm.eval()
        with torch.no_grad():
            X_test_multi_t = torch.FloatTensor(X_test_multi).to(device)
            multi_pred_scaled = multi_lstm(X_test_multi_t).cpu().numpy()
            multi_pred_last_scaled = multi_pred_scaled[:, -1]
            multi_pred_last = multi_target_scaler.inverse_transform(
                multi_pred_last_scaled.reshape(-1, 1)
            ).flatten()
        
        multi_predictions_full = np.full(len(X_test), np.nan)
        start_idx = input_steps + output_steps - 1
        end_idx = start_idx + len(multi_pred_last)
        if end_idx <= len(multi_predictions_full):
            multi_predictions_full[start_idx:end_idx] = multi_pred_last
        models["multi_step_lstm_v1"] = multi_lstm
    else:
        print("Warning: Not enough data for multi-step LSTM")
        multi_predictions_full = np.full(len(X_test), np.nan)
    
    # Add deep learning models
    models["lstm_v1"] = lstm_model
    models["gru_v1"] = gru_model

    all_predictions: dict[str, np.ndarray] = {}
    metrics: dict[str, dict] = {}
    trained_models = {}

    # Evaluate baselines
    print("\nEvaluating baselines...")
    for name, pred in baseline_predictions.items():
        all_predictions[name] = np.asarray(pred, dtype=float)
        metrics[name] = regression_metrics(y_test, pred)
        metrics[name]["model_type"] = "baseline"
        print(f"{name}: MAE = {metrics[name]['mae']:.4f}")

    # Train and evaluate models
    print("\nTraining and evaluating all models...")
    for name, model in models.items():
        if name == "lstm_v1":
            pred = lstm_predictions_full
        elif name == "gru_v1":
            pred = gru_predictions_full
        elif name == "multi_step_lstm_v1":
            pred = multi_predictions_full
        else:
            print(f"Training {name}...")
            model.fit(X_train, y_train)
            pred = model.predict(X_test)
        
        all_predictions[name] = pred
        
        mask = ~np.isnan(pred)
        if mask.sum() > 10:
            y_test_clean = y_test.iloc[mask].values if isinstance(y_test, pd.Series) else y_test[mask]
            pred_clean = pred[mask]
            metrics[name] = regression_metrics(y_test_clean, pred_clean)
            metrics[name]["model_type"] = type(model).__name__
            trained_models[name] = model
            print(f"{name}: MAE = {metrics[name]['mae']:.4f}, RMSE = {metrics[name]['rmse']:.4f}")
        else:
            print(f"Warning: {name} has insufficient valid predictions ({mask.sum()})")

    # Select best model
    deployable_names = [n for n in trained_models.keys() if n in metrics]
    if deployable_names:
        best_model_name = min(deployable_names, key=lambda n: metrics[n]["mae"])
        best_predictions = all_predictions[best_model_name]
        print(f"\n✓ Best model: {best_model_name} with MAE = {metrics[best_model_name]['mae']:.4f}")
    else:
        print("Error: No models trained successfully!")
        return {}

    # Risk thresholds
    risk_thresholds = {
        "warning": float(np.quantile(y_train, 0.70)),
        "high": float(np.quantile(y_train, 0.90)),
        "critical": float(np.quantile(y_train, 0.97)),
    }

    # Save outputs
    OUTPUT_DIR.mkdir(exist_ok=True)
    MODEL_DIR.mkdir(exist_ok=True)
    
    model_bundle = {
        "model": trained_models.get(best_model_name),
        "trained_models": trained_models,
        "feature_columns": FEATURE_COLUMNS,
        "risk_thresholds": risk_thresholds,
        "target": TARGET_COL,
        "forecast_horizon_steps": HORIZON_STEPS,
        "forecast_horizon_minutes": HORIZON_MINUTES,
        "model_version": best_model_name,
        "lab_version": MODEL_VERSION,
        "training_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "metrics_by_model": metrics,
        "feature_scaler": feature_scaler,
        "target_scaler": target_scaler,
        "sequence_length": seq_length,
        "n_features": n_features
    }
    joblib.dump(model_bundle, MODEL_BUNDLE_PATH)
    
    print(f"\n✓ Model saved to {MODEL_BUNDLE_PATH}")
    return metrics

if __name__ == "__main__":
    train_forecasting_models()