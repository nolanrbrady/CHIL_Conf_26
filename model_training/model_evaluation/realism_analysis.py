
import pandas as pd
import torch
import numpy as np
from ff_model import FFModel
from bayesian_model import BayesianModel
import matplotlib.pyplot as plt
import joblib
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.stattools import acf, ccf
import warnings

# --- Setup ---
warnings.filterwarnings("ignore", category=FutureWarning)
device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
torch.manual_seed(42)

# --- Configuration ---
MODEL_INCLUDES_MONTHS_SINCE_BL_AS_FEATURE = True
SUBJECT_ID_COL = 'subject_id'
TIME_COL = 'months_since_bl'
TIME_DELTA_COL = 'time_delta'
MODEL_TYPE = 'Bayesian'
STANDARD_NUM_BINARY_OUTPUTS = 11

# --- Analysis Configuration ---
# Key continuous variables to analyze for temporal properties
KEY_VARIABLES_FOR_ACF = ['TRABSCOR', 'WholeBrain', 'Ventricles', 'Hippocampus']
# Key pairs of variables for cross-correlation analysis
KEY_PAIRS_FOR_CCF = [('WholeBrain', 'Ventricles'), ('TRABSCOR', 'Hippocampus')]
MAX_LAGS = 10  # Maximum lags to calculate for ACF/CCF

# --- Data Loading and Preprocessing (Identical to rollout_evaluation.py) ---
X_val_df = pd.read_csv('../X_val.csv')
X_val_df = X_val_df[X_val_df[TIME_DELTA_COL] >= 0]
X_val_df_unique_visits = X_val_df.drop_duplicates(subset=[SUBJECT_ID_COL, TIME_COL], keep='first').copy()

if TIME_COL not in X_val_df.columns:
    raise ValueError(f"Critical Error: The expected time column '{TIME_COL}' was not found in X_val.csv.")
if TIME_DELTA_COL not in X_val_df.columns:
    raise ValueError(f"Critical Error: The expected time delta column '{TIME_DELTA_COL}' was not found in X_val.csv.")

if MODEL_INCLUDES_MONTHS_SINCE_BL_AS_FEATURE:
    model_input_feature_names_actual = [col for col in X_val_df.columns if col not in [SUBJECT_ID_COL]]
else:
    model_input_feature_names_actual = [col for col in X_val_df.columns if col not in [SUBJECT_ID_COL, TIME_COL]]

action_feature_names = [col for col in model_input_feature_names_actual if col.endswith('_active')]
features_constituting_FCT = [col for col in model_input_feature_names_actual if col != TIME_DELTA_COL]
model_target_feature_names = [col for col in features_constituting_FCT if col not in action_feature_names]

model_input_size_derived = len(model_input_feature_names_actual)
model_target_size_derived = len(model_target_feature_names)
num_binary_outputs_for_model_init = STANDARD_NUM_BINARY_OUTPUTS
num_continuous_outputs_for_model_init = model_target_size_derived - num_binary_outputs_for_model_init

print("--- Model & Data Setup ---")
print(f"Model Input Features: {model_input_size_derived}")
print(f"Model Target Features: {model_target_size_derived}")
print(f"Continuous/Binary Outputs: {num_continuous_outputs_for_model_init}/{num_binary_outputs_for_model_init}")
print("--------------------------")

# --- Model Loading (Identical to rollout_evaluation.py) ---
if MODEL_TYPE == 'Bayesian':
    model = BayesianModel(input_size=model_input_size_derived,
                          num_continuous_outputs=num_continuous_outputs_for_model_init,
                          num_binary_outputs=num_binary_outputs_for_model_init).to(device)
    state_dict = torch.load('../best_bayesian_model.pth', map_location='cpu')
    for key in state_dict:
        if state_dict[key].dtype == torch.float64:
            state_dict[key] = state_dict[key].float()
    model.load_state_dict(state_dict)
    print("Loaded BayesianModel from '../best_bayesian_model.pth'")
else:
    raise ValueError(f"Unsupported MODEL_TYPE: {MODEL_TYPE}. This script is configured for 'Bayesian'.")
model.eval()

# --- Scaler Loading (Identical to rollout_evaluation.py) ---
try:
    scaler_X = joblib.load('../scaler_X.joblib')
    scaler_y = joblib.load('../scaler_y.joblib')
    print("Scalers loaded successfully.")
except Exception as e:
    print(f"Warning: Could not load scalers: {e}. Analysis will use scaled values.")
    scaler_X, scaler_y = None, None

# --- Trajectory Generation and Data Collection ---
subjects = X_val_df[SUBJECT_ID_COL].unique()

# Dictionaries to store ACF/CCF results
acf_results = {'true': {var: [] for var in KEY_VARIABLES_FOR_ACF}, 'pred': {var: [] for var in KEY_VARIABLES_FOR_ACF}}
ccf_results = {'true': {pair: [] for pair in KEY_PAIRS_FOR_CCF}, 'pred': {pair: [] for pair in KEY_PAIRS_FOR_CCF}}

for subject in subjects:
    subject_true_data_df = X_val_df_unique_visits[X_val_df_unique_visits[SUBJECT_ID_COL] == subject].sort_values(by=TIME_COL).reset_index(drop=True)

    if len(subject_true_data_df) < 2:
        continue

    # --- Trajectory Generation (Identical to rollout_evaluation.py) ---
    predicted_states_list_of_dicts = []
    current_FCT_values_np = subject_true_data_df.loc[0, features_constituting_FCT].values
    current_time_val = subject_true_data_df.loc[0, TIME_COL]
    initial_state_dict = dict(zip(features_constituting_FCT, current_FCT_values_np))
    initial_state_dict[TIME_COL] = current_time_val
    predicted_states_list_of_dicts.append(initial_state_dict)

    for k in range(len(subject_true_data_df) - 1):
        time_delta_for_input = subject_true_data_df.loc[k+1, TIME_COL] - subject_true_data_df.loc[k, TIME_COL]
        if time_delta_for_input <= 0: time_delta_for_input = 1.0
        
        current_FCT_dict = dict(zip(features_constituting_FCT, current_FCT_values_np))
        model_input_features_dict = current_FCT_dict.copy()
        model_input_features_dict[TIME_DELTA_COL] = time_delta_for_input
        model_input_list = [model_input_features_dict[feature_name] for feature_name in model_input_feature_names_actual]
        model_input_tensor = torch.tensor([model_input_list], dtype=torch.float32).to(device)

        with torch.no_grad():
            continuous_preds_tensor, binary_logits = model(model_input_tensor)
            binary_preds_tensor = torch.sigmoid(binary_logits)
            continuous_preds_np = continuous_preds_tensor.cpu().numpy()[0]
            binary_preds_np = binary_preds_tensor.cpu().numpy()[0]
            predicted_target_features_np = np.concatenate((continuous_preds_np, binary_preds_np))

        next_FCT_values_dict = {}
        for i, feature_name in enumerate(model_target_feature_names):
            next_FCT_values_dict[feature_name] = predicted_target_features_np[i]
        
        true_next_action_values = subject_true_data_df.loc[k+1, action_feature_names]
        for feature_name in action_feature_names:
            next_FCT_values_dict[feature_name] = true_next_action_values[feature_name]
        
        current_FCT_values_np = np.array([next_FCT_values_dict[fname] for fname in features_constituting_FCT])
        current_time_val = subject_true_data_df.loc[k+1, TIME_COL]
        
        state_to_store = next_FCT_values_dict.copy()
        state_to_store[TIME_COL] = current_time_val
        predicted_states_list_of_dicts.append(state_to_store)

    predicted_trajectory_df = pd.DataFrame(predicted_states_list_of_dicts)
    
    # --- Unscaling (Corrected Logic) ---
    unscaled_subject_true_data_df = subject_true_data_df.copy()
    unscaled_predicted_trajectory_df = predicted_trajectory_df.copy()

    if scaler_X:
        print("--- Unscaling True Trajectory (using scaler_X) ---")
        # For the true trajectory, all relevant columns were scaled by scaler_X.
        if hasattr(scaler_X, 'feature_names_in_'):
            scaler_X_known_features = list(scaler_X.feature_names_in_)
            true_cols_to_unscale = [col for col in scaler_X_known_features if col in unscaled_subject_true_data_df.columns]
            
            if true_cols_to_unscale:
                missing_for_scaler_X_input = [col for col in scaler_X_known_features if col not in unscaled_subject_true_data_df.columns]

                if missing_for_scaler_X_input:
                    print(f"Warning: Could not prepare input for scaler_X on true trajectory. Missing columns: {missing_for_scaler_X_input}")
                else:
                    true_data_for_input = unscaled_subject_true_data_df[scaler_X_known_features].values
                    unscaled_output_np = scaler_X.inverse_transform(true_data_for_input)
                    unscaled_output_df = pd.DataFrame(unscaled_output_np, columns=scaler_X_known_features, index=unscaled_subject_true_data_df.index)
                    unscaled_subject_true_data_df[true_cols_to_unscale] = unscaled_output_df[true_cols_to_unscale]
                    print(f"Unscaled {len(true_cols_to_unscale)} columns in true trajectory using scaler_X.")
        else:
            print("Warning: scaler_X loaded but 'feature_names_in_' attribute is missing. Cannot reliably unscale true trajectory.")

    if scaler_y and scaler_X:
        print("\n--- Unscaling Predicted Trajectory (using scaler_y for targets, scaler_X for actions) ---")
        # For the predicted trajectory, target features are scaled by scaler_y, and action features by scaler_X.
        
        # 1. Unscale target features with scaler_y
        if hasattr(scaler_y, 'feature_names_in_'):
            scaler_y_known_features = list(scaler_y.feature_names_in_)
            pred_y_cols = [col for col in model_target_feature_names if col in scaler_y_known_features]

            if pred_y_cols:
                missing_for_scaler_y_input = [col for col in scaler_y_known_features if col not in unscaled_predicted_trajectory_df.columns]

                if missing_for_scaler_y_input:
                    print(f"Warning: Could not prepare input for scaler_y on predicted trajectory. Missing columns: {missing_for_scaler_y_input}")
                else:
                    pred_data_for_input = unscaled_predicted_trajectory_df[scaler_y_known_features].values
                    unscaled_output_np = scaler_y.inverse_transform(pred_data_for_input)
                    unscaled_output_df = pd.DataFrame(unscaled_output_np, columns=scaler_y_known_features, index=unscaled_predicted_trajectory_df.index)
                    unscaled_predicted_trajectory_df[pred_y_cols] = unscaled_output_df[pred_y_cols]
                    print(f"Unscaled {len(pred_y_cols)} target columns in predicted trajectory using scaler_y.")
        else:
            print("Warning: scaler_y loaded but 'feature_names_in_' attribute is missing. Cannot reliably unscale predicted trajectory targets.")

        # 2. Unscale action features with scaler_X
        if hasattr(scaler_X, 'feature_names_in_'):
            scaler_X_known_features = list(scaler_X.feature_names_in_)
            pred_x_cols = [col for col in action_feature_names if col in scaler_X_known_features]

            if pred_x_cols:
                missing_for_scaler_X_input = [col for col in scaler_X_known_features if col not in unscaled_predicted_trajectory_df.columns]

                if missing_for_scaler_X_input:
                    print(f"Warning: Could not prepare input for scaler_X on predicted trajectory actions. Missing columns: {missing_for_scaler_X_input}")
                else:
                    pred_data_for_input = unscaled_predicted_trajectory_df[scaler_X_known_features].values
                    unscaled_output_np = scaler_X.inverse_transform(pred_data_for_input)
                    unscaled_output_df = pd.DataFrame(unscaled_output_np, columns=scaler_X_known_features, index=unscaled_predicted_trajectory_df.index)
                    # Only update the action columns, as target columns were handled by scaler_y
                    unscaled_predicted_trajectory_df[pred_x_cols] = unscaled_output_df[pred_x_cols]
                    print(f"Unscaled {len(pred_x_cols)} action columns in predicted trajectory using scaler_X.")
        else:
            print("Warning: scaler_X loaded but 'feature_names_in_' attribute is missing. Cannot reliably unscale predicted trajectory actions.")

    if not scaler_X or not scaler_y:
        print("Scalers not loaded. Plotting with original (potentially scaled) values.")

    # Assign to names used by the rest of the script
    unscaled_true_df = unscaled_subject_true_data_df
    unscaled_pred_df = unscaled_predicted_trajectory_df

    # --- Collect ACF/CCF Data ---
    if len(unscaled_true_df) > MAX_LAGS:
        for var in KEY_VARIABLES_FOR_ACF:
            acf_results['true'][var].append(acf(unscaled_true_df[var], nlags=MAX_LAGS, fft=True))
            acf_results['pred'][var].append(acf(unscaled_pred_df[var], nlags=MAX_LAGS, fft=True))
        
        for pair in KEY_PAIRS_FOR_CCF:
            var1, var2 = pair
            ccf_results['true'][pair].append(ccf(unscaled_true_df[var1], unscaled_true_df[var2], adjusted=True, fft=True)[:MAX_LAGS*2+1])
            ccf_results['pred'][pair].append(ccf(unscaled_pred_df[var1], unscaled_pred_df[var2], adjusted=True, fft=True)[:MAX_LAGS*2+1])

# --- Analysis and Plotting ---
def plot_correlation_results(results_dict, title_prefix, x_label, y_label):
    for key, results in results_dict['true'].items():
        if not results: continue
        
        true_mean = np.mean(results, axis=0)
        true_se = np.std(results, axis=0) / np.sqrt(len(results))
        
        pred_mean = np.mean(results_dict['pred'][key], axis=0)
        pred_se = np.std(results_dict['pred'][key], axis=0) / np.sqrt(len(results_dict['pred'][key]))
        
        plt.figure(figsize=(10, 6))
        
        # Plot for True Data
        plt.plot(range(len(true_mean)), true_mean, 'o-', label='Real Data')
        plt.fill_between(range(len(true_mean)), true_mean - 1.96 * true_se, true_mean + 1.96 * true_se, alpha=0.2)
        
        # Plot for Synthetic Data
        plt.plot(range(len(pred_mean)), pred_mean, 'x--', label='Synthetic Data')
        plt.fill_between(range(len(pred_mean)), pred_mean - 1.96 * pred_se, pred_mean + 1.96 * pred_se, alpha=0.2)
        
        plt.title(f'{title_prefix}: {key}')
        plt.xlabel(x_label)
        plt.ylabel(y_label)
        plt.legend()
        plt.grid(True, linestyle=':')
        plt.show()

print("\n--- Temporal Correlation Analysis ---")
# Plot ACF results
plot_correlation_results(acf_results, "Autocorrelation (ACF)", "Lag", "Correlation")

# Plot CCF results
plot_correlation_results(ccf_results, "Cross-Correlation (CCF)", "Lag", "Correlation")

print("\nScript execution finished.")
