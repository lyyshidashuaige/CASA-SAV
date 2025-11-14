import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
from torch.nn.utils.rnn import pad_sequence
from sklearn.model_selection import StratifiedKFold

# read data
data = pd.read_csv("2015COV30.csv")

# Remove outliers
q_low = data['Biomass_obs'].quantile(0.01)
q_high = data['Biomass_obs'].quantile(0.99)
data = data[(data['Biomass_obs'] > 0) & (data['Biomass_obs'] >= q_low) & (data['Biomass_obs'] <= q_high)]

# Biomass stratification
bins = [0, 0.2, 0.4, 0.6, np.inf]
labels = [0, 1, 2, 3]
data['bio_stratum'] = pd.cut(data['Biomass_obs'], bins=bins, labels=labels, right=False)

# Define features and target variables
X = data[["FPAR", "SOL", "T1", "T2", "CHL_ai", "Z","Sal", "Turb", "Temp", "DO"]]
y = np.log1p(data["Biomass_obs"])

# data Preprocessing
def compute_normalization_stats(data, feature_cols):
    arr = data[feature_cols].values
    mean = arr.mean(axis=0)
    std = arr.std(axis=0) + 1e-6
    return mean, std

def prepare_data(data, sample_ids, mean, std):
    inputs_list, biomass_list = [], []
    sample_id_list = []
    mean = torch.tensor(mean, dtype=torch.float32)
    std = torch.tensor(std, dtype=torch.float32)
    for sample_id in sample_ids:
        sample_data = data[data["sample_id"] == sample_id]
        sample_inputs = torch.tensor(sample_data[["FPAR", "SOL", "T1", "T2", "CHL_ai", "Z", "Turb", "Sal", "DO"]].values, dtype=torch.float32)
        sample_inputs = (sample_inputs - mean) / std
        biomass_value = torch.tensor(sample_data["Biomass_obs"].values[0], dtype=torch.float32)
        inputs_list.append(sample_inputs)
        biomass_list.append(biomass_value)
        sample_id_list.append(sample_id)
    padded_inputs = pad_sequence(inputs_list, batch_first=True, padding_value=0.0)
    biomass_obs = torch.stack(biomass_list).view(-1, 1)
    mask = (padded_inputs.sum(dim=2) != 0).float()
    return padded_inputs, biomass_obs, mask, sample_id_list

# Piecewise weighted loss function
def get_sample_weights(biomass_obs, k=5):
    return 3.0 + k * biomass_obs.abs()


class ParamNet(nn.Module):
    def __init__(self, input_dim, hidden_dim=64):
        super().__init__()
        # k1
        self.k1_net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )
        
        # k2
        self.k2_net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )
        
        # b
        self.b_net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Tanh()
        )
        
        # n
        self.n_net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Tanh()
        )
        
        # l
        self.l_net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )
        
        # a
        self.a_net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )

        # mu
        self.mu_net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )
        
        # sigma
        self.sigma_net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Softplus()
        )
        
        # Initialize parameters
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.constant_(m.bias, 0.0)

    def forward(self, x):
        x0 = x[:, 0, :]
        # k1
        k1 = self.k2_net(x0) * 9.9 + 0.1
        # k2
        k2 = self.k3_net(x0) * 9.9 + 0.1
        # b
        b = self.b_net(x0) * 5
        # n
        n = self.n_net(x0) * 1
        # l
        l = self.l_net(x0) * 0.4 + 0.1
        # a
        a = self.a_net(x0) * 2 + 1

        mu = self.mu_net(x0)
        sigma = self.sigma_net(x0) + 1e-3  # incase = 0
        
        # Constrain ranges of mu and sigma
        ln_sal_min = np.log(1e-3)
        ln_sal_max = np.log(data['Sal'][data['Sal'] > 0].max())
        mu = torch.clamp(mu, min=ln_sal_min, max=np.log(10))
        sigma = torch.clamp(sigma, min=2, max=7)
        return k1, k2, b, n, l, a, mu, sigma

# -------------------------- PINN+MLP --------------------------
class PINN_MLP(nn.Module):
    def __init__(self, input_dim=8):
        super().__init__()
        self.param_net = ParamNet(input_dim=input_dim)

    def forward(self, inputs, mask, sample_ids=None, print_flag=False):
        # inputs: [batch, num_months, input_dim]
        FPAR = inputs[:, :, 0] * std[0] + mean[0]
        SOL = inputs[:, :, 1] * std[1] + mean[1]
        T1 = inputs[:, :, 2] * std[2] + mean[2]
        T2 = inputs[:, :, 3] * std[3] + mean[3]
        CHL_ai = inputs[:, :, 4] * std[4] + mean[4]
        Z = inputs[:, :, 5] * std[5] + mean[5]
        Sal = inputs[:, :, 7] * std[7] + mean[7]

        k1, k2, b, n, l, a, mu, sigma = self.param_net(inputs)
        
        # Add parameter smoothing constraints
        def smooth_param(param, min_val, max_val):
            return torch.clamp(param, min=min_val, max=max_val)
        
        k1 = smooth_param(k1, 0.1, 5.0)
        k2 = smooth_param(k2, 0.1, 5.0)
        b = smooth_param(b, -5.0, 5.0)
        n = smooth_param(n, -5, 5)
        l = smooth_param(l, 0.1, 1.0)
        a = smooth_param(a, 0.1, 5.0)
        # Log-normal distribution
        sal_clipped = torch.clamp(Sal, min=1e-6)
        sal_trans = a * torch.exp(-((torch.log(sal_clipped) - mu) ** 2) / (2 * sigma ** 2))
        sal_trans = torch.clamp(sal_trans, max=10)

        exponent = -(k1 * CHL_ai + b) * Z * l
        exponent = torch.clamp(exponent, min=-10, max=10)
        exp_term = torch.exp(exponent)
        monthly_biomass = (FPAR * SOL * T1 * T2 * 0.5 * exp_term * 0.389 * sal_trans) * mask
        total_biomass = k2 * torch.sum(monthly_biomass, dim=1, keepdim=True) + n
        total_biomass = torch.clamp(total_biomass, max=1.6)

        return total_biomass

# one fold
def train_one_fold(train_ids, val_ids, data, fold_idx, mean, std, max_epochs=6000):
    train_inputs, train_biomass, train_mask, train_sample_ids = prepare_data(data, train_ids, mean, std)
    val_inputs, val_biomass, val_mask, val_sample_ids = prepare_data(data, val_ids, mean, std)
    model = PINN_MLP(input_dim=train_inputs.shape[2])
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
    criterion = nn.MSELoss(reduction='none')
    train_losses = []
    val_losses = []
    best_val_loss = float('inf')
    patience = 1000
    counter = 0
    best_model_state = None
    best_params = None
    
    for epoch in range(max_epochs):
        model.train()
        optimizer.zero_grad()
        biomass_pred = model(train_inputs, train_mask, train_sample_ids, print_flag=False)
        
        # Retrieve intermediate variables for constraints
        with torch.no_grad():
            k1, k2, b, n, l, a, mu, sigma = model.param_net(train_inputs)
            CHL_ai = train_inputs[:, :, 4]
            Sal = train_inputs[:, :, 7]
            

            sal_clipped = torch.clamp(Sal, min=1e-6)

        # 1. k1 * CHL_ai + b > 0 constrain
        k1_chl_b = k1 * CHL_ai + b
        k1_chl_b_penalty = torch.relu(-k1_chl_b).mean()

        
        # Original loss term
        weights = get_sample_weights(train_biomass)
        neg_penalty = torch.relu(-biomass_pred).mean()
        mse_loss = (criterion(biomass_pred, train_biomass) * weights).mean()
        
        # Parameter regularization
        def param_regularization(model):
            reg_loss = 0
            for param in model.parameters():
                # L2regularization
                reg_loss += torch.mean(param ** 2)

                if hasattr(param, 'grad') and param.grad is not None:
                    reg_loss += torch.mean(param.grad ** 2)
            return reg_loss
        
        # Validation loss
        loss = mse_loss + 2 * neg_penalty + 0.2 * k1_chl_b_penalty + 0.01 * param_regularization(model)
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        train_losses.append(loss.item())
        
        model.eval()
        with torch.no_grad():
            val_pred = model(val_inputs, val_mask, val_sample_ids, print_flag=True)
            val_weights = get_sample_weights(val_biomass)
            val_neg_penalty = torch.relu(-val_pred).mean()
            
            # Physical constraints on validation set
            k1, k2, b, n, l, a, mu, sigma = model.param_net(val_inputs)
            CHL_ai = val_inputs[:, :, 4]
            Sal = val_inputs[:, :, 7]
            

            sal_clipped = torch.clamp(Sal, min=1e-6)
            sal_trans = a * torch.exp(-((torch.log(sal_clipped) - mu) ** 2) / (2 * sigma ** 2))
            
            # Constraint penalties on validation set
            k1_chl_b = k1 * CHL_ai + b
            val_k1_chl_b_penalty = torch.relu(-k1_chl_b).mean()
            
            # Validation loss
            val_loss = (criterion(val_pred, val_biomass) * val_weights).mean() + \
                      2 * val_neg_penalty + \
                      0.2 * val_k1_chl_b_penalty + \
                      0.01 * param_regularization(model)
            
            val_losses.append(val_loss.item())
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                counter = 0

                best_model_state = model.state_dict()

                with torch.no_grad():
                    example_input = torch.tensor(mean, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
                    k1, k2, b, n, l, a, mu, sigma = model.param_net(example_input)
                    best_params = {
                        'k1': k1.item(),
                        'k2': k2.item(),
                        'b': b.item(),
                        'n': n.item(),
                        'l': l.item(),
                        'a': a.item(),
                        'mu': mu.item(),
                        'sigma': sigma.item()
                    }
            else:
                counter += 1
                if counter >= patience:
                    print(f"Early stopping at epoch {epoch}")
                    break
                    
        if epoch % 200 == 0:
            print(f"Epoch {epoch} | Train Loss: {loss.item():.4f} | Val Loss: {val_loss.item():.4f}")
            

    model.load_state_dict(best_model_state)
    

    print(f"\nFold {fold_idx} best parameters：")
    for param_name, param_value in best_params.items():
        print(f"{param_name}: {param_value:.6f}")
    

    with torch.no_grad():
        train_pred = model(train_inputs, train_mask, train_sample_ids, print_flag=False)
        val_pred = model(val_inputs, val_mask, val_sample_ids, print_flag=True)
        train_pred_np = train_pred.numpy()
        train_obs_np = train_biomass.numpy()
        val_pred_np = val_pred.numpy()
        val_obs_np = val_biomass.numpy()


        
        train_mse = np.mean((train_obs_np - train_pred_np) ** 2)
        train_r2 = 1 - np.sum((train_obs_np - train_pred_np) ** 2) / np.sum((train_obs_np - np.mean(train_obs_np)) ** 2)
        val_mse = np.mean((val_obs_np - val_pred_np) ** 2)
        val_r2 = 1 - np.sum((val_obs_np - val_pred_np) ** 2) / np.sum((val_obs_np - np.mean(val_obs_np)) ** 2)
        
        print(f"Fold {fold_idx} Train MSE: {train_mse:.4f} | R²: {train_r2:.4f}")
        print(f"Fold {fold_idx} Val   MSE: {val_mse:.4f} | R²: {val_r2:.4f}")
        
        plt.plot(range(len(train_losses)), train_losses, label="Train Loss", color="blue")
        plt.plot(range(len(val_losses)), val_losses, label="Val Loss", color="orange")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title(f"Train vs Val Loss Fold {fold_idx}")
        plt.legend()
        plt.grid()
        plt.show()
        
        plt.figure(figsize=(8, 6))
        plt.scatter(train_obs_np, train_pred_np, alpha=0.5, label=f'Train (MSE: {train_mse:.4f} | R²: {train_r2:.3f})', color='blue')
        plt.scatter(val_obs_np, val_pred_np, alpha=0.7, label=f'Validation (MSE: {val_mse:.4f} | R²: {val_r2:.3f})', color='red')
        plt.plot([np.concatenate((train_obs_np, val_obs_np)).min(), np.concatenate((train_obs_np, val_obs_np)).max()],
                 [np.concatenate((train_obs_np, val_obs_np)).min(), np.concatenate((train_obs_np, val_obs_np)).max()],
                 'r--', label='Ideal Prediction')
        plt.xlabel("Observed Biomass")
        plt.ylabel("Predicted Biomass")
        plt.title(f"Fold {fold_idx} - Observed vs Predicted (Train & Validation)")
        plt.grid(True)
        plt.legend()
        plt.show()
        

    return val_r2, val_obs_np, val_pred_np

# main
if __name__ == "__main__":
    # Get stratification labels for each sample_id
    sample_id_stratum = data.groupby('sample_id')['bio_stratum'].first().values
    sample_ids = data['sample_id'].unique()
    feature_cols = ["FPAR", "SOL", "T1", "T2", "CHL_ai", "Z", "Turb", "Sal", "DO"]
    mean, std = compute_normalization_stats(data, feature_cols)
    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=100)
    r2_scores = []
    all_val_obs = []
    all_val_pred = []
    
    for fold, (train_idx, val_idx) in enumerate(skf.split(sample_ids, sample_id_stratum)):
        print(f"\n========= Fold {fold+1}/10 =========")
        train_ids = sample_ids[train_idx]
        val_ids = sample_ids[val_idx]
        r2, val_obs_np, val_pred_np = train_one_fold(train_ids, val_ids, data, fold+1, mean, std)
        r2_scores.append(r2)
        all_val_obs.append(val_obs_np)
        all_val_pred.append(val_pred_np)
        
    print("\n=========== Final Summary ===========")
    print(f"Average Validation R² across folds: {np.mean(r2_scores):.4f}")
    
    # Load and print best parameters for all folds
    print("\nbest parameters for all folds")
    all_params = []
    for fold in range(10):
        checkpoint = torch.load(f'best_model_fold_{fold+1}.pth')
        params = checkpoint['params']
        all_params.append(params)
        print(f"\nFold {fold+1} parameters：")
        for param_name, param_value in params.items():
            print(f"{param_name}: {param_value:.6f}")
    
    # Calculate the mean of each parameter
    print("\nthe mean of parameters for all folds")
    param_means = {}
    for param_name in all_params[0].keys():
        values = [p[param_name] for p in all_params]
        mean_value = np.mean(values)
        std_value = np.std(values)
        param_means[param_name] = (mean_value, std_value)
        print(f"{param_name}: {mean_value:.6f} ± {std_value:.6f}")




