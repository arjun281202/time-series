# save as ts_transformer_forecast.py or paste into a notebook cell
import math, time, random, os
from typing import Tuple, Dict, Any, List
import numpy as np
import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader, random_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error

# -------------------------
# 1) Synthetic dataset generator (multi-seasonal + trend + heteroscedastic noise)
# -------------------------
def generate_multiseasonal_series(n_points=6000, seed=42) -> np.ndarray:
    np.random.seed(seed)
    t = np.arange(n_points).astype(np.float32)
    # Multi-seasonal components with slowly-varying amplitudes & frequencies
    seasonal1 = (1.0 + 0.3*np.sin(2*np.pi*t/4000)) * (2.0*np.sin(2*np.pi*t/50.0 + 0.2*np.sin(0.0005*t)))
    seasonal2 = (0.5 + 0.2*np.cos(2*np.pi*t/200.0 + 0.1*np.sin(0.001*t))) * np.sin(2*np.pi*t/200.0)
    seasonal3 = 0.3 * np.sin(2*np.pi*t/7.0 + 0.01*t)  # short period
    amp = 1.0 + 0.5*np.sin(2*np.pi*t/3000.0)           # amplitude modulation (non-stationary)
    trend = 0.0001*(t**1.2) + 0.0005 * np.where(t>3000, (t-3000), 0) * 0.5  # mild changepoint
    base_noise_std = 0.3 + 0.00005*t
    noise = np.random.randn(n_points) * base_noise_std
    spikes = (np.random.rand(n_points) < 0.001) * (np.random.randn(n_points)*5.0)
    series = amp*(seasonal1 + seasonal2 + seasonal3) + trend + noise + spikes
    # normalize to zero mean, unit variance
    series = (series - series.mean()) / (series.std() + 1e-9)
    return series.astype(np.float32)

# -------------------------
# 2) Sliding-window Dataset
# -------------------------
class TimeSeriesDataset(Dataset):
    def __init__(self, series: np.ndarray, input_len: int, output_len: int):
        self.series = series
        self.input_len = input_len
        self.output_len = output_len
        self.indices = np.arange(len(series) - (input_len + output_len) + 1)
    def __len__(self): return len(self.indices)
    def __getitem__(self, idx):
        i = self.indices[idx]
        x = self.series[i : i + self.input_len]
        y = self.series[i + self.input_len : i + self.input_len + self.output_len]
        return torch.from_numpy(x).unsqueeze(-1), torch.from_numpy(y).unsqueeze(-1)

# -------------------------
# 3) Custom Multi-Head Attention (PyTorch tensor ops only)
# -------------------------
class MultiHeadAttentionCustom(nn.Module):
    """
    Implements scaled dot-product multi-head attention using only PyTorch tensor ops and Linear layers.
    Returns (output, attention_weights).
    """
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        self.W_q = nn.Linear(d_model, d_model, bias=False)
        self.W_k = nn.Linear(d_model, d_model, bias=False)
        self.W_v = nn.Linear(d_model, d_model, bias=False)
        self.W_o = nn.Linear(d_model, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor = None):
        # q,k,v: (B, seq_len, d_model)
        B, Tq, _ = q.shape
        _, Tk, _ = k.shape

        # Linear projections and reshape for multi-heads
        Q = self.W_q(q).view(B, Tq, self.n_heads, self.d_k).transpose(1,2)  # (B, heads, Tq, d_k)
        K = self.W_k(k).view(B, Tk, self.n_heads, self.d_k).transpose(1,2)  # (B, heads, Tk, d_k)
        V = self.W_v(v).view(B, Tk, self.n_heads, self.d_k).transpose(1,2)  # (B, heads, Tk, d_k)

        # Scaled dot-product
        scores = torch.matmul(Q, K.transpose(-2,-1)) / math.sqrt(self.d_k)  # (B, heads, Tq, Tk)
        if mask is not None:
            # mask expects broadcastable shape; True indicates positions to mask
            scores = scores.masked_fill(mask, float('-inf'))

        attn = torch.softmax(scores, dim=-1)  # (B, heads, Tq, Tk)
        attn = self.dropout(attn)
        out = torch.matmul(attn, V)  # (B, heads, Tq, d_k)
        out = out.transpose(1,2).contiguous().view(B, Tq, self.d_model)  # (B, Tq, d_model)
        out = self.W_o(out)
        return out, attn

# -------------------------
# 4) Minimal Transformer components (Encoder layer, Decoder layer, Positional encoding)
# -------------------------
class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 10000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))  # (1, max_len, d_model)
    def forward(self, x: torch.Tensor):
        # x: (B, seq_len, d_model)
        return x + self.pe[:, :x.size(1), :]

class TransformerEncoderLayerCustom(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int = 512, dropout: float = 0.1):
        super().__init__()
        self.self_attn = MultiHeadAttentionCustom(d_model, n_heads, dropout)
        self.ff = nn.Sequential(nn.Linear(d_model, d_ff), nn.ReLU(), nn.Linear(d_ff, d_model))
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
    def forward(self, x: torch.Tensor, src_mask: torch.Tensor = None):
        attn_out, attn_weights = self.self_attn(x, x, x, mask=src_mask)
        x = self.norm1(x + self.dropout(attn_out))
        ff_out = self.ff(x)
        x = self.norm2(x + self.dropout(ff_out))
        return x, attn_weights

class TransformerDecoderLayerCustom(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int = 512, dropout: float = 0.1):
        super().__init__()
        self.self_attn = MultiHeadAttentionCustom(d_model, n_heads, dropout)
        self.cross_attn = MultiHeadAttentionCustom(d_model, n_heads, dropout)
        self.ff = nn.Sequential(nn.Linear(d_model, d_ff), nn.ReLU(), nn.Linear(d_ff, d_model))
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
    def forward(self, x: torch.Tensor, enc_out: torch.Tensor, tgt_mask: torch.Tensor = None, memory_mask: torch.Tensor = None):
        self_attn_out, self_attn_w = self.self_attn(x, x, x, mask=tgt_mask)
        x = self.norm1(x + self.dropout(self_attn_out))
        cross_attn_out, cross_attn_w = self.cross_attn(x, enc_out, enc_out, mask=memory_mask)
        x = self.norm2(x + self.dropout(cross_attn_out))
        ff_out = self.ff(x)
        x = self.norm3(x + self.dropout(ff_out))
        return x, self_attn_w, cross_attn_w

# -------------------------
# 5) Transformer Forecast model (encoder-decoder with autoregressive decoder)
# -------------------------
class TransformerForecastModel(nn.Module):
    def __init__(self,
                 input_dim: int = 1,
                 d_model: int = 64,
                 n_heads: int = 4,
                 num_encoder_layers: int = 2,
                 num_decoder_layers: int = 2,
                 d_ff: int = 128,
                 dropout: float = 0.1,
                 max_len: int = 1000,
                 output_len: int = 24):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, d_model)
        self.pos_enc = PositionalEncoding(d_model, max_len=max_len)
        self.enc_layers = nn.ModuleList([TransformerEncoderLayerCustom(d_model, n_heads, d_ff, dropout)
                                         for _ in range(num_encoder_layers)])
        self.dec_input_proj = nn.Linear(1, d_model)  # scalar -> d_model
        self.dec_pos_enc = PositionalEncoding(d_model, max_len=max_len)
        self.dec_layers = nn.ModuleList([TransformerDecoderLayerCustom(d_model, n_heads, d_ff, dropout)
                                         for _ in range(num_decoder_layers)])
        self.output_head = nn.Linear(d_model, 1)
        self.d_model = d_model
        self.output_len = output_len

    def forward(self, src: torch.Tensor, tgt: torch.Tensor = None, teacher_forcing_ratio: float = 0.5):
        """
        src: (B, src_len, 1)
        tgt: (B, out_len, 1) optional (for teacher forcing during training)
        """
        B = src.size(0)
        # encoder
        src_emb = self.input_proj(src) * math.sqrt(self.d_model)
        src_emb = self.pos_enc(src_emb)
        enc = src_emb
        enc_attns = []
        for layer in self.enc_layers:
            enc, aw = layer(enc)
            enc_attns.append(aw.detach().cpu().numpy())

        # autoregressive decoding (token-by-token). We use decoder self-attention causal masks.
        outputs = []
        dec_self_attns = []
        dec_cross_attns = []

        # Start token - zero scalar (model learns offset); optionally you could set to last observed value
        prev_token = torch.zeros(B, 1, 1, device=src.device)

        for t in range(self.output_len):
            # Build decoder input sequence embedding from previous outputs (as tokens)
            if len(outputs) == 0:
                dec_token_emb = self.dec_input_proj(prev_token)
                dec_seq_emb = self.dec_pos_enc(dec_token_emb)
            else:
                prevs = torch.cat(outputs, dim=1)  # (B, t, 1)
                prevs_emb = self.dec_input_proj(prevs)
                prevs_emb = self.dec_pos_enc(prevs_emb)
                dec_token_emb = self.dec_input_proj(prev_token)
                dec_token_emb = self.dec_pos_enc(dec_token_emb)
                dec_seq_emb = torch.cat([prevs_emb, dec_token_emb], dim=1)

            # causal mask for decoder self-attention (True where to mask)
            sl = dec_seq_emb.size(1)
            causal_mask = torch.triu(torch.ones(sl, sl, dtype=torch.bool, device=src.device), diagonal=1).unsqueeze(0).unsqueeze(0)

            d = dec_seq_emb
            self_att_w, cross_att_w = None, None
            for layer in self.dec_layers:
                d, self_att_w, cross_att_w = layer(d, enc, tgt_mask=causal_mask, memory_mask=None)

            # project the last token to scalar prediction
            pred = self.output_head(d[:, -1, :].unsqueeze(1))  # (B, 1, 1)
            outputs.append(pred)
            dec_self_attns.append(self_att_w.detach().cpu().numpy())
            dec_cross_attns.append(cross_att_w.detach().cpu().numpy())
            # teacher forcing: optionally replace prev_token with ground truth if provided
            if (t < (tgt.size(1) if tgt is not None else 0)) and (tgt is not None) and (random.random() < teacher_forcing_ratio):
                prev_token = tgt[:, t:t+1, :].to(src.device)
            else:
                prev_token = pred.detach()

        outputs = torch.cat(outputs, dim=1)  # (B, out_len, 1)
        attn_dict = {'enc': enc_attns, 'dec_self': dec_self_attns, 'dec_cross': dec_cross_attns}
        return outputs, attn_dict

# -------------------------
# 6) Baselines: LSTM & AR (linear regression on lag features)
# -------------------------
class LSTMForecast(nn.Module):
    def __init__(self, input_dim: int = 1, hidden_dim: int = 64, num_layers: int = 2, output_len: int = 24):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True)
        self.fc = nn.Sequential(nn.Linear(hidden_dim, hidden_dim//2), nn.ReLU(), nn.Linear(hidden_dim//2, output_len))

    def forward(self, x: torch.Tensor):
        out, _ = self.lstm(x)
        h = out[:, -1, :]
        y = self.fc(h)
        return y.unsqueeze(-1)  # (B, out_len, 1)

def train_ar_regression(series: np.ndarray, input_len: int, output_len: int):
    X, Y = [], []
    n = len(series)
    for i in range(n - input_len - output_len + 1):
        X.append(series[i:i+input_len])
        Y.append(series[i+input_len:i+input_len+output_len])
    X = np.array(X); Y = np.array(Y)
    model = LinearRegression()
    model.fit(X, Y.reshape(len(Y), -1))
    return model, X, Y

# -------------------------
# 7) Training / Evaluation utilities
# -------------------------
def train_epoch(model, loader, opt, device, loss_fn=nn.MSELoss()):
    model.train()
    total = 0.0
    for xb, yb in loader:
        xb = xb.to(device); yb = yb.to(device)
        opt.zero_grad()
        if isinstance(model, TransformerForecastModel):
            preds, _ = model(xb, tgt=yb, teacher_forcing_ratio=0.5)
        else:
            preds = model(xb)
        loss = loss_fn(preds, yb)
        loss.backward()
        opt.step()
        total += loss.item() * xb.size(0)
    return total / len(loader.dataset)

def evaluate(model, loader, device):
    model.eval()
    preds_list, y_list = [], []
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device); yb = yb.to(device)
            if isinstance(model, TransformerForecastModel):
                preds, _ = model(xb, tgt=None, teacher_forcing_ratio=0.0)
            else:
                preds = model(xb)
            preds_list.append(preds.cpu().numpy()); y_list.append(yb.cpu().numpy())
    preds = np.concatenate(preds_list, axis=0)
    y = np.concatenate(y_list, axis=0)
    rmse = np.sqrt(mean_squared_error(y.reshape(-1), preds.reshape(-1)))
    mae = mean_absolute_error(y.reshape(-1), preds.reshape(-1))
    return rmse, mae, preds, y

# -------------------------
# 8) Example entrypoint: how to run a full experiment (short demo parameters included)
# -------------------------
def run_experiment(
    n_points=6000,
    input_len=256,
    output_len=24,
    batch_size=64,
    device_str='cpu',
    transformer_hp={'d_model':64, 'n_heads':4, 'enc_layers':2, 'dec_layers':2, 'lr':1e-3, 'epochs':8},
    lstm_hp={'hidden':128, 'lr':1e-3, 'epochs':8}
):
    device = torch.device(device_str)
    series = generate_multiseasonal_series(n_points)
    dataset = TimeSeriesDataset(series, input_len, output_len)
    train_size = int(len(dataset)*0.7)
    val_size = int(len(dataset)*0.15)
    test_size = len(dataset) - train_size - val_size
    train_ds, val_ds, test_ds = random_split(dataset, [train_size, val_size, test_size], generator=torch.Generator().manual_seed(0))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    # Transformer
    tf = TransformerForecastModel(
        input_dim=1,
        d_model=transformer_hp['d_model'],
        n_heads=transformer_hp['n_heads'],
        num_encoder_layers=transformer_hp['enc_layers'],
        num_decoder_layers=transformer_hp['dec_layers'],
        d_ff=transformer_hp.get('d_ff', 128),
        output_len=output_len
    ).to(device)
    opt_tf = torch.optim.Adam(tf.parameters(), lr=transformer_hp['lr'])
    best_val = 1e9
    best_state = None
    for ep in range(transformer_hp['epochs']):
        t0=time.time()
        train_loss = train_epoch(tf, train_loader, opt_tf, device)
        val_rmse, val_mae, _, _ = evaluate(tf, val_loader, device)
        print(f"[Transformer] Epoch {ep+1}/{transformer_hp['epochs']}: train_loss={train_loss:.6f}, val_rmse={val_rmse:.6f}, val_mae={val_mae:.6f}, time={time.time()-t0:.1f}s")
        if val_rmse < best_val:
            best_val = val_rmse
            best_state = {k: v.cpu() for k, v in tf.state_dict().items()}
    if best_state is not None:
        tf.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    test_rmse_tf, test_mae_tf, preds_tf, y_tf = evaluate(tf, test_loader, device)

    # LSTM baseline
    lstm = LSTMForecast(input_dim=1, hidden_dim=lstm_hp['hidden'], num_layers=2, output_len=output_len).to(device)
    opt_lstm = torch.optim.Adam(lstm.parameters(), lr=lstm_hp['lr'])
    for ep in range(lstm_hp['epochs']):
        tr_loss = train_epoch(lstm, train_loader, opt_lstm, device)
        vrmse, vmae, _, _ = evaluate(lstm, val_loader, device)
        print(f"[LSTM] Epoch {ep+1}/{lstm_hp['epochs']}: train_loss={tr_loss:.6f}, val_rmse={vrmse:.6f}, val_mae={vmae:.6f}")
    test_rmse_lstm, test_mae_lstm, preds_lstm, y_lstm = evaluate(lstm, test_loader, device)

    # AR baseline (linear regression on lags)
    ar_model, X_all, Y_all = train_ar_regression(series, input_len, output_len)
    indices_all = np.arange(len(series) - (input_len + output_len) + 1)
    test_indices = indices_all[train_size+val_size: train_size+val_size + test_size]
    X_test = X_all[test_indices]; Y_test = Y_all[test_indices]
    preds_ar = ar_model.predict(X_test).reshape(X_test.shape[0], -1, 1)
    rmse_ar = np.sqrt(mean_squared_error(Y_test.reshape(-1), preds_ar.reshape(-1)))
    mae_ar = mean_absolute_error(Y_test.reshape(-1), preds_ar.reshape(-1))

    # Save outputs (states and a short report)
    out_dir = './ts_forecast_outputs'
    os.makedirs(out_dir, exist_ok=True)
    torch.save(tf.state_dict(), os.path.join(out_dir, 'transformer_best.pt'))
    torch.save(lstm.state_dict(), os.path.join(out_dir, 'lstm_baseline.pt'))
    report = (
        f"Transformer vs LSTM vs AR-linear (summary)\n"
        f"Dataset points: {n_points}\nInput len: {input_len}\nOutput len: {output_len}\n\n"
        f"Transformer: RMSE={test_rmse_tf:.6f}, MAE={test_mae_tf:.6f}\n"
        f"LSTM: RMSE={test_rmse_lstm:.6f}, MAE={test_mae_lstm:.6f}\n"
        f"AR-linear: RMSE={rmse_ar:.6f}, MAE={mae_ar:.6f}\n"
    )
    with open(os.path.join(out_dir, 'summary_report.txt'), 'w') as f:
        f.write(report)

    # returns all relevant objects for further analysis/plotting
    return {
        'series': series,
        'dataset': dataset,
        'train_loader': train_loader,
        'val_loader': val_loader,
        'test_loader': test_loader,
        'transformer': (tf, preds_tf, y_tf, test_rmse_tf, test_mae_tf),
        'lstm': (lstm, preds_lstm, y_lstm, test_rmse_lstm, test_mae_lstm),
        'ar_linear': (ar_model, preds_ar, Y_test, rmse_ar, mae_ar),
        'output_dir': out_dir
    }

# If run as script, you can call run_experiment with desired hyperparameters.
if __name__ == "__main__":
    # Example: 6000 points, 256 input, 24-step forecast
    results = run_experiment(
        n_points=6000,
        input_len=256,
        output_len=24,
        batch_size=64,
        device_str='cuda' if torch.cuda.is_available() else 'cpu',
        transformer_hp={'d_model':64, 'n_heads':4, 'enc_layers':2, 'dec_layers':2, 'lr':1e-3, 'epochs':12},
        lstm_hp={'hidden':128, 'lr':1e-3, 'epochs':12}
    )
    print("Run complete. Summary saved to:", results['output_dir'])
