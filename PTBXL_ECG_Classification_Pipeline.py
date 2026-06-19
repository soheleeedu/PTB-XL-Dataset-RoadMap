"""
================================================================================
PTB-XL মাল্টি-লেবেল ECG ক্লাসিফিকেশন: হাইব্রিড CNN-Transformer/Bi-LSTM পাইপলাইন
================================================================================
Q1 জার্নাল সাবমিশনের জন্য ডিজাইন করা সম্পূর্ণ end-to-end রিসার্চ পাইপলাইন।

এই স্ক্রিপ্টটি Google Colab-এ চালানোর জন্য তৈরি। প্রতিটি সেকশন স্বতন্ত্র Colab
সেলে কপি-পেস্ট করে চালাতে পারবেন, অথবা পুরো ফাইলটি একসাথে `python script.py`
দিয়েও রান করতে পারবেন।

মূল সংশোধনসমূহ (পূর্ববর্তী ভার্সনের তুলনায়):
  1. Preprocessing & caching আলাদা করা হয়েছে — প্রতি epoch-এ filtfilt রিপিট হবে না।
  2. `criterion` সংজ্ঞায়িত করার আগে ব্যবহারের বাগ ঠিক করা হয়েছে।
  3. `ReduceLROnPlateau(verbose=True)` — নতুন PyTorch-এ deprecated, সরানো হয়েছে।
  4. Optuna objective-এ এক epoch-এর বদলে যথেষ্ট epoch + pruning যুক্ত করা হয়েছে।
  5. Sampling-rate মিসম্যাচ (100Hz vs 500Hz) resample করে ঠিক করা হয়েছে।
  6. Corrupted/মিসিং ফাইল silent থাকবে না — লগ ফাইলে রেকর্ড থাকবে।
  7. Ablation study-তে যথেষ্ট epoch + early stopping (আগে মাত্র ২ epoch ছিল)।
  8. ফাইনাল মডেল ট্রেইনিং ৩০ epoch + early stopping (আগে মাত্র ৩ epoch ছিল)।
  9. Stratified train/val/test-এ class distribution চেক ও রিপোর্ট যুক্ত হয়েছে।
  10. Reproducibility-র জন্য সব জায়গায় random seed ফিক্স করা হয়েছে।
  11. Multi-label XAI saliency — argmax-এর বদলে প্রতিটা positive label কভার করে।
  12. Fairness analysis-এ accuracy-র পাশাপাশি group-wise AUC/F1 যুক্ত হয়েছে।
  13. সব রেজাল্ট (মডেল ওয়েট, মেট্রিক্স, প্লট, রিপোর্ট) ডিস্কে সেভ হয় reproducibility-র
      জন্য, যা রিভিউয়ারদের কাছে সরাসরি প্রমাণ হিসেবে দেখানো যাবে।

================================================================================
"""

# %% [Cell 0] ===================================================================
# কোলাবে প্রথমবার চালালে প্রয়োজনীয় প্যাকেজ ইনস্টল করুন (একবারই, তারপর কমেন্ট করে দিন)
# ================================================================================
# !pip install -q mne optuna tqdm

# %% [Cell 1] ===================================================================
# (অপশনাল) Google Drive মাউন্ট — যদি আপনার EDF ফাইলগুলো Drive-এ থাকে
# ================================================================================
# from google.colab import drive
# drive.mount('/content/drive')
# এরপর নিচের CONFIG সেকশনে EDF_DIRECTORY = "/content/drive/MyDrive/আপনার_ফোল্ডার"

# %% [Cell 2] ===================================================================
# ইম্পোর্ট ও গ্লোবাল সেটিংস
# ================================================================================
import os
import math
import json
import random
import warnings
from datetime import datetime

import mne
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import signal
from scipy.stats import ttest_ind
from tqdm.auto import tqdm

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau

from sklearn.metrics import (
    roc_auc_score, f1_score, hamming_loss, classification_report,
    precision_score, recall_score
)
import optuna

# কনসোল ক্লিন রাখার জন্য ওয়ার্নিং ফিল্টার
mne.set_log_level('WARNING')
optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings("ignore", category=UserWarning)


# ----------------------------------------------------------------------------
# REPRODUCIBILITY: রিভিউয়াররা সবচেয়ে বেশি যা চেক করেন তার একটি হলো reproducibility।
# সব random seed ফিক্স করা হলো।
# ----------------------------------------------------------------------------
def set_global_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

SEED = 42
set_global_seed(SEED)


# ----------------------------------------------------------------------------
# CONFIG: সব হাইপারপ্যারামিটার ও পাথ এক জায়গায় — রিভিউয়ারের জন্য transparency
# ----------------------------------------------------------------------------
class CFG:
    # --- পাথ সেটিংস (Colab ডিফল্ট: রানটাইমে আপলোড করা ফাইল /content/-এ থাকে) ---
    METADATA_FILE   = "/content/Cleaned_Meta_with_One_Hot_Encoding_Labels.csv"
    EDF_DIRECTORY   = "/content/ptbxl_edf/"          # EDF ফাইলগুলো এখানে আপলোড/মাউন্ট করুন
    CACHE_DIRECTORY = "/content/cache_npy/"           # প্রিপ্রসেসড ডেটার ক্যাশ
    OUTPUT_DIRECTORY = "/content/results/"             # সব রেজাল্ট, মডেল, প্লট এখানে সেভ হবে

    # --- সিগন্যাল প্রসেসিং ---
    TARGET_SFREQ   = 500          # PTB-XL এর হাই-রেজোলিউশন ভার্সন 500Hz
    TARGET_LENGTH  = 5000         # 10 সেকেন্ড @ 500Hz
    STANDARD_LEADS = ['I', 'II', 'III', 'AVR', 'AVL', 'AVF',
                       'V1', 'V2', 'V3', 'V4', 'V5', 'V6']
    LABEL_COLS     = ['NORM', 'MI', 'STTC', 'CD', 'HYP']

    # --- ট্রেইনিং ---
    BATCH_SIZE       = 64
    N_OPTUNA_TRIALS  = 20          # হাইপারপ্যারামিটার সার্চের জন্য ট্রায়াল সংখ্যা
    OPTUNA_EPOCHS    = 8           # প্রতি ট্রায়ালে এপোক (1 epoch দিয়ে signal পাওয়া যায় না)
    ABLATION_MAX_EPOCHS = 30
    FINAL_MAX_EPOCHS    = 30
    EARLY_STOP_PATIENCE  = 6        # এই কয় epoch ধরে val AUC না বাড়লে থামবে
    NUM_WORKERS = 2

set_global_seed(SEED)
os.makedirs(CFG.CACHE_DIRECTORY, exist_ok=True)
os.makedirs(CFG.OUTPUT_DIRECTORY, exist_ok=True)


# =====================================================================
# ফেজ ১: ডাটা প্রিপারেশন, প্রিপ্রসেসিং ও ক্যাশিং (Week 1–2)
# =====================================================================

def denoise_ecg(data, sampling_rate=500):
    """
    Bandpass (0.5–45 Hz) + Notch (50 Hz powerline) ফিল্টারিং।
    প্রতিটি চ্যানেলে স্বতন্ত্রভাবে zero-phase (filtfilt) ফিল্টার প্রয়োগ করা হয়
    যাতে কোনো phase distortion তৈরি না হয় — এটি ECG মরফোলজি বিশ্লেষণে
    গুরুত্বপূর্ণ (QRS অনপসেট/অফসেট টাইমিং সংরক্ষিত থাকে)।
    """
    nyq = 0.5 * sampling_rate
    low = 0.5 / nyq
    high = 45.0 / nyq
    b_band, a_band = signal.butter(4, [low, high], btype='band')

    w0 = 50.0 / nyq
    Q = 30.0
    b_notch, a_notch = signal.iirnotch(w0, Q)

    cleaned_data = np.zeros_like(data)
    for ch in range(data.shape[0]):
        filtered = signal.filtfilt(b_band, a_band, data[ch, :])
        cleaned_data[ch, :] = signal.filtfilt(b_notch, a_notch, filtered)
    return cleaned_data


def preprocess_and_cache(metadata_df, edf_dir_path, cache_dir,
                          target_length=CFG.TARGET_LENGTH,
                          standard_leads=CFG.STANDARD_LEADS,
                          target_sfreq=CFG.TARGET_SFREQ,
                          force_recompute=False):
    """
    প্রতিটি EDF ফাইল ১ বার পড়ে, resample + denoise করে, .npy ক্যাশে সেভ করে।
    ইতিমধ্যে cache করা ফাইল স্কিপ করা হয় (idempotent — বারবার চালালেও সমস্যা নেই)।
    এর ফলে training-এর সময় কোনো filtfilt/EDF-পড়া রিপিট হবে না।

    Returns
    -------
    failed_files : list of (file_name, error_message)
        কোন কোন ফাইল প্রসেস করা যায়নি তার সম্পূর্ণ লগ — silent failure এড়াতে।
    """
    os.makedirs(cache_dir, exist_ok=True)
    failed_files = []
    skipped, processed = 0, 0

    for _, row in tqdm(metadata_df.iterrows(), total=len(metadata_df),
                        desc="Preprocessing & Caching"):
        file_name = row['edf_file_name']
        cache_path = os.path.join(cache_dir, os.path.basename(file_name).replace('.edf', '.npy'))

        if os.path.exists(cache_path) and not force_recompute:
            skipped += 1
            continue

        file_path = os.path.join(edf_dir_path, file_name)
        final_data = np.zeros((12, target_length), dtype=np.float32)
        valid_lead_mask = np.zeros(12, dtype=bool)

        try:
            raw = mne.io.read_raw_edf(file_path, preload=True, verbose=False)

            # --- sampling-rate মিসম্যাচ হ্যান্ডলিং ---
            # PTB-XL-এ 100Hz ও 500Hz দুই ভ্যারিয়েন্ট থাকতে পারে; resample করে
            # সবসময় target_sfreq-এ আনা হচ্ছে যাতে সিগন্যাল ভুলভাবে stretch/compress না হয়
            if abs(raw.info['sfreq'] - target_sfreq) > 1e-6:
                raw.resample(target_sfreq)

            ch_names = [ch.upper() for ch in raw.ch_names]
            data = raw.get_data()

            for i, lead in enumerate(standard_leads):
                if lead in ch_names:
                    ch_idx = ch_names.index(lead)
                    lead_signal = data[ch_idx, :]
                    if len(lead_signal) < target_length:
                        final_data[i, :len(lead_signal)] = lead_signal
                    else:
                        final_data[i, :] = lead_signal[:target_length]
                    valid_lead_mask[i] = True

            if not valid_lead_mask.any():
                raise ValueError("কোনো স্ট্যান্ডার্ড লিড EDF ফাইলে পাওয়া যায়নি")

            final_data = denoise_ecg(final_data, sampling_rate=target_sfreq)
            processed += 1

        except Exception as e:
            failed_files.append((file_name, str(e)))
            # zero-padded ডেটা সেভ হবে কিন্তু লগে স্পষ্টভাবে রেকর্ড থাকবে

        np.save(cache_path, final_data)

    print(f"  -> ক্যাশিং সম্পন্ন: {processed} নতুন প্রসেস হয়েছে, "
          f"{skipped} আগে থেকেই ক্যাশ করা ছিল, {len(failed_files)} ব্যর্থ হয়েছে।")

    if failed_files:
        log_path = os.path.join(cache_dir, "failed_files.log")
        with open(log_path, "w", encoding="utf-8") as f:
            for fname, err in failed_files:
                f.write(f"{fname}\t{err}\n")
        print(f"  ⚠️  {len(failed_files)}টি ব্যর্থ ফাইলের তালিকা সেভ হয়েছে: {log_path}")
        print("     (এই স্যাম্পলগুলো zero-padded; ফলাফলে bias আনতে পারে— ম্যানুয়ালি যাচাই করুন)")

    return failed_files


class PTBXL_Cached_Dataset(Dataset):
    """
    ক্যাশ করা .npy ফাইল থেকে ডেটা লোড করে — কোনো filtfilt/EDF-read রিপিট হয় না।
    এটি training/validation/test সবক্ষেত্রে ব্যবহৃত হয়।
    """
    def __init__(self, metadata_df, cache_dir, label_cols=CFG.LABEL_COLS):
        self.df = metadata_df.reset_index(drop=True)
        self.cache_dir = cache_dir
        self.labels = self.df[label_cols].values.astype(np.float32)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        file_name = row['edf_file_name']
        cache_path = os.path.join(self.cache_dir, os.path.basename(file_name).replace('.edf', '.npy'))
        final_data = np.load(cache_path)
        return (torch.tensor(final_data, dtype=torch.float32),
                torch.tensor(self.labels[idx], dtype=torch.float32))


# =====================================================================
# ফেজ ২: ফিচার ও মডেল আর্কিটেকচার ডিজাইন (Week 3–5)
# =====================================================================

class PositionalEncoding(nn.Module):
    """ট্রান্সফর্মার এনকোডারের জন্য স্ট্যান্ডার্ড sinusoidal positional encoding।"""
    def __init__(self, d_model, max_len=1000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        # x shape: [Batch, Seq_Len, D_Model]
        x = x + self.pe[:, :x.size(1)]
        return x


class HybridECGModel(nn.Module):
    """
    1D-CNN ব্যাকবোন (spatial feature extractor) + Temporal head
    (Transformer / Bi-LSTM / CNN-only ablation ভ্যারিয়েন্ট)।
    """
    def __init__(self, model_type='Transformer', num_classes=5, dropout=0.3):
        super().__init__()
        self.model_type = model_type

        self.features = nn.Sequential(
            nn.Conv1d(12, 32, kernel_size=15, stride=2, padding=7),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2, 2),

            nn.Conv1d(32, 64, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2, 2)
        )

        if model_type == 'Bi-LSTM':
            self.temporal = nn.LSTM(input_size=64, hidden_size=64, num_layers=2,
                                     batch_first=True, bidirectional=True,
                                     dropout=dropout if dropout > 0 else 0.0)
            self.fc = nn.Linear(64 * 2, num_classes)
        elif model_type == 'Transformer':
            self.pos_encoder = PositionalEncoding(d_model=64, max_len=625)
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=64, nhead=4, dim_feedforward=128,
                dropout=dropout, batch_first=True
            )
            self.temporal = nn.TransformerEncoder(encoder_layer, num_layers=2)
            self.fc = nn.Linear(64, num_classes)
        elif model_type == 'CNN_Only':
            self.fc = nn.Linear(64, num_classes)
        else:
            raise ValueError(f"অজানা model_type: {model_type}")

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = self.features(x)  # (Batch, 64, 625)

        if self.model_type == 'CNN_Only':
            x = torch.mean(x, dim=2)
            return self.fc(self.dropout(x))

        x = x.permute(0, 2, 1)  # (Batch, 625, 64)

        if self.model_type == 'Bi-LSTM':
            out, _ = self.temporal(x)
            out = torch.mean(out, dim=1)
        else:  # Transformer
            x = self.pos_encoder(x)
            out = self.temporal(x)
            out = torch.mean(out, dim=1)

        return self.fc(self.dropout(out))


# =====================================================================
# ফেজ ৩: ট্রেইনিং, অপ্টিমাইজেশন ও অ্যাবলেশন স্টাডি (Week 6–8)
# =====================================================================

def train_one_epoch(model, dataloader, criterion, optimizer, device, desc="Training"):
    model.train()
    running_loss = 0.0
    pbar = tqdm(dataloader, desc=desc, leave=False)
    for sig, labels in pbar:
        sig, labels = sig.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(sig)
        loss = criterion(outputs, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)  # ট্রেনিং স্ট্যাবিলিটি
        optimizer.step()
        running_loss += loss.item() * sig.size(0)
        pbar.set_postfix({'loss': f"{loss.item():.4f}"})
    return running_loss / len(dataloader.dataset)


def evaluate_model(model, dataloader, device, desc="Evaluating"):
    model.eval()
    all_preds, all_targets = [], []
    with torch.no_grad():
        for sig, labels in tqdm(dataloader, desc=desc, leave=False):
            sig = sig.to(device)
            outputs = torch.sigmoid(model(sig))
            all_preds.append(outputs.cpu().numpy())
            all_targets.append(labels.numpy())
    return np.vstack(all_preds), np.vstack(all_targets)


def calculate_metrics(targets, preds_proba, threshold=0.5):
    preds_bin = (preds_proba > threshold).astype(int)
    auc_macro = roc_auc_score(targets, preds_proba, average='macro')
    f1_macro = f1_score(targets, preds_bin, average='macro', zero_division=0)
    h_loss = hamming_loss(targets, preds_bin)
    return auc_macro, f1_macro, h_loss


def run_training_with_early_stopping(model, train_loader, val_loader, criterion,
                                      optimizer, scheduler, device, max_epochs,
                                      patience, desc_prefix="", checkpoint_path=None):
    """
    Early stopping সহ সম্পূর্ণ ট্রেইনিং লুপ। val Macro-AUC ভিত্তিতে best checkpoint
    সেভ করা হয় এবং patience epoch ধরে উন্নতি না হলে থেমে যায়।
    এটি Optuna trial, ablation study এবং final training — সবক্ষেত্রে পুনঃব্যবহৃত হয়,
    যাতে কোনো অসামঞ্জস্যতা না থাকে (reviewer consistency)।

    Returns: history (dict of lists), best_val_auc, best_state_dict
    """
    best_val_auc = -np.inf
    best_state_dict = None
    epochs_no_improve = 0
    history = {'train_loss': [], 'val_auc': [], 'val_f1': [], 'val_hamming': []}

    for epoch in range(1, max_epochs + 1):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device,
                                      desc=f"{desc_prefix} Epoch {epoch}/{max_epochs}")
        val_preds, val_targets = evaluate_model(model, val_loader, device,
                                                  desc=f"{desc_prefix} Val {epoch}")
        val_auc, val_f1, val_hamming = calculate_metrics(val_targets, val_preds)
        scheduler.step(val_auc)

        history['train_loss'].append(train_loss)
        history['val_auc'].append(val_auc)
        history['val_f1'].append(val_f1)
        history['val_hamming'].append(val_hamming)

        current_lr = optimizer.param_groups[0]['lr']
        print(f"  [{desc_prefix}] Epoch {epoch:02d} | Train Loss: {train_loss:.4f} | "
              f"Val Macro-AUC: {val_auc:.4f} | Val F1: {val_f1:.4f} | LR: {current_lr:.2e}")

        if val_auc > best_val_auc:
            best_val_auc = val_auc
            best_state_dict = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
            if checkpoint_path:
                torch.save(best_state_dict, checkpoint_path)
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"  -> Early stopping: {patience} epoch ধরে Val-AUC উন্নতি হয়নি।")
                break

    return history, best_val_auc, best_state_dict


def objective(trial, train_loader, val_loader, pos_weight, device):
    """
    Optuna হাইপারপ্যারামিটার সার্চ। প্রতি ট্রায়ালে CFG.OPTUNA_EPOCHS এপোক ধরে
    ট্রেইন করা হয় (single-epoch evaluation noisy ও কার্যত মূল্যহীন, তাই বাড়ানো হয়েছে)।
    Optuna-র built-in pruner ব্যবহার করে অপ্রয়োজনীয় ট্রায়াল আগেই বন্ধ করা হয়
    যাতে কম্পিউট বাজেট বাঁচে।
    """
    lr = trial.suggest_float('lr', 1e-4, 1e-2, log=True)
    dropout = trial.suggest_float('dropout', 0.1, 0.5)
    weight_decay = trial.suggest_float('weight_decay', 1e-6, 1e-3, log=True)

    model = HybridECGModel(model_type='Transformer', dropout=dropout).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_auc = -np.inf
    for epoch in range(1, CFG.OPTUNA_EPOCHS + 1):
        _ = train_one_epoch(model, train_loader, criterion, optimizer, device,
                             desc=f"Trial {trial.number} Ep{epoch}")
        preds, targets = evaluate_model(model, val_loader, device, desc=f"Trial {trial.number} Val")
        auc_macro, _, _ = calculate_metrics(targets, preds)
        best_auc = max(best_auc, auc_macro)

        trial.report(auc_macro, epoch)
        if trial.should_prune():
            raise optuna.TrialPruned()

    return best_auc


# =====================================================================
# ফেজ ৪: ব্যাখ্যাযোগ্যতা (XAI) ও ত্রুটি বিশ্লেষণ (Week 9–10)
# =====================================================================

def generate_xai_saliency(model, dataset, device, idx, label_cols, output_dir):
    """
    মাল্টি-লেবেল saliency: argmax-এর বদলে প্রতিটি positive label-এর জন্য
    আলাদা gradient saliency হিসাব করা হয় (একজন patient-এর একাধিক condition
    থাকতে পারে — argmax শুধুই একটি ক্লাস বেছে নিলে বাকিগুলোর ব্যাখ্যা হারিয়ে যেত)।
    """
    model.eval()
    signal_tensor, label_tensor = dataset[idx]
    positive_classes = torch.nonzero(label_tensor > 0.5).flatten().tolist()

    if not positive_classes:
        # কোনো পজিটিভ লেবেল না থাকলে (pure normal না হলেও সম্ভব), মডেলের
        # predicted top class ব্যাখ্যা করা হবে — তবে এটি স্পষ্টভাবে নোট করা হচ্ছে
        with torch.no_grad():
            pred_logits = model(signal_tensor.unsqueeze(0).to(device))
        positive_classes = [torch.argmax(pred_logits, dim=1).item()]
        note = "(কোনো গ্রাউন্ড-ট্রুথ পজিটিভ লেবেল ছিল না; মডেলের সর্বোচ্চ-স্কোর ক্লাস দেখানো হলো)"
    else:
        note = ""

    n_classes_to_plot = len(positive_classes)
    fig, axes = plt.subplots(n_classes_to_plot, 1, figsize=(12, 4 * n_classes_to_plot), squeeze=False)

    for row_i, target_class in enumerate(positive_classes):
        sig_in = signal_tensor.clone().unsqueeze(0).to(device)
        sig_in.requires_grad_()

        output = model(sig_in)
        score = output[0, target_class]
        model.zero_grad()
        score.backward()

        saliency = sig_in.grad.detach().cpu().squeeze(0).numpy()
        heatmap = np.abs(saliency).mean(axis=0)

        ax = axes[row_i, 0]
        ax.plot(heatmap, color='darkblue', linewidth=1.2)
        ax.set_title(f"Saliency — Class: {label_cols[target_class]} {note}", fontsize=11, fontweight='bold')
        ax.set_xlabel("Time Steps (500 Hz)", fontsize=9)
        ax.set_ylabel("Gradient Importance", fontsize=9)
        ax.grid(True, linestyle='--', alpha=0.5)

    plt.tight_layout()
    save_path = os.path.join(output_dir, f'xai_saliency_sample_{idx}.png')
    plt.savefig(save_path, dpi=300)
    plt.close(fig)
    print(f"  -> XAI saliency প্লট সেভ হয়েছে: {save_path}")


def analyze_fairness_bias(meta_test_df, targets, preds_proba, label_cols, output_dir,
                           group_col='sex', group_labels=('Female', 'Male')):
    """
    জেন্ডার-ভিত্তিক ফেয়ারনেস বিশ্লেষণ। শুধু label-wise accuracy নয় — group-wise
    Macro-AUC ও Macro-F1 আলাদাভাবে রিপোর্ট করা হয়, কারণ class imbalance থাকলে
    accuracy একা বিভ্রান্তিকর হতে পারে (যেমন কোনো গ্রুপে negative বেশি থাকলে accuracy
    automatically বেশি দেখাবে, যা আসল fairness প্রতিফলিত করে না)।
    """
    print("\n--- ফেজ ৪.২: গ্রুপ-ভিত্তিক বায়াস ও ফেয়ারনেস অ্যানালাইসিস ---")
    preds_bin = (preds_proba > 0.5).astype(int)
    correct_matrix = (preds_bin == targets).astype(int)

    meta_test_df = meta_test_df.copy()
    meta_test_df['Model_Correctness'] = correct_matrix.mean(axis=1)

    group0_mask = (meta_test_df[group_col] == 0).values
    group1_mask = (meta_test_df[group_col] == 1).values

    results = {}
    for label, mask in zip(group_labels, [group0_mask, group1_mask]):
        if mask.sum() == 0:
            print(f"  ⚠️ গ্রুপ '{label}'-এ কোনো স্যাম্পল নেই — স্কিপ করা হলো।")
            continue
        grp_targets = targets[mask]
        grp_preds = preds_proba[mask]
        grp_preds_bin = preds_bin[mask]

        # AUC হিসাব করার জন্য প্রতি ক্লাসে অন্তত একটি পজিটিভ ও একটি নেগেটিভ থাকা লাগবে
        try:
            grp_auc = roc_auc_score(grp_targets, grp_preds, average='macro')
        except ValueError:
            grp_auc = np.nan  # ছোট গ্রুপে কোনো ক্লাসে সব-একই লেবেল হলে AUC সংজ্ঞায়িত নয়

        grp_f1 = f1_score(grp_targets, grp_preds_bin, average='macro', zero_division=0)
        grp_acc = correct_matrix[mask].mean()

        results[label] = {'AUC': grp_auc, 'F1': grp_f1, 'Accuracy': grp_acc, 'n': int(mask.sum())}
        print(f"  - {label} (n={mask.sum()}): Macro-AUC={grp_auc:.4f} | "
              f"Macro-F1={grp_f1:.4f} | Mean Accuracy={grp_acc:.4f}")

    # পরিসংখ্যানগত পরীক্ষা: per-sample accuracy-র উপর independent t-test
    g0_acc = meta_test_df.loc[group0_mask, 'Model_Correctness']
    g1_acc = meta_test_df.loc[group1_mask, 'Model_Correctness']
    if len(g0_acc) > 1 and len(g1_acc) > 1:
        t_stat, p_val = ttest_ind(g0_acc, g1_acc, equal_var=False)
        print(f"  - Independent T-Test (per-sample accuracy) p-value: {p_val:.4f}")
        if p_val < 0.05:
            print("  ⚠️ অ্যালার্ট: পরিসংখ্যানগতভাবে উল্লেখযোগ্য গ্রুপ-ভিত্তিক পার্থক্য বিদ্যমান।")
        else:
            print("  ✅ পরিসংখ্যানগতভাবে উল্লেখযোগ্য পার্থক্য পাওয়া যায়নি (p ≥ 0.05)।")
        results['t_test_p_value'] = float(p_val)
    else:
        print("  ⚠️ T-test চালানোর জন্য পর্যাপ্ত স্যাম্পল নেই।")

    save_path = os.path.join(output_dir, 'fairness_analysis_report.json')
    with open(save_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, default=str)
    print(f"  -> ফেয়ারনেস রিপোর্ট সেভ হয়েছে: {save_path}")

    return results


# =====================================================================
# ফেজ ৫: মূল পাইপলাইন এক্সিকিউশন (Week 11–12)
# =====================================================================

def main():
    run_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = os.path.join(CFG.OUTPUT_DIRECTORY, run_timestamp)
    os.makedirs(output_dir, exist_ok=True)
    print(f"সব আউটপুট সেভ হবে এখানে: {output_dir}\n")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"ডিভাইস: {device}")
    if device.type == 'cpu':
        print("  ⚠️ GPU পাওয়া যায়নি। Colab-এ Runtime > Change runtime type > GPU সিলেক্ট করুন।")

    # -----------------------------------------------------------------
    # ১. মেটাডেটা লোড ও স্ট্র্যাটিফাইড স্প্লিট
    # -----------------------------------------------------------------
    print("\n১. মেটাডেটা প্রিপারেশন এবং ডেটা স্প্লিট করা হচ্ছে...")
    if not os.path.exists(CFG.METADATA_FILE):
        raise FileNotFoundError(
            f"মেটাডেটা ফাইল পাওয়া যায়নি: {CFG.METADATA_FILE}\n"
            f"Colab-এ ফাইলটি আপলোড করুন বা CFG.METADATA_FILE পাথ ঠিক করুন।"
        )
    df = pd.read_csv(CFG.METADATA_FILE)

    required_cols = {'strat_fold', 'edf_file_name', 'sex', *CFG.LABEL_COLS}
    missing_cols = required_cols - set(df.columns)
    if missing_cols:
        raise ValueError(f"মেটাডেটা CSV-তে এই কলামগুলো অনুপস্থিত: {missing_cols}")

    train_df = df[df['strat_fold'] <= 8].copy()
    val_df = df[df['strat_fold'] == 9].copy()
    test_df = df[df['strat_fold'] == 10].copy()

    print(f"  -> Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")

    # ক্লাস ডিস্ট্রিবিউশন রিপোর্ট — রিভিউয়াররা প্রায়ই এটি দেখতে চান
    print("\n  ক্লাস ডিস্ট্রিবিউশন (পজিটিভ স্যাম্পল সংখ্যা):")
    dist_table = pd.DataFrame({
        'Train': train_df[CFG.LABEL_COLS].sum(),
        'Val': val_df[CFG.LABEL_COLS].sum(),
        'Test': test_df[CFG.LABEL_COLS].sum(),
    })
    print(dist_table.to_string())
    dist_table.to_csv(os.path.join(output_dir, 'class_distribution.csv'))

    # পজিটিভ ক্লাস ওয়েট (imbalanced multi-label-এর জন্য BCE pos_weight)
    train_labels = train_df[CFG.LABEL_COLS].values
    neg_counts = len(train_labels) - train_labels.sum(axis=0)
    pos_counts = train_labels.sum(axis=0)
    pos_weight = torch.tensor(neg_counts / (pos_counts + 1e-5), dtype=torch.float32)
    print(f"\n  -> পজিটিভ ক্লাস ওয়েট: {dict(zip(CFG.LABEL_COLS, pos_weight.tolist()))}")

    # -----------------------------------------------------------------
    # ২. প্রিপ্রসেসিং ও ক্যাশিং (একবারই হবে — পরের রানে স্কিপ হবে)
    # -----------------------------------------------------------------
    print("\n২. সিগন্যাল প্রিপ্রসেসিং ও ক্যাশিং শুরু হচ্ছে...")
    failed_files = preprocess_and_cache(df, CFG.EDF_DIRECTORY, CFG.CACHE_DIRECTORY)
    if len(failed_files) > 0.05 * len(df):
        print(f"  ⚠️⚠️ সতর্কতা: {len(failed_files)}/{len(df)} ({100*len(failed_files)/len(df):.1f}%) "
              f"ফাইল ব্যর্থ হয়েছে — EDF_DIRECTORY পাথ ঠিক আছে কিনা যাচাই করুন।")

    train_ds = PTBXL_Cached_Dataset(train_df, CFG.CACHE_DIRECTORY)
    val_ds = PTBXL_Cached_Dataset(val_df, CFG.CACHE_DIRECTORY)
    test_ds = PTBXL_Cached_Dataset(test_df, CFG.CACHE_DIRECTORY)

    train_loader = DataLoader(train_ds, batch_size=CFG.BATCH_SIZE, shuffle=True,
                               num_workers=CFG.NUM_WORKERS, persistent_workers=CFG.NUM_WORKERS > 0)
    val_loader = DataLoader(val_ds, batch_size=CFG.BATCH_SIZE, shuffle=False,
                             num_workers=CFG.NUM_WORKERS, persistent_workers=CFG.NUM_WORKERS > 0)
    test_loader = DataLoader(test_ds, batch_size=CFG.BATCH_SIZE, shuffle=False,
                              num_workers=CFG.NUM_WORKERS, persistent_workers=CFG.NUM_WORKERS > 0)

    pos_weight = pos_weight.to(device)

    # -----------------------------------------------------------------
    # ৩. Optuna হাইপারপ্যারামিটার অপ্টিমাইজেশন
    # -----------------------------------------------------------------
    print(f"\n৩. Optuna হাইপারপ্যারামিটার টিউনিং শুরু হচ্ছে "
          f"({CFG.N_OPTUNA_TRIALS} ট্রায়াল, প্রতিটি {CFG.OPTUNA_EPOCHS} epoch)...")
    sampler = optuna.samplers.TPESampler(seed=SEED)
    pruner = optuna.pruners.MedianPruner(n_warmup_steps=3)
    study = optuna.create_study(direction='maximize', sampler=sampler, pruner=pruner)
    study.optimize(
        lambda trial: objective(trial, train_loader, val_loader, pos_weight, device),
        n_trials=CFG.N_OPTUNA_TRIALS
    )
    best_params = study.best_params
    print(f"  -> বেস্ট হাইপারপ্যারামিটার: {best_params} | বেস্ট Val-AUC: {study.best_value:.4f}")

    with open(os.path.join(output_dir, 'optuna_best_params.json'), 'w') as f:
        json.dump({'best_params': best_params, 'best_value': study.best_value}, f, indent=2)

    # ট্রায়াল হিস্টোরি প্লট (পেপারে সাপ্লিমেন্টারি ফিগার হিসেবে ব্যবহারযোগ্য)
    try:
        fig = optuna.visualization.matplotlib.plot_optimization_history(study)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'optuna_optimization_history.png'), dpi=300)
        plt.close()
    except Exception as e:
        print(f"  (Optuna ভিজুয়ালাইজেশন স্কিপ করা হলো: {e})")

    # -----------------------------------------------------------------
    # ৪. অ্যাবলেশন স্টাডি — প্রতিটি আর্কিটেকচার কনভার্জেন্স পর্যন্ত ট্রেইন
    # -----------------------------------------------------------------
    print(f"\n৪. অ্যাবলেশন স্টাডি শুরু হচ্ছে (max {CFG.ABLATION_MAX_EPOCHS} epoch, "
          f"early-stop patience={CFG.EARLY_STOP_PATIENCE})...")
    ablation_summary = []
    architectures = ['CNN_Only', 'Bi-LSTM', 'Transformer']

    for arch in architectures:
        set_global_seed(SEED)  # প্রতিটি আর্কিটেকচার একই প্রাথমিক শর্তে শুরু করার জন্য
        model = HybridECGModel(model_type=arch, dropout=best_params.get('dropout', 0.3)).to(device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        optimizer = optim.Adam(model.parameters(), lr=best_params.get('lr', 0.001),
                                weight_decay=best_params.get('weight_decay', 0.0))
        scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=2)

        ckpt_path = os.path.join(output_dir, f'ablation_{arch}_best.pt')
        history, best_val_auc, best_state = run_training_with_early_stopping(
            model, train_loader, val_loader, criterion, optimizer, scheduler, device,
            max_epochs=CFG.ABLATION_MAX_EPOCHS, patience=CFG.EARLY_STOP_PATIENCE,
            desc_prefix=f"Ablation[{arch}]", checkpoint_path=ckpt_path
        )

        model.load_state_dict(best_state)  # বেস্ট চেকপয়েন্ট দিয়ে টেস্ট ইভ্যালুয়েশন
        test_preds, test_targets = evaluate_model(model, test_loader, device, desc=f"Test[{arch}]")
        auc, f1, h_loss = calculate_metrics(test_targets, test_preds)
        ablation_summary.append([arch, f"{auc:.4f}", f"{f1:.4f}", f"{h_loss:.4f}",
                                  len(history['train_loss'])])

    df_ablation_table = pd.DataFrame(
        ablation_summary,
        columns=['Model Architecture', 'Macro AUC-ROC', 'F1-Score', 'Hamming Loss', 'Epochs Trained']
    )
    print("\n📊 ====== [RESULTS] ফাইনাল অ্যাবলেশন স্টাডি টেবিল ======")
    print(df_ablation_table.to_string(index=False))
    print("========================================================\n")
    df_ablation_table.to_csv(os.path.join(output_dir, 'ablation_study_results.csv'), index=False)

    # -----------------------------------------------------------------
    # ৫. প্রোপোজড মডেল (Transformer) এর ফাইনাল প্রোডাকশন ট্রেইনিং
    # -----------------------------------------------------------------
    print(f"\n৫. প্রোপোজড মডেল (Transformer) এর ফাইনাল ট্রেইনিং শুরু হচ্ছে "
          f"(max {CFG.FINAL_MAX_EPOCHS} epoch, early-stop patience={CFG.EARLY_STOP_PATIENCE})...")
    set_global_seed(SEED)
    final_model = HybridECGModel(model_type='Transformer',
                                  dropout=best_params.get('dropout', 0.3)).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = optim.Adam(final_model.parameters(), lr=best_params.get('lr', 0.001),
                            weight_decay=best_params.get('weight_decay', 0.0))
    scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=2)

    final_ckpt_path = os.path.join(output_dir, 'final_transformer_model.pt')
    history, best_val_auc, best_state = run_training_with_early_stopping(
        final_model, train_loader, val_loader, criterion, optimizer, scheduler, device,
        max_epochs=CFG.FINAL_MAX_EPOCHS, patience=CFG.EARLY_STOP_PATIENCE,
        desc_prefix="FinalModel", checkpoint_path=final_ckpt_path
    )
    final_model.load_state_dict(best_state)
    print(f"  -> ফাইনাল মডেলের সেরা Val Macro-AUC: {best_val_auc:.4f} "
          f"(চেকপয়েন্ট: {final_ckpt_path})")

    # ট্রেইনিং কার্ভ প্লট (পেপারের জন্য আবশ্যক ফিগার)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(history['train_loss'], label='Train Loss', color='crimson')
    axes[0].set_xlabel('Epoch'); axes[0].set_ylabel('BCE Loss')
    axes[0].set_title('Training Loss Curve'); axes[0].grid(alpha=0.4); axes[0].legend()

    axes[1].plot(history['val_auc'], label='Val Macro-AUC', color='navy')
    axes[1].plot(history['val_f1'], label='Val Macro-F1', color='darkgreen')
    axes[1].set_xlabel('Epoch'); axes[1].set_ylabel('Score')
    axes[1].set_title('Validation Metrics'); axes[1].grid(alpha=0.4); axes[1].legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'training_curves.png'), dpi=300)
    plt.close(fig)

    with open(os.path.join(output_dir, 'training_history.json'), 'w') as f:
        json.dump(history, f, indent=2)

    # -----------------------------------------------------------------
    # ৬. চূড়ান্ত টেস্ট সেট ইভ্যালুয়েশন ও রিপোর্ট
    # -----------------------------------------------------------------
    print("\n৬. চূড়ান্ত টেস্ট সেট ইভ্যালুয়েশন ও রিপোর্ট জেনারেশন...")
    final_preds_proba, final_targets = evaluate_model(final_model, test_loader, device,
                                                        desc="Final Test Evaluation")
    final_preds_bin = (final_preds_proba > 0.5).astype(int)

    print("\n📜 ====== [JOURNAL COMPLIANT REPORT] ====== ")
    report_str = classification_report(final_targets, final_preds_bin,
                                        target_names=CFG.LABEL_COLS, zero_division=0)
    print(report_str)
    print("============================================\n")

    with open(os.path.join(output_dir, 'classification_report.txt'), 'w', encoding='utf-8') as f:
        f.write(report_str)

    # JSON ফরম্যাটেও সেভ করা — সাপ্লিমেন্টারি ম্যাটেরিয়াল/অ্যাপেন্ডিক্সে ব্যবহারযোগ্য
    report_dict = classification_report(final_targets, final_preds_bin,
                                         target_names=CFG.LABEL_COLS,
                                         zero_division=0, output_dict=True)
    with open(os.path.join(output_dir, 'classification_report.json'), 'w') as f:
        json.dump(report_dict, f, indent=2)

    final_auc, final_f1, final_hamming = calculate_metrics(final_targets, final_preds_proba)
    print(f"চূড়ান্ত টেস্ট মেট্রিক্স — Macro-AUC: {final_auc:.4f} | "
          f"Macro-F1: {final_f1:.4f} | Hamming Loss: {final_hamming:.4f}")

    # প্রতি-ক্লাস AUC (পেপারে প্রায়ই চাওয়া হয়)
    per_class_auc = {}
    for i, cls in enumerate(CFG.LABEL_COLS):
        try:
            per_class_auc[cls] = float(roc_auc_score(final_targets[:, i], final_preds_proba[:, i]))
        except ValueError:
            per_class_auc[cls] = None
    print(f"প্রতি-ক্লাস AUC: {per_class_auc}")

    summary_metrics = {
        'macro_auc': float(final_auc), 'macro_f1': float(final_f1),
        'hamming_loss': float(final_hamming), 'per_class_auc': per_class_auc,
        'best_hyperparameters': best_params, 'seed': SEED,
        'n_train': len(train_df), 'n_val': len(val_df), 'n_test': len(test_df),
    }
    with open(os.path.join(output_dir, 'final_summary_metrics.json'), 'w') as f:
        json.dump(summary_metrics, f, indent=2)

    # ROC কার্ভ প্লট (প্রতি ক্লাস)
    from sklearn.metrics import roc_curve
    plt.figure(figsize=(7, 6))
    for i, cls in enumerate(CFG.LABEL_COLS):
        fpr, tpr, _ = roc_curve(final_targets[:, i], final_preds_proba[:, i])
        auc_val = per_class_auc[cls]
        label = f"{cls} (AUC={auc_val:.3f})" if auc_val is not None else f"{cls} (undefined)"
        plt.plot(fpr, tpr, label=label, linewidth=1.5)
    plt.plot([0, 1], [0, 1], linestyle='--', color='gray', linewidth=1)
    plt.xlabel('False Positive Rate'); plt.ylabel('True Positive Rate')
    plt.title('Per-Class ROC Curves — Test Set')
    plt.legend(loc='lower right', fontsize=9)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'roc_curves.png'), dpi=300)
    plt.close()

    # -----------------------------------------------------------------
    # ৭. XAI সালিয়েন্সি বিশ্লেষণ
    # -----------------------------------------------------------------
    print("\n৭. XAI ব্যাখ্যাযোগ্যতা বিশ্লেষণ চলছে...")
    # একটা পজিটিভ স্যাম্পল বেছে নেওয়া হচ্ছে (idx 0 zero-padded/corrupted হতে পারে)
    sample_idx = 0
    for i in range(len(test_ds)):
        _, lbl = test_ds[i]
        if lbl.sum() > 0:
            sample_idx = i
            break
    generate_xai_saliency(final_model, test_ds, device, idx=sample_idx,
                           label_cols=CFG.LABEL_COLS, output_dir=output_dir)

    # -----------------------------------------------------------------
    # ৮. ফেয়ারনেস/বায়াস বিশ্লেষণ
    # -----------------------------------------------------------------
    analyze_fairness_bias(test_df, final_targets, final_preds_proba,
                           CFG.LABEL_COLS, output_dir)

    print(f"\n🚀 সম্পূর্ণ পাইপলাইন সফলভাবে শেষ হয়েছে। সব আউটপুট এখানে আছে:\n   {output_dir}")
    print("   এই ফোল্ডারে আছে: মডেল চেকপয়েন্ট, মেট্রিক্স (JSON/CSV), ROC কার্ভ, "
          "ট্রেইনিং কার্ভ, XAI প্লট, ফেয়ারনেস রিপোর্ট, এবং classification report —")
    print("   এগুলো জার্নাল সাবমিশনের মেইন টেক্সট ও সাপ্লিমেন্টারি ম্যাটেরিয়াল দুটোতেই ব্যবহারযোগ্য।")

    return output_dir, summary_metrics


# %% [Cell 3] ===================================================================
# এক্সিকিউশন এন্ট্রি পয়েন্ট
# ================================================================================
if __name__ == "__main__":
    output_dir, summary_metrics = main()
