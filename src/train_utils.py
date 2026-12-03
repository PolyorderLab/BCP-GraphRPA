"""Provide dataset split persistence and single-task PyTorch Geometric training utilities."""

import os
import torch
import torch.nn as nn
import numpy as np
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from torch.utils.data import Subset
from torch_geometric.loader import DataLoader

def get_splits(dataset, data_dir, random_state=42, train_ratio=0.8, n_train=8000, n_val=2000):
    """Load or create a fixed train/validation index split.

    Args:
        dataset: Full PyTorch dataset instance.
        data_dir: Dataset directory used to locate the shared split file.
        random_state: Random seed for reproducible index splitting.
        train_ratio: Nominal training split ratio retained for API compatibility.
        n_train: Expected number of training samples.
        n_val: Expected number of validation samples.

    Returns:
        Tuple of ``(train_subset, val_subset, None)``.
    """
    split_info_path = os.path.join(os.path.dirname(data_dir), "fixed_dataset_splits_shared.pt")

    if os.path.exists(split_info_path):
        print(f"Loading shared dataset split file: {split_info_path}")
        splits = torch.load(split_info_path, weights_only=False)
        train_idx, val_idx = splits['train'], splits['val']
    else:
        print(f"Creating and saving fixed index split: {split_info_path}")
        print(f"   Split rule: train {n_train} + val {n_val} = 10k")
        indices = np.arange(len(dataset))
        train_idx, val_idx = train_test_split(indices, test_size=n_val, random_state=random_state)
        assert len(train_idx) == n_train, f"Expected train size {n_train}, got {len(train_idx)}"
        assert len(val_idx) == n_val, f"Expected val size {n_val}, got {len(val_idx)}"
        torch.save({'train': train_idx, 'val': val_idx}, split_info_path)
        print(f"   Saved fixed split: train={len(train_idx)}, val={len(val_idx)}")
    
    return Subset(dataset, train_idx), Subset(dataset, val_idx), None

class Trainer:
    """Manage training, validation, learning-rate scheduling, and checkpointing."""

    def __init__(self, model, optimizer, criterion, device, scheduler=None, save_path="best_model.pth"):
        self.model = model
        self.optimizer = optimizer
        self.criterion = criterion
        self.device = device
        self.scheduler = scheduler
        self.save_path = save_path
        self.best_val_loss = float('inf')
        self.train_hist = []
        self.val_hist = []

    def train_epoch(self, loader):
        """Run one training epoch and return the sample-averaged loss."""
        self.model.train()
        total_loss = 0
        for batch in loader:
            batch = batch.to(self.device)
            self.optimizer.zero_grad()
            out = self.model(batch)
            # Compute regression loss against scalar graph target.
            loss = self.criterion(out, batch.y)
            loss.backward()
            self.optimizer.step()
            total_loss += loss.item() * batch.num_graphs
        return total_loss / len(loader.dataset)

    def validate(self, loader):
        """Evaluate the model on a validation loader and return the sample-averaged loss."""
        self.model.eval()
        total_loss = 0
        with torch.no_grad():
            for batch in loader:
                batch = batch.to(self.device)
                out = self.model(batch)
                loss = self.criterion(out, batch.y)
                total_loss += loss.item() * batch.num_graphs
        return total_loss / len(loader.dataset)

    def fit(self, train_loader, val_loader, epochs=200):
        """Train for the specified number of epochs and save the best validation checkpoint."""
        for epoch in tqdm(range(1, epochs + 1), desc="Training"):
            avg_t_loss = self.train_epoch(train_loader)
            avg_v_loss = self.validate(val_loader)
            
            self.train_hist.append(avg_t_loss)
            self.val_hist.append(avg_v_loss)
            
            if self.scheduler:
                self.scheduler.step(avg_v_loss)
                
            if avg_v_loss < self.best_val_loss:
                self.best_val_loss = avg_v_loss
                torch.save(self.model.state_dict(), self.save_path)
        
        return self.train_hist, self.val_hist
