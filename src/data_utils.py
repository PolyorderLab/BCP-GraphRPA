"""Load paired MAT and YAML copolymer records into PyTorch Geometric graph datasets."""

import os
import glob
import yaml
import torch
import numpy as np
import scipy.io as sio
import h5py
import math
from torch_geometric.data import Data
from src.constants import TOPO_MAP

def period_label_to_dimensionless_wavevector(period_over_rg):
    """Convert RPA domain-spacing labels L*/Rg to dimensionless critical wavevectors k*Rg."""
    values = np.asarray(period_over_rg, dtype=float)
    if np.any(values <= 0):
        raise ValueError("RPA period labels must be positive before converting to k*Rg")
    return 2.0 * math.pi / values


def load_and_process_dataset(data_dir, task_type='chiN', scaler=None):
    """Load paired MAT and YAML files into PyTorch Geometric graph objects.

    Args:
        data_dir: Directory containing paired ``.mat`` and ``.yml`` sample files.
        task_type: Target specification; ``'k'`` retains the domain-spacing ratio
            ``L*/Rg``, whereas ``'k_wavevector'`` converts to ``k*Rg = 2*pi / (L*/Rg)``.
        scaler: Optional target feature scaler applied to log10-transformed labels.

    Returns:
        List of populated ``torch_geometric.data.Data`` instances.
    """
    print(f"Scanning data directory: {data_dir} for task: {task_type}")
    
    mat_files = sorted(glob.glob(os.path.join(data_dir, "*.mat")))
    if not mat_files:
        print("No .mat files found in the specified directory.")
        return []

    data_list = []
    chiN_raw_list = []
    kstar_raw_list = []
    
    for mat_path in mat_files:
        base_path = mat_path.replace('.mat', '')
        yml_path = base_path + '.yml'
        
        if not os.path.exists(yml_path):
            continue
            
        try:
            # Load graph matrices from MAT v5 or HDF5-backed MAT v7.3 files.
            try:
                mat_data = sio.loadmat(mat_path)
                Fp = np.array(mat_data['F_pad'], dtype=np.float32)
                edge_idx = np.array(mat_data['edge_index'], dtype=np.int64)
                edge_attr = np.array(mat_data['edge_attr'], dtype=np.float32)
            except (NotImplementedError, ValueError):
                with h5py.File(mat_path, 'r') as f:
                    Fp = np.array(f['F_pad'], dtype=np.float32).T
                    edge_idx = np.array(f['edge_index'], dtype=np.int64).T
                    edge_attr = np.array(f['edge_attr'], dtype=np.float32).T

            # Load thermodynamic targets and copolymer block metadata from YAML.
            with open(yml_path, 'r', encoding='utf-8') as f:
                config = yaml.safe_load(f)
            
            system_cfg = config['system']
            chiN_star = float(system_cfg['χN_star'])
            k_star = float(system_cfg['k_star'])
            topo_str = system_cfg['topology']
            n_b = len(system_cfg['components'][0]['blocks'])
            
            # Convert node features and 1-based Julia edge indices to PyTorch tensors.
            x_tensor = torch.tensor(Fp[:, :3], dtype=torch.float)
            edge_index = torch.tensor(edge_idx - 1, dtype=torch.long)
            if edge_index.dim() == 2 and edge_index.shape[0] != 2:
                edge_index = edge_index.t().contiguous()
            edge_attr_tensor = torch.tensor(edge_attr, dtype=torch.float)
            topo_label = TOPO_MAP.get(topo_str, -1)
            
            # Assemble the PyTorch Geometric graph record.
            data = Data(
                x=x_tensor,
                edge_index=edge_index,
                edge_attr=edge_attr_tensor,
                num_blocks=torch.tensor([n_b], dtype=torch.long),
                topo_type=torch.tensor([topo_label], dtype=torch.long)
            )
            
            if task_type in ['reconstruction', 'mtl', 'chiN_recon', 'k_recon', 'dual_recon']:
                max_nodes = Fp.shape[0]
                dense_adj = torch.zeros((max_nodes, max_nodes), dtype=torch.float)
                dense_edge_attr = torch.zeros((max_nodes, max_nodes, 2), dtype=torch.float)
                for idx in range(edge_index.shape[1]):
                    u, v = edge_index[0, idx], edge_index[1, idx]
                    dense_adj[u, v] = 1.0
                    dense_edge_attr[u, v] = edge_attr_tensor[idx]
                
                data.dense_adj = dense_adj
                data.dense_F = x_tensor
                data.dense_edge_attr = dense_edge_attr

            data_list.append(data)
            chiN_raw_list.append(chiN_star)
            kstar_raw_list.append(k_star)
            
        except Exception as e:
            print(f"Warning: failed to parse sample {os.path.basename(base_path)}: {e}")
            continue
            
    print(f"Loaded {len(data_list)} samples successfully.")
    
    # Log-transform and optionally scale regression targets.
    chiN_raw_arr = np.array(chiN_raw_list).reshape(-1, 1)
    kstar_raw_arr = np.array(kstar_raw_list).reshape(-1, 1)
    if task_type == 'k_wavevector':
        kstar_raw_arr = period_label_to_dimensionless_wavevector(kstar_raw_arr)
    
    chiN_log = np.log10(np.clip(chiN_raw_arr, 1e-6, None))
    kstar_log = np.log10(np.clip(kstar_raw_arr, 1e-6, None))
    
    chiN_target = chiN_log if scaler is None else scaler.transform(chiN_log)
    kstar_target = kstar_log if scaler is None else scaler.transform(kstar_log)
    
    for i, data in enumerate(data_list):
        if task_type == 'chiN':
            data.y = torch.tensor(chiN_target[i], dtype=torch.float).view(1, 1)
        elif task_type in ['k', 'k_wavevector']:
            data.y = torch.tensor(kstar_target[i], dtype=torch.float).view(1, 1)
        elif task_type == 'reconstruction':
            # Populate default target tensor alongside explicit reconstruction targets.
            data.y = torch.tensor(kstar_target[i], dtype=torch.float).view(1, 1)
            data.chiN_star = torch.tensor(chiN_target[i], dtype=torch.float).view(1, 1)
            data.k_star = torch.tensor(kstar_target[i], dtype=torch.float).view(1, 1)
        elif task_type in ['mtl', 'dual_regression', 'chiN_recon', 'k_recon', 'chiN_cls', 'k_cls', 'dual_recon', 'dual_cls']:
            data.chiN_star = torch.tensor(chiN_target[i], dtype=torch.float).view(1, 1)
            data.k_star = torch.tensor(kstar_target[i], dtype=torch.float).view(1, 1)
        
    return data_list
