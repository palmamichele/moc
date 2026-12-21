import numpy as np 
import matplotlib.pyplot as plt 
import csv
import torch
from torch import nn, optim
from pathlib import Path
from pgd_moc import pgd_m_x, pgd_moc, make_t_grid
import pandas as pd


def make_t_grid(
    X,
    norm="L2",
    t_values=None,
    nbins=100
):
    """
    Construct the grid of radii t.

    If t_values is None:
        construct a logarithmic grid from a very small
        positive number to the diameter of X.

    If len(t_values) == 2:
        interpret them as [lower, upper] and construct
        a logarithmic grid between them.
    """

    if norm == "L1":
        p = 1
    elif norm == "L2":
        p = 2
    elif norm == "Linf":
        p = np.inf
    else:
        raise ValueError(
            f"Unsupported norm: {norm}"
        )


    if t_values is None:
        #by default we use a logarithmically spaced grid
        delta_X = X.max(dim=0).values - X.min(dim=0).values

        if p == np.inf:
            TX_ = delta_X.abs().max().item()
        else:
            TX_ = torch.linalg.vector_norm(delta_X,ord=p).item()


        qX_ = np.nextafter(0, 1)
        log_qX = np.log(qX_)
        log_TX = np.log(TX_)
        log_step = (log_TX - log_qX) / (nbins - 1)

        t_values = np.exp(log_qX + np.arange(nbins) * log_step)
        t_values[0] = qX_
        t_values[-1] = TX_

    elif len(t_values)==2:
        TX_ = t_values[1]
        qX_ = t_values[0]
    
        log_qX = np.log(qX_)
        log_TX = np.log(TX_)
        log_step = (log_TX - log_qX) / (nbins - 1)

        t_values = np.exp(log_qX + np.arange(nbins) * log_step)
        t_values[0] = qX_
        t_values[-1] = TX_

        
    return t_values



class LipConstEstimatorL1():
    def __init__(self, model):
        """
        Extract weights directly from PyTorch model (no extract_model_info needed).
        Assumes sequential fully-connected layers: Linear -> optional activation.
        """
        self.weights = []
        self.num_layers = 0
        
        
        for module in model.modules():
            if isinstance(module, torch.nn.Linear):
                self.weights.append(module.weight.data)  
                self.num_layers += 1
        
        if self.num_layers == 0:
            raise ValueError("No Linear layers found in model.")
        
        print(f"Extracted {self.num_layers} linear layer weights.")

    def estimate_trivial_l1(self):
        """trivial bound:|W|_1 = max column sum of |W|"""
        l1_norms = []
        for w in self.weights:
            col_sums = torch.sum(torch.abs(w), dim=0) 
            l1_norm = torch.max(col_sums)
            l1_norms.append(l1_norm)
        
        bound = torch.prod(torch.tensor(l1_norms)).item()
        return bound



def lipschitz_from_fmoc(fmocs, deltas):
    """Computes the discrete lipschitz constant from discrete modulus of continuity, as sup moc(d)/d for all d>0"""
    fmocs = np.asarray(fmocs)
    deltas = np.asarray(deltas)
    mask = deltas > 0          # safety
    return np.max(fmocs[mask] / deltas[mask])

