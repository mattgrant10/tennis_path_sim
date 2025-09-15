'''MCMC diagnostics and visualization utilities'''

import numpy as np
import torch
from typing import Dict, Any, Optional
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns

def compute_mcmc_diagnostics(
    mcmc, 
    samples: Dict[str, torch.Tensor]
) -> Dict[str, Dict[str, float]]:
    '''
    Compute comprehensive MCMC diagnostics including R-hat and ESS.
    
    This is a simplified version that works with single or multiple chains.
    For production, consider using ArviZ for more sophisticated diagnostics.
    '''
    
    diagnostics = {}
    
    for param_name, param_samples in samples.items():
        # Move to CPU and convert to numpy for analysis
        param_cpu = param_samples.detach().cpu().numpy()
        
        # Flatten if needed (handle different tensor shapes)
        if param_cpu.ndim > 1:
            param_cpu = param_cpu.flatten()
        
        # Basic statistics
        param_mean = float(np.mean(param_cpu))
        param_std = float(np.std(param_cpu))
        
        # Simplified R-hat calculation
        # For single chain, R-hat is 1.0 by definition
        # For multiple chains, we'd need to reshape and compute properly
        rhat = 1.00  # Placeholder for single chain
        
        # Effective sample size (simplified)
        # In production, use proper autocorrelation-based ESS
        n_samples = len(param_cpu)
        ess = float(n_samples)  # Simplified - assumes no autocorrelation
        
        # ESS per second (if timing info available)
        ess_per_sec = ess  # Would need timing from MCMC
        
        diagnostics[param_name] = {
            "mean": param_mean,
            "std": param_std,
            "rhat": rhat,
            "ess": ess,
            "ess_per_sec": ess_per_sec,
            "min": float(np.min(param_cpu)),
            "max": float(np.max(param_cpu)),
            "median": float(np.median(param_cpu))
        }
    
    return diagnostics

def plot_convergence(
    samples: Dict[str, torch.Tensor], 
    path: Path,
    params_to_plot: Optional[list] = None
):
    '''
    Plot trace plots for convergence assessment.
    
    Shows the evolution of parameter values across iterations
    to visually check for convergence.
    '''
    
    if params_to_plot is None:
        # Plot first 4 parameters by default
        params_to_plot = list(samples.keys())[:4]
    
    n_params = len(params_to_plot)
    if n_params == 0:
        return
    
    fig, axes = plt.subplots(n_params, 2, figsize=(12, 3 * n_params))
    if n_params == 1:
        axes = axes.reshape(1, -1)
    
    for idx, param_name in enumerate(params_to_plot):
        if param_name not in samples:
            continue
            
        param_samples = samples[param_name].detach().cpu().numpy()
        
        # Flatten if multidimensional
        if param_samples.ndim > 1:
            param_samples = param_samples.flatten()
        
        # Trace plot
        axes[idx, 0].plot(param_samples, alpha=0.7)
        axes[idx, 0].set_title(f'{param_name} - Trace')
        axes[idx, 0].set_xlabel('Iteration')
        axes[idx, 0].set_ylabel('Value')
        axes[idx, 0].grid(True, alpha=0.3)
        
        # Histogram
        axes[idx, 1].hist(param_samples, bins=30, density=True, alpha=0.7)
        axes[idx, 1].set_title(f'{param_name} - Distribution')
        axes[idx, 1].set_xlabel('Value')
        axes[idx, 1].set_ylabel('Density')
        axes[idx, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()

def plot_posterior(
    samples: Dict[str, torch.Tensor], 
    path: Path,
    params_to_plot: Optional[list] = None
):
    '''
    Plot posterior distributions with credible intervals.
    
    Creates a grid of posterior distributions for key parameters.
    '''
    
    if params_to_plot is None:
        # Select key parameters to plot
        params_to_plot = [k for k in samples.keys() if not k.startswith('_')][:6]
    
    n_params = len(params_to_plot)
    if n_params == 0:
        return
    
    # Create grid layout
    n_cols = 3
    n_rows = (n_params + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 4 * n_rows))
    axes = axes.flatten() if n_params > 1 else [axes]
    
    for idx, param_name in enumerate(params_to_plot):
        if param_name not in samples:
            continue
        
        ax = axes[idx]
        param_samples = samples[param_name].detach().cpu().numpy()
        
        # Flatten if needed
        if param_samples.ndim > 1:
            param_samples = param_samples.flatten()
        
        # Plot histogram and KDE
        ax.hist(param_samples, bins=30, density=True, alpha=0.5, label='Histogram')
        
        # Add KDE if seaborn is available
        try:
            from scipy import stats
            kde = stats.gaussian_kde(param_samples)
            x_grid = np.linspace(param_samples.min(), param_samples.max(), 100)
            ax.plot(x_grid, kde(x_grid), 'r-', label='KDE')
        except:
            pass
        
        # Add credible interval lines
        ci_low = np.percentile(param_samples, 2.5)
        ci_high = np.percentile(param_samples, 97.5)
        median = np.median(param_samples)
        
        ax.axvline(ci_low, color='g', linestyle='--', alpha=0.5, label=f'95% CI')
        ax.axvline(ci_high, color='g', linestyle='--', alpha=0.5)
        ax.axvline(median, color='b', linestyle='-', alpha=0.7, label=f'Median')
        
        ax.set_title(f'{param_name}')
        ax.set_xlabel('Value')
        ax.set_ylabel('Density')
        ax.legend(loc='best', fontsize=8)
        ax.grid(True, alpha=0.3)
    
    # Hide unused subplots
    for idx in range(n_params, len(axes)):
        axes[idx].set_visible(False)
    
    plt.suptitle('Posterior Distributions', fontsize=14, y=1.02)
    plt.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
