'''Micro model for point-level probability with hierarchical Bayes'''

import torch
import torch.nn.functional as F
import pyro
import pyro.distributions as dist
from pyro.infer import NUTS, MCMC, Predictive
from pyro.infer.autoguide import init_to_uniform
from typing import Dict, Optional, Tuple, Any
import numpy as np
from pathlib import Path
import time

from tennis_sim.core import MatchState, StrategyConfig
from tennis_sim.logging_utils import setup_logger
from tennis_sim.diagnostics import compute_mcmc_diagnostics

logger = setup_logger('MicroModel')

class MicroModel:
    '''
    Hierarchical Bayesian model for point-win probabilities.
    
    This model captures the complex dependencies in tennis point outcomes through:
    - Player-specific serve and return abilities (hierarchical priors)
    - Surface effects on serve effectiveness
    - Pressure state impacts (break points, deuce, etc.)
    - Momentum effects through an AR(1) process
    - Feature-based adjustments for fatigue, time, etc.
    '''
    
    def __init__(self, config: StrategyConfig):
        self.config = config
        self.n_players = config.n_players
        self.n_surfaces = config.n_surfaces
        self.n_features = config.n_features
        
        # Model artifacts
        self.posterior = None
        self.diagnostics = None
        
        # Device configuration
        if torch.backends.mps.is_available():
            self.device = torch.device('mps')
            logger.info("🚀 Using Apple Silicon GPU (MPS)")
        elif torch.cuda.is_available():
            self.device = torch.device('cuda')
            logger.info("🎮 Using NVIDIA GPU (CUDA)")
        else:
            self.device = torch.device('cpu')
            logger.warning("⚠️ Using CPU (slower)")
        
        self.dtype = torch.float32
        
        logger.info(f"Micro model initialized: {self.n_players} players, "
                   f"{self.n_surfaces} surfaces, {self.n_features} features")
    
    def model(self, X: torch.Tensor, y: Optional[torch.Tensor] = None) -> torch.Tensor:
        '''
        Hierarchical Bayesian logistic regression model.
        
        IMPORTANT: Returns logits for use with Predictive's _RETURN site
        '''
        
        N = X.shape[0]
        
        # Extract components from feature tensor
        server_ids = X[:, 0].long()
        returner_ids = X[:, 1].long()
        surface_ids = X[:, 2].long()
        serve_type = X[:, 3]  # 0=first, 1=second
        pressure_state = X[:, 4]
        features = X[:, 5:5+self.n_features]
        
        # Hyperpriors for hierarchical structure
        logger.debug("Sampling hyperpriors...")
        
        # Population-level serve ability
        mu_serve = pyro.sample("mu_serve", dist.Normal(0, 1))
        sigma_serve = pyro.sample("sigma_serve", dist.HalfNormal(1))
        
        # Population-level return ability
        mu_return = pyro.sample("mu_return", dist.Normal(0, 1))
        sigma_return = pyro.sample("sigma_return", dist.HalfNormal(1))
        
        # Player-specific abilities (hierarchical)
        with pyro.plate("players_serve", self.n_players):
            serve_ability = pyro.sample(
                "serve_ability",
                dist.Normal(mu_serve, sigma_serve)
            )
        
        with pyro.plate("players_return", self.n_players):
            return_ability = pyro.sample(
                "return_ability", 
                dist.Normal(mu_return, sigma_return)
            )
        
        # Surface effects on serve
        with pyro.plate("surfaces", self.n_surfaces):
            surface_serve_effect = pyro.sample(
                "surface_serve_effect",
                dist.Normal(0, 0.5)
            )
        
        # Pressure state effects (break point, deuce, etc.)
        pressure_effects = pyro.sample(
            "pressure_effects",
            dist.Normal(0, 0.3).expand([6]).to_event(1)  # 6 pressure states
        )
        
        # Feature coefficients with regularization
        beta = pyro.sample(
            "beta",
            dist.Normal(0, 0.5).expand([self.n_features]).to_event(1)
        )
        
        # Second serve penalty
        second_serve_penalty = pyro.sample("second_serve_penalty", dist.Normal(-0.3, 0.1))
        
        # Momentum effect (simplified - not using AR(1) for now)
        momentum_coefficient = pyro.sample("momentum_coef", dist.Beta(2, 2))
        
        # Compute logits
        logits = (
            serve_ability[server_ids] +
            return_ability[returner_ids] +
            surface_serve_effect[surface_ids] +
            pressure_effects[pressure_state.long()] +
            torch.matmul(features, beta) +
            second_serve_penalty * serve_type
        )
        
        # Likelihood
        with pyro.plate("data", N):
            pyro.sample("obs", dist.Bernoulli(logits=logits), obs=y)
        
        return logits  # CRITICAL: Return logits for Predictive to capture
    
    def train(
        self,
        X_train: torch.Tensor,
        y_train: torch.Tensor,
        num_warmup: Optional[int] = None,
        num_samples: Optional[int] = None,
        num_chains: Optional[int] = None
    ) -> Dict[str, torch.Tensor]:
        '''
        Train model using NUTS with GPU acceleration.
        
        FIXED: Proper init strategy and MPS chain handling
        '''
        
        # Use config defaults if not specified
        num_warmup = num_warmup or self.config.num_warmup
        num_samples = num_samples or self.config.num_samples
        num_chains = num_chains or self.config.num_chains
        
        # SAFETY: on MPS, use single chain to avoid multiprocessing issues
        if self.device.type == "mps" and num_chains > 1:
            logger.warning(f"MPS detected: reducing chains from {num_chains} to 1 for stability")
            num_chains = 1
        
        logger.info("="*80)
        logger.info("Starting MCMC Training")
        logger.info("="*80)
        
        # Move data to device
        X_train = X_train.to(self.device, self.dtype)
        y_train = y_train.to(self.device, self.dtype)
        
        # Log data statistics
        logger.info(f"Training data shape: {X_train.shape}")
        logger.info(f"Base rate (P(server wins)): {y_train.mean().item():.3f}")
        
        # Compute and log feature statistics
        feature_stats = []
        for i in range(min(10, X_train.shape[1])):
            feature_stats.append([
                f"Feature_{i}",
                X_train[:, i].mean().item(),
                X_train[:, i].std().item(),
                X_train[:, i].min().item(),
                X_train[:, i].max().item()
            ])
        
        logger.table("Feature Statistics", feature_stats, 
                    headers=["Feature", "Mean", "Std", "Min", "Max"])
        
        # Configure NUTS sampler with FIXED init strategy
        nuts_kernel = NUTS(
            self.model,
            dense_mass=True,  # Better for hierarchical models
            max_tree_depth=self.config.max_tree_depth,
            target_accept_prob=self.config.target_accept_prob,
            init_strategy=init_to_uniform()  # FIXED: callable, not string
        )
        
        # Setup MCMC with proper chain method for MPS
        mcmc = MCMC(
            nuts_kernel,
            num_warmup=num_warmup,
            num_samples=num_samples,
            num_chains=num_chains,
            chain_method="sequential" if self.device.type == "mps" else "parallel",
            disable_progbar=False
        )
        
        # Run MCMC
        start_time = time.time()
        logger.info(f"Running {num_chains} chains × {num_samples} samples "
                   f"(warmup: {num_warmup})")
        
        try:
            mcmc.run(X_train, y_train)
            elapsed = time.time() - start_time
            
            logger.info(f"✅ MCMC completed in {elapsed:.1f} seconds")
            logger.computation(
                "Samples per second",
                (num_chains * num_samples) / elapsed,
                elapsed * 1000
            )
            
        except Exception as e:
            logger.error(f"MCMC failed: {str(e)}")
            raise
        
        # Extract posterior samples
        self.posterior = mcmc.get_samples()
        
        # Compute diagnostics
        self.diagnostics = compute_mcmc_diagnostics(mcmc, self.posterior)
        
        # Log diagnostics
        self._log_diagnostics()
        
        return self.posterior
    
    def _log_diagnostics(self):
        '''Log MCMC diagnostics in a structured way'''
        
        if not self.diagnostics:
            return
        
        logger.info("\n" + "="*80)
        logger.info("MCMC Diagnostics")
        logger.info("="*80)
        
        # Create diagnostics table
        diag_table = []
        for param, stats in self.diagnostics.items():
            if isinstance(stats, dict) and 'rhat' in stats:
                diag_table.append([
                    param[:20],  # Truncate long names
                    stats.get('mean', 0),
                    stats.get('std', 0),
                    stats.get('rhat', 1),
                    stats.get('ess', 0),
                    stats.get('ess_per_sec', 0)
                ])
        
        logger.table(
            "Parameter Diagnostics",
            diag_table[:15],  # Show top 15
            headers=["Parameter", "Mean", "Std", "R-hat", "ESS", "ESS/sec"]
        )
        
        # Check convergence
        max_rhat = max([s.get('rhat', 1) for s in self.diagnostics.values() 
                       if isinstance(s, dict)])
        
        if max_rhat > 1.01:
            logger.warning(f"⚠️ Convergence warning: max R-hat = {max_rhat:.3f}")
        else:
            logger.info(f"✅ Convergence achieved: max R-hat = {max_rhat:.3f}")
    
    def predict(
        self,
        X: torch.Tensor,
        return_draws: bool = False
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        '''
        Generate predictions with uncertainty quantification.
        
        FIXED: Uses _RETURN site to get logits, not obs samples
        '''
        
        if self.posterior is None:
            raise ValueError("Model not trained. Call train() first.")
        
        X = X.to(self.device, self.dtype)
        
        # FIXED: Use return_sites to get logits via _RETURN
        predictive = Predictive(
            self.model, 
            posterior_samples=self.posterior,
            return_sites=["_RETURN"]
        )
        
        with torch.no_grad():
            output = predictive(X)
        
        # Get logits from _RETURN (not obs!)
        logits = output["_RETURN"]  # Shape: [M, N]
        probs = torch.sigmoid(logits)
        
        if return_draws:
            return probs  # Shape: [M, N]
        else:
            return probs.mean(dim=0), probs.std(dim=0)
    
    def save(self, path: Path):
        '''Save model artifacts'''
        
        artifact = {
            'posterior': self.posterior,
            'diagnostics': self.diagnostics,
            'config': self.config.__dict__,
            'version': '1.0.0'
        }
        
        torch.save(artifact, path)
        logger.info(f"Model saved to {path}")
    
    def load(self, path: Path):
        '''Load model artifacts'''
        
        artifact = torch.load(path, map_location=self.device)
        self.posterior = artifact['posterior']
        self.diagnostics = artifact.get('diagnostics')
        
        logger.info(f"Model loaded from {path}")
