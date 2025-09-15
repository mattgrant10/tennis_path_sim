'''Position sizing with Kelly criterion and risk management'''

from __future__ import annotations
import numpy as np
from typing import Dict, List, Optional

from tennis_sim.logging_utils import setup_logger

logger = setup_logger('Sizing')

def kelly_fraction(p: float, odds: float) -> float:
    '''
    Classic Kelly criterion for single outcome.
    
    f* = (p*b - q) / b
    where b = odds - 1, q = 1 - p
    '''
    b = odds - 1.0
    if b <= 0:
        return 0.0
    
    f = (p * odds - 1.0) / b
    return max(0.0, f)

def kelly_shrunk(p: float, odds: float, shrink: float = 0.25) -> float:
    '''
    Shrunk Kelly for more conservative sizing.
    
    Using 25% Kelly is common in practice for robustness.
    '''
    return shrink * kelly_fraction(p, odds)

def stake_from_draws(
    piB_draws: np.ndarray, 
    odds: float, 
    shrink: float = 0.25, 
    cap: float = 0.02
) -> float:
    '''
    Compute stake from probability draws using robust Kelly.
    
    Uses median of per-draw Kelly fractions for robustness to outliers.
    '''
    
    piB_draws = np.asarray(piB_draws, dtype=float)
    b = odds - 1.0
    
    if b <= 0:
        return 0.0
    
    # Compute Kelly fraction for each draw
    f_draws = np.maximum(0.0, (piB_draws * odds - 1.0) / b)
    
    # Use median for robustness (mean can be skewed by outliers)
    f_median = float(np.median(f_draws))
    
    # Apply shrinkage and cap
    stake = min(cap, shrink * f_median)
    
    logger.debug(f"Kelly sizing: median={f_median:.3f}, shrunk={stake:.3f}")
    
    return stake

def correlation_clamp(
    stake: float, 
    correlation: float, 
    max_correlation: float = 0.5
) -> float:
    '''
    Reduce stake based on correlation with existing positions.
    
    High correlation increases portfolio risk.
    '''
    
    if correlation <= max_correlation:
        return stake
    
    # Linear reduction beyond threshold
    excess = correlation - max_correlation
    reduction = 1.0 - min(1.0, excess / (1.0 - max_correlation))
    
    clamped = stake * reduction
    
    if reduction < 1.0:
        logger.debug(f"Correlation clamp: {correlation:.2f} -> "
                    f"stake reduced from {stake:.3f} to {clamped:.3f}")
    
    return clamped

class KellySizer:
    '''
    Position sizing engine with multiple risk controls.
    
    Combines Kelly criterion with practical constraints.
    '''
    
    def __init__(
        self,
        shrink: float = 0.25,
        max_stake: float = 0.02,
        max_positions: int = 10,
        max_correlation: float = 0.5
    ):
        self.shrink = shrink
        self.max_stake = max_stake
        self.max_positions = max_positions
        self.max_correlation = max_correlation
        
        # Track current positions for risk management
        self.positions = {}
        
        logger.info(f"Kelly sizer initialized:")
        logger.info(f"  Shrinkage: {shrink:.1%}")
        logger.info(f"  Max stake: {max_stake:.1%}")
        logger.info(f"  Max positions: {max_positions}")
        logger.info(f"  Max correlation: {max_correlation:.1%}")
    
    def compute_stake(
        self,
        match_id: str,
        prob_draws: np.ndarray,
        odds: float,
        correlation: Optional[float] = None
    ) -> float:
        '''
        Compute final stake with all risk controls.
        
        Args:
            match_id: Unique match identifier
            prob_draws: Probability draws from model
            odds: Decimal odds
            correlation: Correlation with existing positions
            
        Returns:
            Final stake fraction
        '''
        
        # Check position limit
        if len(self.positions) >= self.max_positions and match_id not in self.positions:
            logger.warning(f"Position limit reached ({self.max_positions})")
            return 0.0
        
        # Base Kelly sizing
        stake = stake_from_draws(prob_draws, odds, self.shrink, self.max_stake)
        
        # Apply correlation clamp if provided
        if correlation is not None:
            stake = correlation_clamp(stake, correlation, self.max_correlation)
        
        # Additional safety checks
        if stake < 0.001:  # Minimum meaningful stake
            stake = 0.0
        
        # Log final stake
        if stake > 0:
            logger.info(f"Final stake for {match_id}: {stake:.3f}")
        
        return stake
    
    def update_position(self, match_id: str, stake: float):
        '''Update position tracking'''
        
        if stake > 0:
            self.positions[match_id] = stake
            logger.debug(f"Position added: {match_id} -> {stake:.3f}")
        elif match_id in self.positions:
            del self.positions[match_id]
            logger.debug(f"Position removed: {match_id}")
    
    def get_total_exposure(self) -> float:
        '''Get total portfolio exposure'''
        return sum(self.positions.values())
    
    def get_position_summary(self) -> Dict[str, float]:
        '''Get summary statistics of current positions'''
        
        if not self.positions:
            return {
                'count': 0,
                'total_exposure': 0.0,
                'avg_stake': 0.0,
                'max_stake': 0.0
            }
        
        stakes = list(self.positions.values())
        
        return {
            'count': len(self.positions),
            'total_exposure': sum(stakes),
            'avg_stake': np.mean(stakes),
            'max_stake': max(stakes),
            'min_stake': min(stakes)
        }
