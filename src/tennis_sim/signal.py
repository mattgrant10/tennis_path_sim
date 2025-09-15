'''Signal generation with EV gating and hysteresis'''

from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional
import numpy as np

from tennis_sim.logging_utils import setup_logger

logger = setup_logger('SignalGenerator')

def implied_prob_from_decimal(odds: float) -> float:
    '''Convert decimal odds to implied probability'''
    return 0.0 if odds <= 0 else 1.0 / odds

def remove_vig(probs: List[float]) -> List[float]:
    '''Remove vigorish to get true probabilities'''
    total = sum(probs)
    return [p / total for p in probs] if total > 0 else probs

def edge(pi: float, pi_mkt: float) -> float:
    '''Compute edge as ratio of our prob to market prob'''
    if pi_mkt <= 0:
        return float("inf") if pi > 0 else 0.0
    return pi / pi_mkt - 1.0

def ev_unit_stake(pi: float, odds: float, costs: float = 0.0) -> float:
    '''
    Expected value with unit stake.
    
    EV = P(win) * profit - P(lose) * loss - costs
    '''
    return pi * (odds - 1.0) - (1.0 - pi) - costs

@dataclass(frozen=True)
class Hysteresis:
    '''Hysteresis thresholds for entry/exit decisions'''
    theta_in: float = 0.70   # Entry threshold
    theta_out: float = 0.60  # Exit threshold
    ev_buffer: float = 0.01  # Minimum EV cushion

@dataclass
class Decision:
    '''Trading decision with reasoning'''
    enter: bool
    p_hat: float      # Mean probability
    ev_p10: float     # 10th percentile EV
    stake_frac: float # Recommended stake fraction
    reason: str       # Explanation

class SignalGenerator:
    '''
    Generate trading signals based on probability draws and market odds.
    
    This implements EV gating with hysteresis to reduce unnecessary trades.
    '''
    
    def __init__(self, hyst: Hysteresis = None, costs_bps: float = 20.0):
        self.hyst = hyst or Hysteresis()
        self.costs = costs_bps / 10000  # Convert basis points to fraction
        
        logger.info(f"Signal generator initialized:")
        logger.info(f"  Entry threshold: {self.hyst.theta_in:.2%}")
        logger.info(f"  Exit threshold: {self.hyst.theta_out:.2%}")
        logger.info(f"  EV buffer: {self.hyst.ev_buffer:.2%}")
        logger.info(f"  Costs: {costs_bps:.0f} bps")
    
    def decide(
        self,
        piB_draws: np.ndarray,
        odds_decimal: float,
        stake_frac: float = 0.01,
        has_position: bool = False
    ) -> Decision:
        '''
        Make trading decision based on probability draws.
        
        Args:
            piB_draws: Array of blowout probability draws
            odds_decimal: Market decimal odds
            stake_frac: Proposed stake fraction (from Kelly)
            has_position: Whether we already have a position
            
        Returns:
            Decision object with enter/exit signal and reasoning
        '''
        
        # Convert to numpy array if needed
        piB_draws = np.asarray(piB_draws, dtype=float)
        
        # Compute EV for each draw
        b = odds_decimal - 1.0  # Net odds
        ev_draws = piB_draws * b - (1.0 - piB_draws) - self.costs
        
        # Summary statistics
        p_hat = float(np.mean(piB_draws))
        p_std = float(np.std(piB_draws))
        ev_mean = float(np.mean(ev_draws))
        ev_p10 = float(np.percentile(ev_draws, 10))
        ev_p90 = float(np.percentile(ev_draws, 90))
        
        # Log current state
        logger.debug(f"Signal evaluation: P={p_hat:.3f}±{p_std:.3f}, "
                    f"EV={ev_mean:.3f} [{ev_p10:.3f}, {ev_p90:.3f}]")
        
        # Decision logic with hysteresis
        if has_position:
            # Exit logic
            if p_hat <= self.hyst.theta_out:
                return Decision(
                    enter=False,
                    p_hat=p_hat,
                    ev_p10=ev_p10,
                    stake_frac=0.0,
                    reason="Exit: probability below threshold"
                )
            elif ev_mean < -self.hyst.ev_buffer:
                return Decision(
                    enter=False,
                    p_hat=p_hat,
                    ev_p10=ev_p10,
                    stake_frac=0.0,
                    reason="Exit: negative EV"
                )
            else:
                return Decision(
                    enter=True,
                    p_hat=p_hat,
                    ev_p10=ev_p10,
                    stake_frac=stake_frac,
                    reason="Hold: within thresholds"
                )
        else:
            # Entry logic
            if p_hat >= self.hyst.theta_in and ev_p10 > 0 and ev_mean > self.hyst.ev_buffer:
                return Decision(
                    enter=True,
                    p_hat=p_hat,
                    ev_p10=ev_p10,
                    stake_frac=stake_frac,
                    reason="Enter: probability and EV criteria met"
                )
            else:
                reasons = []
                if p_hat < self.hyst.theta_in:
                    reasons.append(f"P={p_hat:.3f} < {self.hyst.theta_in:.3f}")
                if ev_p10 <= 0:
                    reasons.append(f"EV_p10={ev_p10:.3f} <= 0")
                if ev_mean <= self.hyst.ev_buffer:
                    reasons.append(f"EV_mean={ev_mean:.3f} <= buffer")
                
                return Decision(
                    enter=False,
                    p_hat=p_hat,
                    ev_p10=ev_p10,
                    stake_frac=0.0,
                    reason=f"No entry: {', '.join(reasons)}"
                )
    
    def compute_signal_quality(
        self,
        piB_draws: np.ndarray,
        odds_decimal: float
    ) -> Dict[str, float]:
        '''
        Compute comprehensive signal quality metrics.
        
        Returns metrics useful for monitoring and analysis.
        '''
        
        piB_draws = np.asarray(piB_draws, dtype=float)
        
        # Basic statistics
        p_mean = float(np.mean(piB_draws))
        p_std = float(np.std(piB_draws))
        
        # Market implied probability
        p_market = implied_prob_from_decimal(odds_decimal)
        
        # Edge calculation
        edge_val = edge(p_mean, p_market)
        
        # EV statistics
        b = odds_decimal - 1.0
        ev_draws = piB_draws * b - (1.0 - piB_draws) - self.costs
        
        ev_mean = float(np.mean(ev_draws))
        ev_std = float(np.std(ev_draws))
        ev_sharpe = ev_mean / ev_std if ev_std > 0 else 0.0
        
        # Probability of positive EV
        prob_positive_ev = float(np.mean(ev_draws > 0))
        
        # Confidence score (combines multiple factors)
        confidence = min(1.0, max(0.0, 
            0.3 * min(1.0, prob_positive_ev) +
            0.3 * min(1.0, ev_sharpe / 2.0) +
            0.4 * min(1.0, edge_val)
        ))
        
        return {
            'p_mean': p_mean,
            'p_std': p_std,
            'p_market': p_market,
            'edge': edge_val,
            'ev_mean': ev_mean,
            'ev_std': ev_std,
            'ev_sharpe': ev_sharpe,
            'prob_positive_ev': prob_positive_ev,
            'confidence': confidence
        }
