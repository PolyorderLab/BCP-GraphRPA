"""Expose publication-quality parity plotting and regression metric utilities."""
from .parity import plot_parity, plot_parity_log, compute_metrics, save_pub_fig

__all__ = ['plot_parity', 'plot_parity_log', 'compute_metrics', 'save_pub_fig']
