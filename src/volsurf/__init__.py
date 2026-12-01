"""Arbitrage-free implied-volatility surfaces from bid / ask quotes: parametric smiles (S3 < C5 < C8 < C12 < C16)
per expiry, fitted jointly with interval likelihoods and hard no-arbitrage constraints."""
from .config import Config
from .market import build_market, build_market_from_vols, load_vol_csv
