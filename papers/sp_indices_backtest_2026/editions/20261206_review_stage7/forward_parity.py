"""Test the installed public forward extension through each paper constructor."""
from pathlib import Path
import sys
from stochvolmodels.models.basket import extend_forward_curve
active,p,out=map(Path,sys.argv[1:])
sys.path.insert(0,str(active))
import market_conventions, parity
market_conventions.extend_forwards=extend_forward_curve
parity.run(p,out)

