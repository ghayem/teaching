"""Reproduce the numerical figures used in the CM3 slide deck."""
from pathlib import Path
import importlib.util
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parents[1]
out=root/'generated_figures'; out.mkdir(exist_ok=True)
for script in sorted((root/'scripts').glob('cm3_*.py')):
    spec=importlib.util.spec_from_file_location(script.stem,script)
    mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    fig=mod.demo(); fig.savefig(out/(script.stem+'.png'),dpi=200,bbox_inches='tight'); plt.close(fig)
    for name in ('demo_laplacian','demo_kirsch'):
        if hasattr(mod,name):
            fig=getattr(mod,name)(); fig.savefig(out/(name+'.png'),dpi=200,bbox_inches='tight'); plt.close(fig)
