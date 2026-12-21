"""Validate regenerated Stage 5 evidence, including rendered chart content."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json,subprocess,sys
import pandas as pd
def check(reference,created):
    files={p.name for p in reference.iterdir() if p.suffix==".csv"}-{"historical_native_checks.csv"}
    assert files=={p.name for p in created.glob("*.csv")}
    for name in sorted(files):
        a,b=[pd.read_csv(d/name) for d in (reference,created)]
        pd.testing.assert_frame_equal(a,b,rtol=1e-7,atol=1e-8,check_exact=False)
    assert json.loads((reference/"checks.json").read_bytes())==json.loads((created/"checks.json").read_bytes())
    with TemporaryDirectory() as temp:
        pixels=[]
        for j,d in enumerate([reference,created]):
            prefix=Path(temp)/str(j)
            subprocess.run(["pdftoppm","-r","120","-singlefile",d/"rolling_alpha.pdf",prefix],check=True)
            pixels.append(prefix.with_suffix(".ppm").read_bytes())
        assert pixels[0]==pixels[1]
    print("Verified",len(files),"tables, checks and rendered rolling-alpha figure.")
if __name__=="__main__":check(*map(Path,sys.argv[1:]))

