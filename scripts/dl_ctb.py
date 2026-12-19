import pandas as pd, os
from concurrent.futures import ThreadPoolExecutor
from huggingface_hub import hf_hub_download
import os
D = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "local", "data", "CodeTraceBench")
m=pd.read_parquet(f"{D}/bench_manifest.full.parquet")
m=m[m.agent.isin(["mini-SWE-agent","SWE-agent"])]
def get(p):
    for _ in range(3):
        try: return hf_hub_download("NJU-LINK/CodeTraceBench",p,repo_type="dataset",local_dir=D)
        except Exception as e: err=e
    return repr(err)
with ThreadPoolExecutor(16) as ex: res=list(ex.map(get,m.artifact_path))
bad=[r for r in res if not os.path.exists(str(r))]
print(len(res),"bad",len(bad),bad[:3])
