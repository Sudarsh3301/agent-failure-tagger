# Re-download the mini-SWE-agent and SWE-agent trace archives that build_rows.load_ctb() reads.
import os, sys, pandas as pd
from huggingface_hub import snapshot_download
D = "/mnt/d/repo/agent-failure-monitor/local/data/CodeTraceBench"
m = pd.read_parquet(f"{D}/bench_manifest.full.parquet")
m = m[m.agent.isin(["mini-SWE-agent", "SWE-agent"])]
paths = sorted(set(m.artifact_path))
missing = [p for p in paths if not os.path.exists(f"{D}/{p}")]
print(f"{len(paths)} archives needed, {len(missing)} missing", flush=True)
if missing:
    snapshot_download("NJU-LINK/CodeTraceBench", repo_type="dataset", local_dir=D,
                      allow_patterns=missing, max_workers=8)
left = [p for p in paths if not os.path.exists(f"{D}/{p}")]
print(f"done; still missing {len(left)}", left[:5], flush=True)
sys.exit(1 if left else 0)
