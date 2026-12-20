#!/bin/bash
# v3 copy of ft_selfcheck.sh (new log name). tag_trace.py --help, --selfcheck for both models, and a CLI run on a tiny synthetic trace (ft and frozen); log -> results/tag_trace_selfcheck_ft_v3.log
cd /mnt/d/repo/agent-failure-monitor
cat > /tmp/t.json <<'EOF'
[{"role":"user","content":"list files"},{"role":"assistant","content":"ls"},{"role":"tool","content":"a.py"},{"role":"assistant","content":"done"}]
EOF
{
bash scripts/run_tt.sh --help
for m in ft frozen; do bash scripts/run_tt.sh --selfcheck --model $m; done
echo "--- CLI ft, source who_and_when"; bash scripts/run_tt.sh /tmp/t.json --source who_and_when
echo "--- CLI ft, source codetracebench"; bash scripts/run_tt.sh /tmp/t.json --source codetracebench --coverage 0.9
echo "--- CLI ft, no source (flag_note expected)"; bash scripts/run_tt.sh /tmp/t.json
echo "--- CLI frozen, default (no source)"; bash scripts/run_tt.sh /tmp/t.json --model frozen
} 2>&1 | tee results/tag_trace_selfcheck_ft_v3.log
