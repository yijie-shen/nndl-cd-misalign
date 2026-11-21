source /root/work/nndl_env.sh
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
LOGD=/mnt/nndl_cd/formal/logs
d2_note() {  # D2 门槛只标注，不停队列
  python - "$1" "$2" "$3" <<'PY'
import json, sys
name, thr, path = sys.argv[1], float(sys.argv[2]), sys.argv[3]
f1 = json.load(open(path))["metrics"]["f1"] * 100
print(f"D2_NOTE {name}: test full-image clean F1 = {f1:.3f}%  门槛 {thr}%  ->", "增广模型无门槛(代价按 D3 计算)" if thr == 0 else ("达标" if f1 >= thr else "未达标(照登记继续评测，所有图表需标注)"))
PY
}
