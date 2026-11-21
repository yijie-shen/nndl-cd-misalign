# H0 步骤 3–8（步骤 2 的环境由 setup_remote_env.sh 完成）。任何一步失败即停。
set -euo pipefail
source /root/work/nndl_env.sh
mkdir -p $RESULTS $TORCH_HOME/hub/checkpoints $DATA/logs
cp $ASSETS/resnet18-5c106cde.pth $TORCH_HOME/hub/checkpoints/
echo "=== step3"; sha256sum $TORCH_HOME/hub/checkpoints/resnet18-5c106cde.pth
cd $CODE
echo "=== step4 prepare_levir"; python tools/prepare_levir.py --raw $DATA/raw --output $DATA 2>&1 | tee $DATA/logs/step4_prepare.log
python - <<'PY'
import json; d=json.load(open('/root/work/data/data_audit.json')); print(json.dumps(d,ensure_ascii=False)[:2000])
PY
echo "=== step5 P1"
tar --exclude='._*' -xzf $ASSETS/v3_params_p1.tar.gz -C $DATA 2>/dev/null
cp $ASSETS/v3_manifest_p1_sha256.txt $DATA/manifest_p1.txt
python tools/make_perturb.py --b-dir $DATA/levir_1024/test/B --output $DATA/perturb_p1 --params $DATA/params_p1 --manifest $DATA/manifest_p1.txt 2>&1 | tee $DATA/logs/step5_p1.log | tail -20
echo "=== step6 P2"
tar --exclude='._*' -xzf $ASSETS/v3p_params_p2.tar.gz -C $DATA 2>/dev/null
python tools/make_perturb.py --b-dir $DATA/levir_1024/test/A --reference B --output $DATA/perturb_p2 --params $DATA/params_p2 --manifest $DATA/manifest_p2_hpc.txt 2>&1 | tee $DATA/logs/step6_p2.log | tail -20
python tools/compare_params.py $DATA/params_p1 $DATA/params_p2 2>&1 | tee $DATA/logs/step6_compare.log | tail -20
echo "=== step7 P3 labels"
python tools/warp_labels.py --labels $DATA/levir_1024/test/label --params $DATA/params_p1 --output $DATA/labels_p3 2>&1 | tee $DATA/logs/step7_p3.log | tail -10
echo "=== step8 common valid"
python tools/common_valid_v3p.py --v3-valid $DATA/perturb_p1/valid_common --warped-labels $DATA/labels_p3 --output $DATA/valid_v3p_hpc 2>&1 | tee $DATA/logs/step8_valid.log | tail -10
mkdir -p $DATA/valid_ref && tar --exclude='._*' -xzf $ASSETS/valid_v3p.tar.gz -C $DATA/valid_ref
ls $DATA/valid_ref
echo "=== step8 compare"
python - <<'PY'
from pathlib import Path
import hashlib
new=Path('/root/work/data/valid_v3p_hpc'); ref=next(p for p in Path('/root/work/data/valid_ref').iterdir() if p.is_dir())
nf=sorted(p.name for p in new.glob('*.png')); rf=sorted(p.name for p in ref.glob('*.png'))
print(len(nf),len(rf), nf==rf)
bad=[n for n in nf if hashlib.sha256((new/n).read_bytes()).hexdigest()!=hashlib.sha256((ref/n).read_bytes()).hexdigest()]
print('字节不同:',len(bad), bad[:5])
raise SystemExit(1 if bad or nf!=rf or len(nf)!=128 else 0)
PY
echo STEPS_3_8_OK
