set -euo pipefail
cd /root/work/pkg
cat > assets.sha <<'X'
d946ece69afd6a35b9d3c5c613bfd4ccfd21664db1649e51c73a60b5d42afaee  own_bit_seed0_best_ckpt.pt
5c106cde386e87d4033832f2996f5493238eda96ccf559d1d62760c4de0613f8  resnet18-5c106cde.pth
35c4180aa53206a6cb90775cfc86a72949565ac20654eaea7a0ca90ab27814d7  v3_manifest_p1_sha256.txt
f4af9e23a55c6fd42c68d197f7d74d9aa388406cbdacb5a6220eb260660c9438  v3_params_p1.tar.gz
f1592482914577015485969a0f9dc16f265680fbb751f88ed009c2242feb9ac5  v3p_params_p2.tar.gz
92c24e03c93f34195c356d80ecbfea8fb932b0e65e9ca0073c30888fc30ddf9d  valid_v3p.tar.gz
X
sha256sum -c assets.sha
tar -xzf cd_misalign_269545d.tar.gz -C /root/work/code
ls /root/work/code | head -30
mkdir -p /root/work/data/raw
cp -n /mnt/nndl_cd/raw/test.zip /mnt/nndl_cd/raw/val.zip /mnt/nndl_cd/raw/train.zip /root/work/data/raw/
md5sum /root/work/data/raw/*.zip
