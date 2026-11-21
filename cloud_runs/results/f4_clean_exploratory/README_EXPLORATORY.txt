EXPLORATORY（登记里没有规定的探索性分析）：ECC 配准在 clean 图（A 未扰动）上的代价。
来源：决策会话转达、用户批准。2026-11-21 在云端实例 qgyL8l（RTX 4090）上产生，代码包 2f954c3（= 新哈希 c763b29，tools/register_a_to_b.py SHA256 33d7c3ff…，与仓库一致）。
做法：F4 代码原样（tools/register_a_to_b.py，经 cloud_ops/queue/register_clean_exploratory.py 导入），只做运行所需的最小扩展：
  1. 条件列表加入 'clean'；
  2. clean 没有扰动族，ECC 运动模型取【平移】（与 T、L 族相同）——这是一处需决策会话确认的选择；
  3. 已知位移取精确零（临时参数目录写入单位平移矩阵，仓库里的 clean 元数据没有 matrix 字段）。
  其余（ECC 尺度/终止条件/掩膜、拒绝规则、--v7 列、有效区、日志格式）均为 F4 代码。
版本：主版本（不加拒绝规则）、ECC + --reject-rule；各 128 行日志、无缺失。
TAG：regclean_ecc_bit_seed{0,1}、regcleanrej_ecc_bit_seed{0,1}；每组 P2_clean 目录：2048 张预测、cm_per_image.npz、metrics.json。
文件：small/（metrics、cm、配准日志）、pred/（预测掩码）、clean_valid.tar.gz 及解压目录 main/、rej/（配准后有效区）、valid_sha256.txt。
