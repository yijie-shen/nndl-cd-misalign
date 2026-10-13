# V6 外部数据可得性：当前只完成入口与文件大小检查

- 检查日期：2026-10-13。
- [武汉大学 GPCV 官方页面](https://gpcv.whu.edu.cn/data/building_dataset.html)列有独立的 `Building change detection dataset_add.zip` 下载项。页面同时介绍 0.075 m 原始航空影像、0.3 m 和 0.2 m 建筑提取切块；**这些说明不能直接证明变化检测 ZIP 的分辨率**。
- 对官方变化检测 ZIP 的 HTTP HEAD 返回 `200 OK`、`Content-Type: application/zip`、`Content-Length: 5,838,920,506` 字节（约 5.44 GiB）。这份压缩包本身已大于矩池云免费网盘 5 GB；如需下载，应放实例本地盘或本地电脑，不放 `/mnt`。
- 尚未下载 ZIP，未验证解压目录、A/B/label 格式、实际分辨率或文件内校验和。V6 尚未完成，也未做任何 WHU 训练或测试。
