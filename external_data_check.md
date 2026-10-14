# V6 外部数据可得性：官方 ZIP 审计

- 检查日期：2026-10-14。
- [武汉大学 GPCV 官方页面](https://gpcv.whu.edu.cn/data/building_dataset.html)列有独立的 `Building change detection dataset_add.zip` 下载项。页面同时介绍 0.075 m 原始航空影像、0.3 m 和 0.2 m 建筑提取切块；**这些说明不能直接证明变化检测 ZIP 的分辨率**。
- 对官方变化检测 ZIP 的 HTTP HEAD 返回 `200 OK`、`Content-Type: application/zip`、`Content-Length: 5,838,920,506` 字节（约 5.44 GiB）。这份压缩包本身已大于矩池云免费网盘 5 GB；如需下载，应放实例本地盘或本地电脑，不放 `/mnt`。
- 官方服务器支持 HTTP Range（返回 `206 Partial Content`）。读取 ZIP 中央目录和少量成员后，确认共有 7860 个文件，未压缩大小约 7.1 GiB；包括 2012/2016 两期影像、各期建筑标签、独立的 `change_label`，以及 train/test 两个区域。
- 两期 `splited_images` 的 train 各有 1260 张、test 各有 690 张 RGB TIFF，抽样文件尺寸为 512×512。独立变化真值为 train/test 两张整幅 1-bit TIFF；test 文件尺寸 11265×15354，抽样像素值为 0/255。
- 官方 ZIP 内 2012、2016 和变化真值 test 的 `.tfw` 均给出横向 0.2、纵向 −0.2 米/像素；变化真值 TIFF 的 PixelScale 标签也给出 0.2 米/像素。因此这份变化检测 ZIP 是 **0.2 m/像素版本**，不能把页面针对建筑提取原图的 0.075 m 说明套用到它。
- 完整 ZIP 已下载到本地 `data/whu/Building_change_detection_dataset_add.zip`，字节数与官方 HEAD 完全一致；`unzip -tq` 对全部成员检查通过。SHA256：`3c014fff27d7ca814690ea27242fb1aa329521b89fedfd0fdd676954dfd0e2c4`。未找到官方公布的整包哈希，因此这个 SHA256 用于本地留档和重传核对，不宣称与官方哈希匹配。没有做 WHU 训练或测试。后续跨域测试需把 WHU 从 0.2 m 重采样到 LEVIR 的 0.5 m，并从整幅变化真值按空间位置生成标签切块。
