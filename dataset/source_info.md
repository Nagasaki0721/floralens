# 数据来源与授权说明

- 数据集：TensorFlow Flowers（`flower_photos`，五类花卉照片）
- 官方下载地址：https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz
- 镜像/说明页：https://www.tensorflow.org/datasets/catalog/tf_flowers
- 下载日期：2026-12-27
- 归档文件 SHA-256：`4c54ace7911aaffe13a365c34f650e71dd5bf1be0a58b464e5a7183e3e595d9c`
- 许可：CC-BY 2.0。原归档内 `LICENSE.txt` 列出逐图作者署名与 CC-BY 2.0 许可地址；本项目仅将图片用于非商业课程学习与模型研究，并在提交材料中保留原始许可文件。
- 处理：校验可读性；按 SHA-256 去重；固定随机种子分层抽样；按 70%/15%/15% 独立划分。
- 本课程项目选取：1000 张（每类 200 张）。完整官方数据为 3,670 张，未提交全部原图，仅保留 manifest 与 15 张样例。
- 样例与隐私：报告的 15 张样例经过人工复核，优先选择无近景人物的测试图片；样例导出时去除 EXIF。公开数据集中仍可能存在少量背景人物，本项目不进行人脸识别或身份推断，也不将全部原始图片再次公开。

> 说明：该数据集由 Google 团队从公开渠道收集供教程使用，图片版权归原摄影者，原归档中的 LICENSE.txt 为逐图署名凭证。请不要将本项目图片用于商业发布或再次分发。
