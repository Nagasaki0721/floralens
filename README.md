# FloraLens 智能花卉识别系统

基于 PyTorch、ResNet18 与 Flask 的五分类花卉图像识别课程项目。

![前端实时识别页面](figures/frontend_result.png)

> **开源平台链接：** 请将本地 Git 仓库推送到 GitHub/Gitee/GitLab 后，把公开地址填写在这里以及 `source_repository.txt` 中。
> 当前模板使用占位地址：`https://github.com/<YOUR_GITHUB_USERNAME>/floralens`（提交前必须替换，不能保留占位符）。

## 项目简介

FloraLens 使用 TensorFlow Flowers（`flower_photos`）中的真实花卉照片，识别 **雏菊、蒲公英、玫瑰、向日葵、郁金香** 五类花卉。系统支持网页上传、拖拽、摄像头采集、Top-3 概率、置信度、推理耗时、模型状态与异常提示；每次预测都由本地 `models/best_model.pth` 实时完成，前端没有写死预测结果。

- 数据集：公开真实照片，CC-BY 2.0，逐图作者见 `dataset/licenses/flower_photos_LICENSE.txt`
- 本课程样本：五类各 200 张，共 1,000 张；训练/验证/测试 = 700/150/150
- 模型：`FlowerResNet18`，ImageNet 预训练 ResNet18 + Dropout(0.3) + Linear(512→5)
- 最终权重：`models/best_model.pth`，验证集 Macro-F1 选择，第 5 个 Epoch，约 11.18 M 参数
- 最终测试：Top-1 **92.67%**（139/150），Macro-F1 **92.65%**，Top-3 **99.33%**
- TensorBoard：`runs/` 中保留三组实验，`history.json` 和 `config.json` 与事件文件并列
- 开发环境：Windows、Python 3.12.14、PyTorch 2.9.1+cpu、torchvision 0.24.1+cpu；未使用 CUDA

## 主要功能

| 功能 | 说明 |
| --- | --- |
| 图片上传 / 拖拽 | 支持 JPG、PNG、WEBP；单张不超过 8 MB |
| 摄像头采集 | 浏览器 `getUserMedia`，无设备或权限不足时显示中文提示 |
| 实时推理 | Flask 加载 `best_model.pth`，返回类别、中文名、置信度、Top-3、耗时 |
| 输入校验 | 前端检查类型、空文件和大小；后端用 Pillow 实际解码并限制分辨率 |
| 服务状态 | `/health`、`/model-info`、`/dataset-info`，页面显示模型版本与就绪状态 |
| 结果操作 | 再次预测、重新选择、错误重试、低置信度人工复核提示 |
| 证据输出 | 评估指标、混淆矩阵、正确/错误案例、TensorBoard 曲线与完整报告 |

## 目录结构

```text
flower-vision/
├── README.md
├── requirements.txt
├── requirements-dev.txt
├── source_repository.txt
├── src/
│   ├── prepare_data.py
│   ├── train.py
│   ├── evaluate.py
│   ├── predict.py
│   ├── model.py
│   ├── data_utils.py
│   ├── select_best.py
│   └── app.py
├── frontend/
│   ├── index.html
│   ├── style.css
│   ├── script.js
│   └── samples/
├── configs/
├── data/                  # 下载与划分结果，大型原始数据不随 ZIP 提交
├── dataset/
│   ├── dataset_manifest.csv
│   ├── dataset_metadata.json
│   ├── licenses/
│   └── samples/
├── runs/                  # TensorBoard 事件文件、config.json、history.json
├── models/
│   ├── best_model.pth
│   └── model_config.json
├── artifacts/             # 指标、混淆矩阵、案例与测试记录
├── figures/               # 报告与 README 使用的真实截图/图表
├── tools/                 # 报告/图表/浏览器测试/视频生成辅助脚本
├── tests/                 # API 与 manifest 测试
├── report/                # Word 项目设计报告
├── video/                 # MP4 演示视频与视频说明
└── demo_images/           # 5 张未参与训练/验证/测试的保留图片
```

## 环境安装

推荐在项目根目录创建独立虚拟环境。

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Linux/macOS 使用 `source .venv/bin/activate`。`requirements.txt` 固定了本项目实测的 CPU 版 PyTorch、torchvision、TensorBoard 和 Flask 版本；`setuptools==80.9.0` 是为了兼容 TensorBoard 2.20.0 对 `pkg_resources` 的依赖。

如需 GPU，可替换 torch/torchvision 为对应 CUDA 版本，训练脚本会自动检测并使用 CUDA；本报告和实测结果使用 CPU。

## 数据集获取与重建

原始归档约 218 MiB，默认下载地址：

<https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz>

```powershell
python src/prepare_data.py --download --max-per-class 200
```

脚本会：

1. 校验归档 SHA-256；
2. 解压到 `data/raw/flower_photos/`；
3. 逐图检查可读性与 JPEG 格式；
4. 按 SHA-256 去重（本次共 3 条重复记录）；
5. 每类固定随机种子 42 抽样 200 张；
6. 按 70% / 15% / 15% 划分到 `data/splits/`；
7. 生成 `dataset/dataset_manifest.csv`、数据统计图、15 张样例与隐私/授权说明。

数据划分完成后的检查结果：训练 700、验证 150、测试 150；训练/验证/测试的 SHA-256 集合两两不相交。完整数据共 3,670 张，原始图片不随课程 ZIP 提交，可用上述命令重建。

## 训练

三组实验使用同一数据划分，随机种子 42：

```powershell
python src/train.py --config configs/e1_simplecnn_lr1e-3.yaml --device cpu
python src/train.py --config configs/e2_resnet18_frozen_lr1e-3.yaml --device cpu
python src/train.py --config configs/e3_resnet18_finetune_lr3e-4.yaml --device cpu
python src/select_best.py
```

每次训练会生成独立的 `runs/<实验名>/` 目录，包含事件文件、config 与 history，并将该实验最佳权重写到 `models/experiments/<实验名>.pth`。`select_best.py` 按验证集 Macro-F1 选择最终权重并复制为 `models/best_model.pth`。

本机实测结果（CPU，i5-12400F）：

| 实验 | 模型 | 训练轮数 | 最佳 Epoch | 验证 Macro-F1 | 测试准确率 | 测试 Macro-F1 | 训练耗时 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| E1 | SimpleFlowerCNN（从零） | 12 | 10 | 70.56% | 70.00% | 69.97% | 3.98 min |
| E2 | ResNet18（冻结主干） | 8 | 7 | 83.98% | 86.67% | 86.66% | 1.98 min |
| E3 | ResNet18（全量微调） | 12 | 5 | 89.35% | 92.67% | 92.65% | 6.02 min |

E3 的训练准确率继续升至 99.86%，验证准确率在 89.33% 附近停滞，出现一定过拟合；最终权重取验证集 Macro-F1 最优的第 5 个 Epoch。

## 评估

```powershell
python src/evaluate.py --checkpoint models/best_model.pth --config models/model_config.json
```

输出写入 `artifacts/`：`eval_metrics.json`、`test_predictions.csv`、`per_class_metrics.csv`、`confusion_matrix.png`、`correct_examples.png`、`error_examples.png`。三组实验的测试结果分别保存在 `artifacts/experiments/<实验名>/`。

测试集共 150 张，最佳模型的混淆矩阵主对角线之外共 11 个错误；主要混淆为玫瑰↔向日葵、玫瑰↔郁金香。错误案例中有一张郁金香被标成玫瑰的图，花型为重瓣展开，存在源标签歧义可能；详见报告 7.4 节。

## TensorBoard

```powershell
tensorboard --logdir runs --port 6006
```

访问 <http://127.0.0.1:6006>，在 **SCALARS** 页面展开 Loss / Accuracy 分组即可同时查看 E1、E2、E3。本项目的三组日志均记录了 `Loss/train`、`Loss/val`、`Accuracy/train`、`Accuracy/val`、`F1/train`、`F1/val` 和 `LearningRate`。`figures/tensorboard_loss.png` 与 `figures/tensorboard_accuracy.png` 是对该页面关闭平滑（0）、启用三组实验后的真实截图。

## 单张图片推理

```powershell
python src/predict.py --image demo_images/acceptance_03_roses.jpg
```

输出为 JSON，包含 `prediction`、`label_zh`、`confidence`、`top3`、`latency_ms`、`model_name`、`model_version`。模型在 CPU 上加载 `best_model.pth`，推理预处理与训练/评估一致。`demo_images/` 中 5 张图片不在训练、验证或测试清单内，可用于课堂验收；实测 4/5 预测正确，其中极近特写的蒲公英被误判为郁金香，结果也记录在 `artifacts/holdout_predictions.json`。

## 启动前端与后端

```powershell
python src/app.py
```

浏览器访问 <http://127.0.0.1:5000/>。默认端口为 5000，可用 `--host`、`--port` 覆盖。模型加载失败时服务会直接报错退出，避免页面显示虚假的“服务就绪”。

接口：

| 方法 | 路径 | 用途 |
| --- | --- | --- |
| GET | `/` | 前端页面 |
| GET | `/health` | 服务与模型状态 |
| GET | `/model-info` | 模型版本、结构、类别、权重校验值 |
| GET | `/dataset-info` | 数据规模、划分与授权摘要 |
| POST | `/predict` | 上传图片并返回实时推理 JSON |

`/predict` 的错误码：400（缺少文件、类型不支持、损坏、空文件）、413（大于 8 MB）、500（服务端异常）。单张图片上限 8 MB；服务端还限制请求体大小、分辨率和实际图像格式。上传图片不写入磁盘。

## 测试

```powershell
python -m pytest -q
python tools/e2e_browser_check.py
```

本项目实测 15 个 Python 测试全部通过，另完成浏览器级上传、重复预测、摄像头不可用、重置并重新选择等检查；摄像头采集路径还用 Chromium fake media stream 验证了打开、读取视频帧、拍摄、提交推理和关闭流程。浏览器测试依赖已安装的 Microsoft Edge 或 Chromium；在其他机器上可先安装 Playwright 浏览器或修改脚本的 `--browser-channel`。

## 模型文件

- `models/best_model.pth`：`state_dict`，五类输出，输入 3×224×224，ResNet18 主干，Dropout 0.3，约 11.18 M 参数。
- `models/model_config.json`：模型结构、类别顺序、中文名、输入尺寸、均值/方差、最佳 Epoch、权重 SHA-256 等部署配置。
- `models/selection_report.json`：三组实验的验证指标和最终选择依据。
- `models/checksums.txt`：关键文件 SHA-256 清单。

训练、评估和推理脚本共用 `src/flower_meta.py` 的类别顺序，`data_utils.py` 的预处理以及 `model.py` 的网络定义，避免训练与部署出现标签/尺寸漂移。

## 已知问题

- 仅支持五类花卉、单张图片中的主要花卉，不检测多个主体，不能识别五类之外的植物；
- 公开数据集存在少量背景人物、源标签歧义、重瓣花型和遮挡照片；样本/案例经过复核，但训练集仍保留公开数据原貌；
- 数据集来自网络拍摄，和手机近拍在光照、背景、品种分布上可能有差异；
- 本机 CPU 训练较慢（三组实验合计约 12 分钟）；E3 出现过拟合倾向，已通过验证集 Macro-F1 选优缓解；
- 摄像头功能依赖浏览器权限，无摄像头环境会显示错误提示，不提供虚拟占位结果。

## 数据授权与学术规范

数据集为 TensorFlow Flowers（`flower_photos`），归档内逐图作者列表与 CC-BY 2.0 许可地址保存在 `dataset/licenses/flower_photos_LICENSE.txt`。本项目仅用于非商业课程学习，不再分发全部原始图片；报告中的截图、指标和日志均来自真实运行。详细 AI 工具使用说明见报告第 13 节。

## 提交前还需完成的事项

1. 将本地 Git 仓库推送到 GitHub/Gitee/GitLab 并设为公开；
2. 把真实仓库链接填入 `source_repository.txt`、本 README 顶部和报告封面/第 14 节；
3. 补充封面上的班级、姓名、学号、指导教师；
4. 将 `video/演示视频.mp4` 放入压缩包，并按 `班级_项目名称.zip` 命名。

这些信息涉及个人身份和外部平台账号，模板没有擅自编造；请按课程要求填写后提交。
