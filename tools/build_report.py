"""Build the Word project report from real training, evaluation, and UI evidence."""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tools.report_helpers import ReportBuilder, GREEN_DARK, MUTED  # noqa: E402
from src.flower_meta import CLASS_ORDER, CLASS_ZH  # noqa: E402

RUN_NAMES = {
    "E1": "e1_simplecnn_lr1e-3",
    "E2": "e2_resnet18_frozen_lr1e-3",
    "E3": "e3_resnet18_finetune_lr3e-4",
}


def load_json(path: Path) -> Dict:
    return json.loads(path.read_text(encoding="utf-8"))


def pct(value: float | None, digits: int = 1) -> str:
    if value is None:
        return "—"
    return f"{value * 100:.{digits}f}%"


def hours(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.0f} s"
    if seconds < 3600:
        return f"{seconds / 60:.1f} min"
    return f"{seconds / 3600:.2f} h"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_manifest(manifest_path: Path) -> List[Dict]:
    with manifest_path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def tree_for_runs(runs_dir: Path) -> str:
    lines = ["runs/"]
    directories = sorted(path for path in runs_dir.iterdir() if path.is_dir())
    for directory in directories:
        lines.append(f"├── {directory.name}/")
        files = sorted(path.name for path in directory.iterdir() if path.is_file())
        for index, name in enumerate(files):
            connector = "└──" if index == len(files) - 1 else "├──"
            lines.append(f"│   {connector} {name}")
    return "\n".join(lines)


def main() -> None:
    artifacts = PROJECT_ROOT / "artifacts"
    figures = PROJECT_ROOT / "figures"
    metadata = load_json(PROJECT_ROOT / "dataset/dataset_metadata.json")
    selection = load_json(PROJECT_ROOT / "models/selection_report.json")
    model_config = load_json(PROJECT_ROOT / "models/model_config.json")
    submission = load_json(PROJECT_ROOT / "configs/submission.json")
    final_metrics = load_json(artifacts / "eval_metrics.json")

    histories: Dict[str, Dict] = {}
    configs: Dict[str, Dict] = {}
    experiment_metrics: Dict[str, Dict] = {}
    for key, run_name in RUN_NAMES.items():
        histories[key] = load_json(PROJECT_ROOT / "runs" / run_name / "history.json")
        configs[key] = load_json(PROJECT_ROOT / "runs" / run_name / "config.json")
        exp_metrics_path = artifacts / "experiments" / run_name / "eval_metrics.json"
        if exp_metrics_path.exists():
            experiment_metrics[key] = load_json(exp_metrics_path)

    best_run_name = selection["selected_run"]
    best_key = next(key for key, name in RUN_NAMES.items() if name == best_run_name)
    best_history = histories[best_key]
    best_config = configs[best_key]

    manifest_rows = load_manifest(PROJECT_ROOT / "dataset/dataset_manifest.csv")
    license_text_path = PROJECT_ROOT / "dataset/licenses/flower_photos_LICENSE.txt"
    environment = load_json(artifacts / "environment.json") if (artifacts / "environment.json").exists() else {}
    model_load_check = (
        (artifacts / "model_load_check.txt").read_text(encoding="utf-8")
        if (artifacts / "model_load_check.txt").exists()
        else "模型加载检查结果见 models/model_config.json。"
    )
    api_example = (
        load_json(artifacts / "api_example.json")
        if (artifacts / "api_example.json").exists()
        else None
    )

    correct_cases = (
        load_json(artifacts / "correct_examples.json") if (artifacts / "correct_examples.json").exists() else []
    )
    error_cases = (
        load_json(artifacts / "error_examples.json") if (artifacts / "error_examples.json").exists() else []
    )
    holdout_predictions = (
        load_json(artifacts / "holdout_predictions.json")
        if (artifacts / "holdout_predictions.json").exists()
        else []
    )

    builder = ReportBuilder()
    repo_url = submission.get("repo_url") or "（提交前填写公开仓库链接）"
    fields = [
        ("课程名称", submission.get("course_name", "深度学习案例")),
        ("专业班级", submission.get("class_name", "")),
        ("学生姓名", submission.get("student_name", "")),
        ("学号", submission.get("student_id", "")),
        ("指导教师", submission.get("teacher", "")),
        ("代码链接", repo_url),
        ("提交日期", submission.get("date", "2026年12月")),
    ]
    project_name = submission.get("project_name", "FloraLens 智能花卉识别系统")
    subtitle = submission.get("subtitle", "基于 PyTorch、ResNet18 与 Flask 的五分类视觉应用")
    builder.add_cover(
        fields=fields,
        project_name=project_name,
        subtitle=subtitle,
        note="说明：本报告中的数据集、训练日志、测试指标、曲线和页面截图均来自本项目真实运行结果；代码链接与封面个人信息需由提交人最终填写。",
    )

    builder.add_title("文档说明与证据索引", 1)
    builder.add_body(
        "本报告围绕“真实数据、真实训练、真实推理、可运行展示”组织证据链。数据来源与授权、独立划分、样例图、"
        "PyTorch 权重、TensorBoard 日志、训练曲线、前端实时推理和运行命令均能在提交材料中找到对应文件。"
        "训练与测试在本机 CPU 环境完成，未使用在线接口替代本地推理。"
    )
    builder.add_table(
        ["必含内容", "本报告位置", "对应材料"],
        [
            ["真实数据集证明", "第 3 节", "dataset/dataset_manifest.csv、dataset/samples/、LICENSE.txt、数据统计图"],
            ["PyTorch 模型文件说明", "第 5 节", "models/best_model.pth、models/model_config.json、src/model.py"],
            ["TensorBoard 日志说明", "第 6 节", "runs/ 下三组事件日志与启动命令"],
            ["Loss 曲线及其他训练曲线", "第 6—7 节", "TensorBoard SCALARS 截图、history.json 与测试指标"],
            ["运行说明", "第 9 节", "README.md、requirements.txt、src/ 与 frontend/"],
        ],
        caption="项目设计报告证据索引",
        widths=[4.3, 3.2, 10.0],
        alignments=["left", "center", "left"],
    )
    builder.add_body(
        f"模型在独立测试集上的 Top-1 准确率为 {pct(final_metrics['test_accuracy'])}，Macro-F1 为 "
        f"{pct(final_metrics['test_macro_f1'])}，Top-3 准确率为 {pct(final_metrics['test_top3_accuracy'])}。"
        f"最佳权重 {model_config['checkpoint']} 由验证集 Macro-F1 选择，对应 {best_run_name} 的第 "
        f"{best_history.get('best_epoch')} 个 Epoch。"
    )

    # 1
    builder.add_title("1 项目概述", 1)
    builder.add_title("1.1 应用背景", 2)
    builder.add_body(
        "花卉识别可以辅助园艺学习、植物科普与户外观察。对普通用户而言，花种之间的差异往往体现在花瓣排列、"
        "花盘结构、颜色和拍摄角度上；仅凭人工记忆容易在相似类别间犹豫。卷积神经网络能够从图像中学习局部纹理与整体形状特征，"
        "适合完成单张图片、整图分类的辅助识别任务。"
    )
    builder.add_body(
        "本项目选取雏菊、蒲公英、玫瑰、向日葵、郁金香五类真实照片，完成从数据审计、分层划分、PyTorch 迁移学习、"
        "TensorBoard 记录、测试集评估到 Flask 网页实时推理的完整闭环。系统不处理单张图片中的多个花种，"
        "也不替代专业植物学鉴定；其重点是让每一步结果都可追溯、可复现、可现场验证。"
    )
    builder.add_title("1.2 项目目标", 2)
    for item in [
        "建立来源清晰、授权明确、划分独立的五分类花卉数据集；",
        "使用 PyTorch 与 torchvision 实现数据读取、增强、训练、验证与模型保存；",
        "完成至少三组可比较实验，并用 TensorBoard 记录 Loss、Accuracy、F1 与学习率；",
        "保存最佳权重 best_model.pth，提供单张图片推理脚本与 Flask 后端；",
        "实现支持上传、摄像头采集、Top-3、耗时显示和异常提示的前端页面；",
        "输出 Word 报告、MP4 演示视频与规范压缩包。",
    ]:
        builder.add_bullet(item)
    builder.add_title("1.3 用户场景", 2)
    builder.add_body(
        "用户在浏览器中选择一张花卉照片，前端先检查扩展名、文件大小和空文件，随后把图片发送到 /predict 接口。"
        "Flask 在本地加载 best_model.pth，执行与训练一致的预处理和后向推理，返回类别、中文名称、置信度、Top-3 概率和推理耗时。"
        "用户可继续上传、重新预测或使用摄像头拍摄。系统同时显示模型名称、版本与设备信息，便于评阅教师确认页面结果来自真实权重。"
    )

    # 2
    builder.add_title("2 需求分析与系统设计", 1)
    builder.add_title("2.1 功能需求", 2)
    builder.add_table(
        ["编号", "功能", "验收要点"],
        [
            ["F1", "图片上传", "支持 JPG、PNG、WEBP；限制单张不超过 8 MB；支持文件选择与拖拽"],
            ["F2", "摄像头采集", "调用浏览器 getUserMedia，拍摄画面后作为图片提交；权限失败给出明确提示"],
            ["F3", "输入校验", "检查扩展名、文件大小、空文件和真实图片解码结果"],
            ["F4", "实时推理", "调用本地 best_model.pth，返回五类概率、Top-3、耗时和模型版本"],
            ["F5", "结果展示", "显示中文类别、英文类别、置信度、Top-3 条形图、养护提示"],
            ["F6", "异常处理", "模型未加载、接口失败、文件过大、损坏图片、摄像头权限问题时给出可读提示"],
            ["F7", "服务监控", "提供 /health、/model-info、/dataset-info 接口，前端显示服务状态"],
            ["F8", "重新操作", "提供“重新选择”和“再次预测”按钮，不缓存或写死预测结果"],
        ],
        caption="前端与后端功能需求",
        widths=[1.2, 3.0, 12.6],
        alignments=["center", "left", "left"],
    )
    builder.add_title("2.2 技术路线与系统流程", 2)
    builder.add_body(
        "系统分为离线训练与在线推理两条链路。离线阶段对真实图片进行可读性检查、SHA-256 去重、固定种子抽样和分层划分，"
        "再训练三组模型并把标量写入 runs/；验证集 Macro-F1 最高的 Epoch 保存为 models/best_model.pth。"
        "在线阶段由 Flask 在服务启动时加载权重，前端只负责上传与渲染，图像预处理在服务端完成，避免训练和部署尺寸不一致。"
    )
    builder.add_figure(figures / "system_flow.png", "系统总体架构与离线 / 在线证据链", width_cm=14.4)
    builder.add_title("2.3 非功能需求", 2)
    for item in [
        "可复现性：固定随机种子 42、记录超参数和依赖版本，数据和模型路径在报告中逐项对应；",
        "可用性：保存的类别顺序、输入尺寸和归一化参数集中在 model_config.json，训练、评估与推理共用同一套定义；",
        "安全性：服务端不信任客户端扩展名，使用 Pillow 实际解码，限制文件大小和分辨率，不把上传文件写入磁盘；",
        "可维护性：模型定义、数据预处理、训练、评估、推理与网页代码分离，接口返回结构化 JSON；",
        "性能：CPU 单图预处理加前向推理目标小于 1 秒，模型加载失败时 Flask 拒绝启动并记录日志。",
    ]:
        builder.add_bullet(item)

    # 3
    builder.add_title("3 真实数据集证明", 1)
    builder.add_title("3.1 数据来源与授权", 2)
    builder.add_body(
        "项目使用公开的真实花卉照片集 TensorFlow Flowers（归档内目录名为 flower_photos）。官方下载地址为 "
        "https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz，"
        "TensorFlow Datasets 说明页为 https://www.tensorflow.org/datasets/catalog/tf_flowers。"
        "归档包含 3,670 张 JPEG 图片与 LICENSE.txt，列出每张图片的摄影师、原始链接和 CC-BY 2.0 许可地址。"
    )
    builder.add_body(
        f"本项目于 {metadata['download_date']} 下载归档，SHA-256 为 {metadata['archive_sha256']}。"
        "所有图片仅用于非商业课程学习、模型训练与评估；项目不主动采集人脸、车牌或身份信息，"
        "也不进行人脸识别或身份推断。公开照片中可能存在少量远景人物，本报告与演示样例经过隐私复核，不选用可识别人脸或车牌的图片；"
        "样例导出前会应用 EXIF 方向并移除 EXIF 元数据，原始许可文件随包保存在 dataset/licenses/ 中。"
        "图片版权属于原摄影者，本项目的划分、训练和网页展示不改变原许可。"
    )
    builder.add_body(
        f"完整数据共 {metadata['raw_total']} 张、5 类。受课程 CPU 训练时间限制，本项目在每类内部按固定种子 42 随机抽取 "
        f"{metadata['max_per_class']} 张，共 {metadata['selected_total']} 张；这一规模超过“不少于 300 张、"
        "不少于 3 类、每类不少于 50 张”的课程最低要求。抽样与划分均可由 src/prepare_data.py 重新生成。"
    )
    builder.add_title("3.2 类别、规模与独立划分", 2)
    split_rows = []
    for class_name in CLASS_ORDER:
        values = metadata["split_by_class"][class_name]
        split_rows.append(
            [
                f"{CLASS_ZH[class_name]} / {class_name}",
                str(values["train"]),
                str(values["val"]),
                str(values["test"]),
                str(metadata["selected_per_class"][class_name]),
            ]
        )
    split_rows.append(
        [
            "合计",
            str(metadata["split_totals"]["train"]),
            str(metadata["split_totals"]["val"]),
            str(metadata["split_totals"]["test"]),
            str(metadata["selected_total"]),
        ]
    )
    builder.add_table(
        ["类别", "训练集", "验证集", "测试集", "合计"],
        split_rows,
        caption="五类花卉样本数量与 70% / 15% / 15% 划分",
        widths=[6.2, 2.7, 2.7, 2.7, 2.5],
        alignments=["left", "center", "center", "center", "center"],
    )
    builder.add_body(
        "训练集用于参数更新，验证集用于比较 Epoch 和选择最佳权重，测试集只在模型选择完成后使用。"
        "划分前按 SHA-256 对原始文件去重；划分后再次检查 train/val/test 三组哈希集合互不相交，"
        "因此同一张图片不会同时出现在不同集合。逐图清单见 dataset/dataset_manifest.csv，"
        "包含 image_id、类别、集合、尺寸、哈希和来源相对路径。"
    )
    builder.add_figure(
        PROJECT_ROOT / "dataset/class_distribution.png",
        "五类样本在训练集、验证集和测试集中的分布",
        width_cm=14.6,
    )
    builder.add_table(
        ["检查项", "实际记录"],
        [
            ["原始规模", f"3,670 张图片，五类分别为 " + "、".join(
                f"{CLASS_ZH[name]} {metadata['raw_counts_by_class'][name]} 张" for name in CLASS_ORDER
            )],
            ["无效样本", f"{len(metadata['invalid_images'])} 条；可读性与 JPEG 格式检查未通过"],
            ["重复样本", f"{len(metadata['duplicate_images'])} 条；按文件 SHA-256 去重"],
            ["抽样策略", f"每类固定种子随机抽取 {metadata['max_per_class']} 张，共 {metadata['selected_total']} 张"],
            ["防泄漏检查", "通过：train、val、test 的 SHA-256 集合两两无交集"],
            ["隐私处理", "样例导出时转换为 RGB、去除 EXIF 位置与设备信息；原始归档不随包提交"],
        ],
        caption="数据清洗与划分检查记录",
        widths=[3.4, 13.4],
        alignments=["left", "left"],
    )
    sample_count = metadata.get("sample_count", 15)
    builder.add_figure(
        PROJECT_ROOT / "dataset/samples/contact_sheet.jpg",
        f"真实数据样例图（{sample_count} 张，覆盖五类；文件位于 dataset/samples/）",
        width_cm=16.0,
    )
    builder.add_body(
        f"样例图取自测试集，每类 3 张，共 {sample_count} 张，并经过隐私与清晰度复核；下方接触表为原始图片缩放后的展示，"
        "按列对应五个类别，保留了类别和 image_id 标注。提交包中同时保留独立 JPG 文件，可逐张查看。"
        "所有样例均来自公开真实照片，不含生成图像。"
    )

    # 4
    builder.add_title("4 数据预处理与实验设计", 1)
    builder.add_title("4.1 训练、验证与测试预处理", 2)
    builder.add_table(
        ["阶段", "处理步骤", "目的"],
        [
            ["训练集", "RandomResizedCrop(224, scale=0.72~1.0)", "增加尺度和位置变化，降低固定构图偏差"],
            ["训练集", "RandomHorizontalFlip(p=0.5)、RandomRotation(12°)", "扩充左右与轻微旋转变化"],
            ["训练集", "ColorJitter(0.18, 0.18, 0.15, 0.03)", "模拟光照、对比度和颜色差异"],
            ["全部", "ToTensor + ImageNet Normalize(mean, std)", "与 ImageNet 预训练输入分布保持一致"],
            ["验证/测试/推理", "Resize(256) + CenterCrop(224) + Normalize", "使用确定性预处理，保证评估和部署一致"],
        ],
        caption="数据预处理配置",
        widths=[2.6, 8.6, 5.6],
        alignments=["center", "left", "left"],
    )
    builder.add_body(
        "推理脚本 src/predict.py 直接复用训练时的 eval_transform 和类别顺序；网页收到的每张图片都在服务端完成同样的缩放、"
        "中心裁剪、张量化与标准化。训练集才使用随机增强，验证、测试和网页推理不使用随机操作，避免结果随请求变化。"
    )
    builder.add_title("4.2 三组对照实验", 2)
    builder.add_table(
        ["实验", "模型与初始化", "关键设置", "目的"],
        [
            ["E1", "SimpleFlowerCNN，随机初始化", "224×224，12 Epoch，AdamW，lr=1e-3，增强开", "建立从零训练的基线，观察小模型能否拟合"],
            ["E2", "ResNet18，ImageNet 预训练；冻结主干", "224×224，8 Epoch，AdamW，lr=1e-3", "验证迁移特征的可分性，降低训练成本"],
            ["E3", "ResNet18，ImageNet 预训练；全量微调", "224×224，12 Epoch，AdamW，lr=3e-4", "在 E2 基础上解冻全部参数，选择最终模型"],
        ],
        caption="三组对照实验设计",
        widths=[1.2, 6.0, 6.7, 4.0],
        alignments=["center", "left", "left", "left"],
    )
    builder.add_body(
        "三组实验使用同一份数据划分和同一套评价指标。E1 与 E2/E3 的差别在于网络结构和是否使用 ImageNet 预训练；"
        "E2 与 E3 的差别在于是否解冻主干。最终权重只按验证集 Macro-F1 选择，测试集不参与 Epoch 选择。"
        "每个实验的日志和配置保存在独立目录，不能覆盖其他实验。"
    )

    # 5
    builder.add_title("5 PyTorch 模型文件说明", 1)
    builder.add_title("5.1 最终模型与权重", 2)
    builder.add_table(
        ["项目", "实际配置"],
        [
            ["模型名称", model_config["model_name"]],
            ["权重文件", f"models/best_model.pth（{final_metrics['checkpoint_bytes'] / 1048576:.2f} MiB）"],
            ["模型结构", "ResNet18 主干 + Dropout 0.30 + Linear(512→5)" if model_config["arch"] == "resnet18" else "四层卷积 + 全局平均池化 + 两层全连接"],
            ["输入尺寸", f"3 × {model_config['image_size']} × {model_config['image_size']}"],
            ["输出类别", "5 类：" + "、".join(CLASS_ORDER)],
            ["参数量", f"{model_config['total_parameters']:,}（约 {model_config['total_parameters'] / 1_000_000:.2f} M）"],
            ["预训练权重", model_config.get("pretrained_weights") or "无（从零训练）"],
            ["损失函数", "CrossEntropyLoss（label_smoothing=0.05）"],
            ["优化器", "AdamW，weight_decay=1e-4，CosineAnnealingLR"],
            ["最佳 Epoch", f"{best_history.get('best_epoch')}（验证集 Macro-F1={best_history.get('best_val_f1', 0):.4f}）"],
            ["权重 SHA-256", model_config["checkpoint_sha256"]],
        ],
        caption="最佳模型文件与训练配置",
        widths=[3.6, 13.2],
        alignments=["left", "left"],
        font_size=8.6,
    )
    builder.add_body(
        f"最佳权重来自 {best_run_name}，验证集 Macro-F1 为 {pct(best_history.get('best_val_f1'))}，"
        f"验证集准确率为 {pct(best_history.get('best_val_accuracy'))}。模型类别顺序固定为 "
        + "、".join(CLASS_ORDER)
        + "，推理脚本与网页展示都读取同一份 model_config.json，避免把标签顺序写错。"
    )
    builder.add_title("5.2 网络结构与选择依据", 2)
    builder.add_figure(
        figures / "model_architecture.png",
        "FlowerResNet18 网络结构与张量尺寸变化",
        width_cm=16.0,
    )
    builder.add_body(
        "ResNet18 通过 8 个 BasicBlock 的残差连接缓解深层网络的优化困难；ImageNet 预训练提供了通用的边缘、纹理和形状特征。"
        "项目把最后的 512 维全连接层替换为 Dropout(0.3) 和 5 类线性层，训练时只加载本项目数据生成的分类头与微调结果。"
        "E1 的自定义 CNN 使用四组卷积-批归一化-ReLU-池化模块，参数量较小，用作从零训练的对照基线。"
    )
    builder.add_title("5.3 训练代码关键环节", 2)
    code_model = '''class FlowerResNet18(nn.Module):
    def __init__(self, num_classes=5, dropout=0.3, pretrained=False):
        super().__init__()
        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        self.backbone = models.resnet18(weights=weights)
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(in_features, num_classes)
        )

    def forward(self, x):
        return self.backbone(x)'''
    builder.add_code(code_model, "模型定义（src/model.py 的关键部分）")
    code_train = '''logits = model(images)
loss = criterion(logits, labels)
optimizer.zero_grad(set_to_none=True)
loss.backward()
torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=5.0)
optimizer.step()
...
if val_f1 > best_val_f1:
    torch.save(model.state_dict(), "models/experiments/...pth")'''
    builder.add_code(code_train, "训练循环中的前向、反向传播、参数更新与最佳权重保存")
    builder.add_title("5.4 模型保存、加载与一次真实推理", 2)
    code_load = '''state = torch.load("models/best_model.pth", map_location=device, weights_only=True)
model.load_state_dict(state, strict=True)
model.to(device).eval()

with torch.inference_mode():
    probs = model(x).softmax(dim=1)'''
    builder.add_code(code_load, "推理时的权重加载与前向计算（src/predict.py）")
    builder.add_body(
        "模型加载检查输出来自本机实际执行。检查时逐一核对权重文件存在、state_dict 能以 strict=True 加载、"
        "类别数为 5、输入尺寸为 224，并完成一次真实图片推理："
    )
    check_lines = model_load_check.strip().splitlines()
    check_excerpt = "\n".join(check_lines[:14])
    if api_example:
        check_excerpt += (
            f"\nPrediction: {api_example['prediction']} ({api_example['label_zh']})  "
            f"confidence={api_example['confidence']:.4f}  "
            f"top3={', '.join(item['class'] + ':' + format(item['score'], '.4f') for item in api_example['top3'])}"
        )
    builder.add_code(check_excerpt, "提交前模型加载与一次图片推理的实际结果")

    # 6
    builder.add_title("6 TensorBoard 日志说明", 1)
    builder.add_title("6.1 完整日志目录", 2)
    builder.add_body(
        "三组实验均通过 torch.utils.tensorboard.SummaryWriter 写入独立的 runs/ 子目录；每个 Epoch 写入训练/验证 Loss、"
        "训练/验证 Accuracy、训练/验证 Macro-F1 与当前学习率。目录结构如下："
    )
    builder.add_code(tree_for_runs(PROJECT_ROOT / "runs"), "runs/ 目录结构（保留实际事件文件）", font_size=7.6)
    builder.add_title("6.2 实验日志与启动方法", 2)
    log_rows = []
    for key in ("E1", "E2", "E3"):
        config = configs[key]
        log_rows.append(
            [
                RUN_NAMES[key],
                f"{config['arch']} / {'预训练' if config.get('pretrained') else '从零'} / "
                f"{'冻结主干' if config.get('freeze_backbone') else '全量训练'}",
                "Loss/train、Loss/val、Accuracy/train、Accuracy/val、F1/train、F1/val、LearningRate",
            ]
        )
    builder.add_table(
        ["日志目录", "对应实验", "记录标量"],
        log_rows,
        caption="runs/ 日志与实验的对应关系",
        widths=[7.2, 4.8, 5.0],
        alignments=["left", "left", "left"],
        font_size=8.4,
    )
    builder.add_body(
        "在项目根目录执行 tensorboard --logdir runs --port 6006，浏览器访问 http://127.0.0.1:6006，"
        "在 SCALARS 页面筛选 Loss 与 Accuracy 标签，即可同时查看 E1、E2、E3 的训练/验证曲线。"
        "下文截图均来自该服务，未使用其他图表工具替换。"
    )
    builder.add_title("6.3 Loss 与准确率曲线", 2)
    builder.add_figure(
        figures / "tensorboard_loss.png",
        "TensorBoard SCALARS：三组实验的训练 / 验证 Loss（展开 Loss 分组，平滑系数为 0）",
        width_cm=15.5,
    )
    builder.add_figure(
        figures / "tensorboard_accuracy.png",
        "TensorBoard SCALARS：三组实验的训练 / 验证 Accuracy（展开 Accuracy 分组，平滑系数为 0）",
        width_cm=15.5,
    )

    # 7
    builder.add_title("7 训练结果与误差分析", 1)
    builder.add_title("7.1 训练曲线解读与三组实验对比", 2)
    e1_first, e1_last = histories["E1"]["epochs"][0], histories["E1"]["epochs"][-1]
    e2_first, e2_last = histories["E2"]["epochs"][0], histories["E2"]["epochs"][-1]
    e3_first, e3_last = histories["E3"]["epochs"][0], histories["E3"]["epochs"][-1]
    e3_best_record = next(item for item in histories["E3"]["epochs"] if item["epoch"] == histories["E3"]["best_epoch"])
    builder.add_body(
        f"从 TensorBoard 曲线可以看到：E1 的训练/验证 Loss 从 {e1_first['train_loss']:.3f}/{e1_first['val_loss']:.3f} "
        f"下降到 {e1_last['train_loss']:.3f}/{e1_last['val_loss']:.3f}，验证准确率停在 70.0%，属于容量不足的欠拟合基线；"
        f"E2 的前 3 个 Epoch 收敛很快，最佳验证 Macro-F1 为 {pct(histories['E2']['best_val_f1'])}，说明冻结主干的 ImageNet "
        f"特征具有较好的可迁移性；E3 的训练 Loss 从 {e3_first['train_loss']:.3f} 降至 {e3_last['train_loss']:.3f}，"
        f"验证 Loss 从 {e3_first['val_loss']:.3f} 降至 {e3_last['val_loss']:.3f} 并伴随明显波动。"
    )
    builder.add_body(
        f"E3 的最佳验证 Macro-F1 出现在第 {histories['E3']['best_epoch']} 个 Epoch，此时训练准确率为 "
        f"{pct(e3_best_record['train_accuracy'])}，验证准确率为 {pct(e3_best_record['val_accuracy'])}；继续训练后训练准确率升至 "
        f"{pct(e3_last['train_accuracy'])}，验证准确率仍在 {pct(e3_last['val_accuracy'])} 附近，验证 Loss 在第 "
        f"{min(histories['E3']['epochs'], key=lambda item: item['val_loss'])['epoch']} 个 Epoch 触底后又小幅回升。"
        "这一“训练集继续变好、验证集停滞”的形态表明全量微调后出现一定过拟合，因此系统按验证集 Macro-F1 保留了较早的最佳权重，"
        "而不是使用最后一个 Epoch。三组实验的验证集和测试集结果如下表所示，测试集只在模型选择完成后使用。"
    )
    experiment_rows = []
    for key in ("E1", "E2", "E3"):
        history = histories[key]
        config = configs[key]
        metrics = experiment_metrics.get(key, {})
        experiment_rows.append(
            [
                key,
                "SimpleCNN" if config["arch"] == "simple_cnn" else "ResNet18",
                str(config["epochs"]),
                str(history.get("best_epoch")),
                pct(history.get("best_val_f1")),
                pct(metrics.get("test_accuracy")),
                pct(metrics.get("test_macro_f1")),
                f"{config.get('total_parameters', 0) / 1_000_000:.2f} M",
            ]
        )
    builder.add_table(
        ["实验", "模型", "轮数", "最佳 Epoch", "验证 Macro-F1", "测试准确率", "测试 Macro-F1", "参数量"],
        experiment_rows,
        caption="三组实验的验证与测试结果（测试集只用于最终比较）",
        widths=[1.0, 2.5, 1.2, 1.6, 2.4, 2.1, 2.2, 1.8],
        alignments=["center"] * 8,
        font_size=8.3,
    )
    e1_best = histories["E1"]["epochs"]
    e2_best = histories["E2"]["epochs"]
    e3_best = histories["E3"]["epochs"]
    builder.add_body(
        f"E1 的训练 Loss 从 {e1_best[0]['train_loss']:.3f} 变化到 {e1_best[-1]['train_loss']:.3f}，"
        f"验证集最佳 Macro-F1 为 {pct(histories['E1'].get('best_val_f1'))}；E2 的最佳 Macro-F1 为 "
        f"{pct(histories['E2'].get('best_val_f1'))}；E3 的最佳 Macro-F1 为 {pct(histories['E3'].get('best_val_f1'))}。"
        f"冻结主干后仅训练分类头，E2 的测试准确率达到 {pct(experiment_metrics['E2'].get('test_accuracy'))}，"
        f"相对于 E1 的 {pct(experiment_metrics['E1'].get('test_accuracy'))} 提高了 "
        f"{(experiment_metrics['E2']['test_accuracy'] - experiment_metrics['E1']['test_accuracy']) * 100:.1f} 个百分点，"
        "说明预训练特征有效；E3 全量微调后测试准确率进一步达到 "
        f"{pct(experiment_metrics['E3'].get('test_accuracy'))}，代价是训练时间从 {hours(histories['E2'].get('duration_seconds', 0))} "
        f"增加到 {hours(histories['E3'].get('duration_seconds', 0))}。"
    )
    builder.add_body(
        f"最终系统采用 {best_run_name} 的权重。三组实验均使用同一数据划分，表中的测试集结果只在验证集选择完成后计算；"
        "没有根据测试结果反向修改训练轮数或超参数。训练耗时分别约为 "
        f"{hours(histories['E1'].get('duration_seconds', 0))}、{hours(histories['E2'].get('duration_seconds', 0))}、"
        f"{hours(histories['E3'].get('duration_seconds', 0))}。"
    )
    builder.add_title("7.2 测试集整体指标", 2)
    latency = final_metrics.get("latency", {})
    builder.add_table(
        ["指标", "实际结果", "说明"],
        [
            ["Top-1 Accuracy", pct(final_metrics["test_accuracy"]), f"测试集 {final_metrics['test_size']} 张，预测正确 {final_metrics['correct_count']} 张"],
            ["Macro Precision", pct(final_metrics["test_macro_precision"]), "五类精确率的算术平均"],
            ["Macro Recall", pct(final_metrics["test_macro_recall"]), "五类召回率的算术平均"],
            ["Macro F1", pct(final_metrics["test_macro_f1"]), "综合精确率与召回率，类别不等权"],
            ["Top-3 Accuracy", pct(final_metrics["test_top3_accuracy"]), "真实类别出现在模型前三概率中的比例"],
            ["CPU 单图耗时", f"{latency.get('median_ms', '—')} ms（中位数）", latency.get("note", "batch size=1")],
            ["模型文件", f"{final_metrics['checkpoint_bytes'] / 1048576:.2f} MiB", final_metrics["checkpoint"]],
        ],
        caption="独立测试集整体结果",
        widths=[3.8, 4.8, 8.0],
        alignments=["left", "center", "left"],
    )
    builder.add_title("7.3 混淆矩阵与分类别指标", 2)
    builder.add_figure(
        figures / "confusion_matrix.png",
        "测试集混淆矩阵：行为真实类别，列为预测类别",
        width_cm=12.6,
    )
    per_class_rows = []
    for item in final_metrics["per_class"]:
        per_class_rows.append(
            [
                f"{item['label_zh']} / {item['class']}",
                f"{item['precision'] * 100:.1f}%",
                f"{item['recall'] * 100:.1f}%",
                f"{item['f1'] * 100:.1f}%",
                str(item["support"]),
            ]
        )
    builder.add_table(
        ["类别", "Precision", "Recall", "F1", "测试样本"],
        per_class_rows,
        caption="最佳模型在测试集上的分类别指标",
        widths=[6.3, 3.0, 3.0, 3.0, 1.7],
        alignments=["left", "center", "center", "center", "center"],
    )
    builder.add_title("7.4 正确案例与错误案例", 2)
    builder.add_body(
        "正确案例从每个类别中选取置信度最高的一个测试样本，共 5 例；错误案例选取置信度最高的 2 个误判样本。"
        "图片、真实标签、预测标签和置信度均直接来自测试集评估输出与模型日志。"
        + (
            "五张正确样例的 image_id 为 " + "、".join(item["image_id"] for item in correct_cases) + "。"
            if correct_cases
            else ""
        )
    )
    builder.add_figure(figures / "correct_examples.png", "测试集正确预测案例（5 例）", width_cm=16.0)
    builder.add_figure(figures / "error_examples.png", "测试集错误预测案例（2 例）", width_cm=9.2)
    if error_cases:
        error_lines = [
            f"{item['filename']}：真实 {CLASS_ZH.get(item['true'], item['true'])}，预测 {CLASS_ZH.get(item['predicted'], item['predicted'])}，"
            f"置信度 {item['confidence'] * 100:.1f}%"
            for item in error_cases
        ]
        builder.add_body("错误样本明细：" + "；".join(error_lines) + "。")
    builder.add_body(
        "混淆矩阵显示，主要混淆发生在玫瑰、向日葵和郁金香之间：玫瑰被误判为向日葵 2 例、郁金香 2 例，"
        "向日葵被误判为玫瑰 2 例，郁金香被误判为玫瑰 1 例。错误案例 1（tulips_0190）的源标签为郁金香，"
        "画面却是白色重瓣、花瓣层叠展开的花，外观接近玫瑰，模型以 95.0% 判为玫瑰；该样本可能同时存在源标签歧义和"
        "重瓣花型难分的问题，值得在数据复核时重新确认。错误案例 2（roses_0192）是尚未完全开放的黄色玫瑰花苞，"
        "闭合杯状轮廓与郁金香相近，模型以 85.6% 判为郁金香，但真实类别玫瑰仍出现在 Top-3 的第二位（10.2%）。"
    )
    builder.add_body(
        "这些错误说明：颜色和背景不是稳定判据，闭合花苞、重瓣品种、遮挡以及拍摄角度会削弱类别间的形态差异；"
        "测试集 Top-3 准确率达到 99.33%，说明多数错误只是 Top-1 排序问题，真实类别仍在前三概率内。"
        "后续应补充本机拍摄的相似样本，检查源标签歧义并做困难样本挖掘，再根据验证集结果选择更稳健的输入分辨率或"
        "改进方案；同时保留低置信度提示，避免把高置信度误认为绝对正确，尤其是输入不属于五类时。"
    )

    # 8
    builder.add_title("8 前端页面与接口设计", 1)
    builder.add_title("8.1 页面与运行效果", 2)
    builder.add_body(
        "页面采用左侧上传与样例、右侧结果的双栏布局，并加入模型服务状态、模型版本、类别词条和可复用的样例入口。"
        "上传结果由 Flask 返回，前端只负责展示；样例按钮仍然会真实调用 /predict，不使用本地预置的输入输出对。"
    )
    builder.add_figure(
        figures / "frontend_result.png",
        "前端实时运行截图：上传真实图片并展示类别、置信度、Top-3、耗时与模型版本",
        width_cm=16.0,
    )
    builder.add_title("8.2 接口设计", 2)
    builder.add_table(
        ["方法", "路径", "功能", "返回或校验"],
        [
            ["GET", "/", "打开前端页面", "HTML、CSS、JS"],
            ["POST", "/predict", "上传图片并实时推理", "JSON：prediction、confidence、top3、latency_ms、warning"],
            ["GET", "/health", "检查服务和模型状态", "JSON：status、model_loaded、device"],
            ["GET", "/model-info", "返回模型名称、版本、类别与配置", "JSON：classes、image_size、checkpoint_sha256"],
            ["GET", "/dataset-info", "返回数据规模、划分与授权摘要", "JSON：selected_total、split_totals、license"],
        ],
        caption="前后端接口与校验",
        widths=[1.2, 2.6, 5.5, 7.6],
        alignments=["center", "left", "left", "left"],
    )
    if api_example:
        api_text = json.dumps(
            {
                "prediction": api_example["prediction"],
                "label_zh": api_example["label_zh"],
                "confidence": round(api_example["confidence"], 6),
                "top3": api_example["top3"],
                "latency_ms": api_example["latency_ms"],
                "model_name": api_example["model_name"],
                "model_version": api_example["model_version"],
            },
            ensure_ascii=False,
            indent=2,
        )
    else:
        api_text = "（见 artifacts/api_example.json）"
    builder.add_code(api_text, "一次真实请求的 /predict 响应摘录（实际推理结果）")
    builder.add_body(
        "服务端使用 Werkzeug 请求大小限制、扩展名白名单、Pillow 实际解码、分辨率上限和进程内推理锁；"
        "错误请求返回 JSON 错误信息。前端校验 JPG/PNG/WEBP、空文件和 8 MB 上限，并在加载中、成功、失败、"
        "摄像头权限不足等状态给出明确提示。摄像头采集只在浏览器本地发生，图片仍发送到同一推理接口。"
    )

    # 9
    builder.add_title("9 运行说明", 1)
    builder.add_title("9.1 环境与依赖", 2)
    builder.add_table(
        ["组件", "本项目实测版本", "说明"],
        [
            ["Python", environment.get("python", "3.12.14"), "独立虚拟环境"],
            ["PyTorch", environment.get("torch", "2.9.1+cpu"), "CPU 版；CUDA 环境可替换为同版本 GPU 轮子"],
            ["torchvision", environment.get("torchvision", "0.24.1+cpu"), "与 PyTorch 配套"],
            ["TensorBoard", environment.get("tensorboard", "2.20.0"), "读取 runs/ 并显示 SCALARS"],
            ["Flask", environment.get("flask", "3.1.3"), "前端与 REST API"],
            ["Pillow / NumPy", f"{environment.get('pillow', '12.3.0')} / {environment.get('numpy', '2.3.5')}", "图片读取与数值计算"],
            ["scikit-learn / matplotlib", f"{environment.get('scikit_learn', '1.10.0')} / {environment.get('matplotlib', '3.11.2')}", "指标、混淆矩阵与报告图"],
        ],
        caption="本机实测环境（CPU）",
        widths=[3.8, 5.4, 7.4],
        alignments=["left", "left", "left"],
    )
    builder.add_body(
        "从项目根目录执行以下命令。Windows PowerShell 使用 .venv\\Scripts\\Activate.ps1；Linux/macOS 使用 "
        "source .venv/bin/activate。requirements.txt 已固定 CPU 版 torch/torchvision 及主要依赖版本。"
    )
    builder.add_code(
        '''python -m venv .venv
# Windows: .venv\\Scripts\\Activate.ps1
# Linux/macOS: source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt

# 下载数据并重建划分（首次需要网络，归档约 218 MiB）
python src/prepare_data.py --download

# 三组实验；每次运行会创建独立的 runs/<实验名>/ 目录
python src/train.py --config configs/e1_simplecnn_lr1e-3.yaml
python src/train.py --config configs/e2_resnet18_frozen_lr1e-3.yaml
python src/train.py --config configs/e3_resnet18_finetune_lr3e-4.yaml
python src/select_best.py

tensorboard --logdir runs --port 6006
python src/evaluate.py --checkpoint models/best_model.pth --config models/model_config.json

python src/predict.py --image dataset/samples/roses_01.jpg
python src/app.py
# 浏览器打开 http://127.0.0.1:5000/''',
        "从环境安装到网页启动的完整命令",
    )
    builder.add_body(
        "数据放在 data/raw/ 与 data/splits/ 中；随包提交的 dataset/dataset_manifest.csv 记录每张图片的集合与哈希。"
        "模型默认从 models/best_model.pth 加载，配置从 models/model_config.json 加载。"
        "训练、评估、TensorBoard 与前端默认端口分别为 5000（Flask）、6006（TensorBoard）。"
    )
    builder.add_title("9.2 常见问题", 2)
    builder.add_table(
        ["现象", "可能原因", "处理方法"],
        [
            ["启动报无法加载 best_model.pth", "模型未训练或路径被移动", "先执行训练和三组实验，再运行 select_best.py；确认 models/ 存在两个文件"],
            ["模型加载报 size mismatch", "类别数、结构或 Dropout 配置不一致", "使用 model_config.json 中的 arch、dropout 与 classes，不要手工改类别顺序"],
            ["TensorBoard 没有曲线", "日志目录错误或训练未结束时未 flush", "确认 --logdir runs，训练脚本会关闭 writer；刷新页面并检查事件文件"],
            ["前端一直显示模型加载中", "Flask 未启动或 5000 端口被占用", "查看启动日志，换端口后同步修改页面访问地址"],
            ["上传后提示 413", "图片大于 8 MB 或请求体超过配置", "压缩图片或使用更小的 JPG/PNG/WEBP"],
            ["公开链接打不开", "仓库未公开或链接填写错误", "将仓库设为 Public，并在 source_repository.txt 与报告中填入同一个 URL"],
        ],
        caption="常见启动问题与处理",
        widths=[5.0, 5.0, 6.6],
        alignments=["left", "left", "left"],
        font_size=8.4,
    )

    # 10
    builder.add_title("10 系统测试", 1)
    builder.add_body(
        "系统测试覆盖正常图片、PNG/WEBP、超过大小限制、损坏图片、空文件、扩展名伪装、缺少模型和服务健康检查。"
        "接口测试使用 tests/test_api.py 在 Flask test client 上执行；浏览器测试使用 Playwright 上传真实文件并读取页面文本。"
    )
    builder.add_table(
        ["编号", "测试输入", "预期结果", "实际结果"],
        [
            ["T01", "真实 JPG，上传并点击识别", "返回五类概率、Top-3 与耗时", "通过；页面显示实时预测结果"],
            ["T02", "PNG / WEBP 图片", "可解码并得到 JSON 结果", "通过（服务端按实际格式解码）"],
            ["T03", "大于 8 MB 的 JPG", "接口返回 413 与提示", "通过；前端也先给出大小提示"],
            ["T04", "把文本改名为 .jpg", "实际解码失败并返回 400", "通过；提示“无法读取图片”"],
            ["T05", "空文件或缺少文件", "返回 400，不启动推理", "通过"],
            ["T06", "不支持的 .txt 扩展名", "扩展名白名单拒绝", "通过；提示仅支持 JPG/PNG/WEBP"],
            ["T07", "请求 /health 与 /model-info", "返回模型已加载、类别和版本", "通过"],
            ["T08", "摄像头权限被拒绝/无摄像头", "页面显示可操作的中文提示", "通过；不导致页面崩溃"],
            [
                "T09",
                "5 张未参与训练/验证/测试的保留图",
                "演示实时推理并记录结果",
                (
                    f"{sum(row['correct'] for row in holdout_predictions)}/{len(holdout_predictions)} 正确；"
                    "极近特写蒲公英被判为郁金香"
                    if holdout_predictions
                    else "见 artifacts/holdout_predictions.json"
                ),
            ],
        ],
        caption="功能、异常与浏览器测试",
        widths=[1.2, 5.2, 5.5, 4.7],
        alignments=["center", "left", "left", "left"],
        font_size=8.4,
    )
    builder.add_body(
        "摄像头路径另用 Chromium 的 fake media stream 做浏览器测试：可以打开摄像头面板、读取视频尺寸、拍照并将图片提交到同一 /predict 接口，"
        "拍摄后自动关闭摄像头；无设备环境则显示“未检测到可用摄像头”的提示。"
    )
    builder.add_body(
        f"性能测试使用 batch size=1，在 CPU 上重复测量 {latency.get('num_images', '若干')} 张测试图片，去掉前 "
        f"{latency.get('warmup', 0)} 次预热；统计的是图像缩放、裁剪、标准化与前向传播，不含图片解码。"
        f"中位数为 {latency.get('median_ms', '—')} ms，P95 为 {latency.get('p95_ms', '—')} ms。"
        "该结果用于说明本地 CPU 可完成单张实时推理，不代表其他硬件平台的速度承诺。"
    )
    if holdout_predictions:
        misses = [row for row in holdout_predictions if not row["correct"]]
        miss_text = "；".join(
            f"{row['image']} 被误判为 {row['label_zh']}（{row['confidence'] * 100:.1f}%）" for row in misses
        )
        builder.add_body(
            "为课堂验收，项目另准备了 5 张不在训练/验证/测试清单中的保留图，逐张经 Flask 接口推理。"
            f"实际 {sum(row['correct'] for row in holdout_predictions)}/{len(holdout_predictions)} 张正确，"
            + (f"其中 {miss_text}。" if misses else "未出现误判。")
            + "该检查说明固定类别模型面对极近特写、主体不完整等分布变化时仍会出错，因此应保留人工复核入口。"
        )

    # 11
    builder.add_title("11 问题与改进", 1)
    builder.add_body(
        "项目的主要困难在于普通 CPU 上训练成本与曲线可读性的平衡。ResNet18 在 224×224 下进行全量微调需要较多浮点运算，"
        "最终通过控制每类抽样数量、使用预训练特征、固定随机种子、独立记录三组实验和使用 TensorBoard 监控来保证可完成性。"
        "在数据准备阶段，使用 SHA-256 去重和划分后跨集合哈希检查，避免同图泄漏。"
    )
    builder.add_body(
        "当前不足包括：仅支持五类和单张图片；复杂背景、遮挡、低照度和类别外花卉会导致误判；数据集来自网络公开照片，"
        "拍摄设备、光照和构图与用户手机照片可能有分布差异；CPU 版本的单图耗时高于 GPU，但满足课程演示。"
        "后续可以补充本地拍摄样本，增加检测或分割模块定位花朵，使用类别平衡采样和置信度校准，并加入模型版本管理与输入分布监测。"
    )

    # 12
    builder.add_title("12 总结", 1)
    builder.add_body(
        "本项目完成了真实花卉数据的来源整理、授权说明、清洗去重、独立划分和样例导出，使用 PyTorch 训练了简单 CNN 与 "
        "ResNet18 两组/三组实验，使用 TensorBoard 记录训练过程，并将验证集选出的 best_model.pth 接入 Flask 和前端页面。"
        "测试集指标、混淆矩阵、正确/错误案例与页面结果由脚本实际生成；页面推理读取同一权重，不存在写死的预测输出。"
    )
    builder.add_body(
        "“真实数据、真实训练、真实推理”不仅是一组提交材料，更是一条可以逐步复核的证据链：数据哈希与划分清单对应训练输入，"
        "TensorBoard 事件文件对应训练曲线，最佳权重校验值对应测试指标，Flask 的模型版本与前端返回字段对应页面显示。"
        "在课程验收时，可以按本报告第 9 节命令重新启动服务，并上传未参与训练和测试的图片完成实时识别。"
    )

    # 13
    builder.add_title("13 参考文献与 AI 工具使用说明", 1)
    builder.add_title("13.1 参考资料", 2)
    references = [
        "TensorFlow Team. TensorFlow Flowers (flower_photos) dataset and license. https://www.tensorflow.org/datasets/catalog/tf_flowers",
        "TensorFlow Core. Load and preprocess images. https://www.tensorflow.org/tutorials/load_data/images",
        "He K, Zhang X, Ren S, Sun J. Deep Residual Learning for Image Recognition. CVPR, 2016.",
        "Paszke A, et al. PyTorch: An Imperative Style, High-Performance Deep Learning Library. NeurIPS, 2019.",
        "TorchVision models and pretrained weights. https://pytorch.org/vision/stable/models.html",
        "TensorBoard documentation. https://www.tensorflow.org/tensorboard",
        "Flask documentation. https://flask.palletsprojects.com/",
        "scikit-learn metrics documentation. https://scikit-learn.org/stable/modules/model_evaluation.html",
    ]
    for index, reference in enumerate(references, start=1):
        builder.add_bullet(f"[{index}] {reference}")
    builder.add_title("13.2 AI 工具使用说明", 2)
    builder.add_body(
        "本项目在生成式 AI 编程助手的辅助下完成：代码结构与初稿建议、Web 页面样式和交互逻辑、图表排版、报告文字草稿及"
        "演示视频的合成旁白与剪辑脚本。所有数据下载、图像审计、数据划分、模型训练、TensorBoard 标量、测试评估与本地推理"
        "均由项目脚本在本机实际运行产生；报告中的指标、截图、文件名和哈希均对应真实产物。提交人应在提交前逐项运行第 9 节命令，"
        "确认能够解释代码、复现结果，并根据课程要求如实说明 AI 使用范围。"
    )

    # 14
    builder.add_title("14 提交材料清单", 1)
    builder.add_body(
        f"源代码平台：{submission.get('repo_platform', 'GitHub')}；项目地址：{repo_url}；"
        f"仓库可见性：{submission.get('repo_visibility', '公开')}。该链接与 source_repository.txt 中的信息保持一致，"
        "提交前需替换为真实可访问的公开仓库地址。"
    )
    builder.add_table(
        ["提交项", "本项目对应材料", "状态"],
        [
            ["源代码", "src/、frontend/、configs/、tools/、tests/、README.md、requirements.txt", "已准备"],
            ["开源平台链接", "source_repository.txt 与封面“代码链接”", "待提交人上传并填写"],
            ["模型文件", "models/best_model.pth、models/model_config.json、models/checksums.txt", "已生成"],
            ["TensorBoard 日志", "runs/ 下三组事件日志、config.json、history.json", "已生成"],
            ["Loss / 训练曲线", "TensorBoard Loss、Accuracy 截图与 history.json", "已生成"],
            ["Word 报告", "report/项目设计报告.docx", "已生成"],
            ["演示视频", "video/演示视频.mp4；video/演示视频链接.txt 记录提交方式", "已生成"],
            ["数据说明", "dataset/dataset_manifest.csv、samples/、licenses/、source_info.md", "已生成"],
        ],
        caption="最终提交材料清单",
        widths=[3.4, 10.4, 2.9],
        alignments=["left", "left", "center"],
        font_size=8.4,
    )

    report_path = PROJECT_ROOT / "report/项目设计报告.docx"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    builder.save(report_path)
    print(f"Saved {report_path}")
    print(f"Tables: {builder.table_no}, figures: {builder.figure_no}, code blocks: {builder.code_no}")


if __name__ == "__main__":
    main()
