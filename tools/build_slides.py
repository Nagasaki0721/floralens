"""Create 1600x900 opening/evidence slides for the screen-recorded video."""

from __future__ import annotations

import base64
import json
from pathlib import Path

from playwright.sync_api import sync_playwright

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT = PROJECT_ROOT / "videos_work/slides"
OUT.mkdir(parents=True, exist_ok=True)


def data_uri(path: Path) -> str:
    suffix = path.suffix.lower()
    mime = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}.get(suffix, "image/jpeg")
    return f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode('ascii')}"


def logo_svg() -> str:
    return """
    <svg class="logo-mark" viewBox="0 0 32 32" aria-hidden="true">
      <g fill="none" stroke="currentColor" stroke-width="1.6">
        <path d="M16 29V14"/>
        <path d="M16 21c-5.2-.2-8.7-2.6-9.6-6.8 4.3-.5 7.9 1.8 9.6 6.8Z"/>
        <path d="M16 17.6c.8-4.7 3.7-7.3 8.4-7.7-.1 4.5-3 7.5-8.4 7.7Z"/>
        <circle cx="16" cy="9.2" r="2.6"/>
        <path d="M16 3.9c1.9 1.9 1.9 4.1 0 6-1.9-1.9-1.9-4.1 0-6Z"/>
        <path d="M22.4 6.7c.3 2.7-1.1 4.6-3.9 5.2-.5-2.8.9-4.7 3.9-5.2Z"/>
        <path d="M9.6 6.7c3 .5 4.4 2.4 3.9 5.2-2.8-.6-4.2-2.5-3.9-5.2Z"/>
      </g>
    </svg>"""


BASE_CSS = """
* { box-sizing: border-box; }
html, body { margin: 0; padding: 0; width: 1600px; height: 900px; overflow: hidden; }
body {
  position: relative;
  color: #1d2d22;
  background: linear-gradient(135deg, #fbf8ef 0%, #f4f0e4 60%, #eef2e4 100%);
  font-family: "Microsoft YaHei", "Segoe UI", sans-serif;
  -webkit-font-smoothing: antialiased;
}
body::before {
  content: "";
  position: absolute; inset: 0;
  opacity: .22;
  background-image: radial-gradient(rgba(41,76,53,.23) .7px, transparent .7px);
  background-size: 7px 7px;
  pointer-events: none;
}
.ambient { position: absolute; border-radius: 50%; filter: blur(4px); pointer-events: none; }
.ambient.one { width: 560px; height: 560px; right: -190px; top: -260px; background: radial-gradient(circle, rgba(231,190,111,.28), transparent 68%); }
.ambient.two { width: 470px; height: 470px; left: -230px; bottom: -250px; background: radial-gradient(circle, rgba(163,188,136,.3), transparent 68%); }
.topbar {
  position: absolute; left: 64px; right: 64px; top: 30px;
  display: flex; align-items: center; justify-content: space-between;
  color: #4e5c4c; font-size: 14px; letter-spacing: .03em;
  padding-bottom: 18px; border-bottom: 1px solid rgba(191,183,161,.62);
}
.brand { display: flex; align-items: center; gap: 11px; }
.logo-mark { width: 34px; height: 34px; color: #f8f4e8; background: #294c35; padding: 7px; border-radius: 11px 11px 11px 5px; }
.brand strong { font-family: Georgia, "Times New Roman", serif; font-size: 22px; color: #294c35; letter-spacing: .01em; }
.brand span { color: #8b8f81; font-size: 11px; letter-spacing: .16em; display: block; margin-top: 2px; }
.slide-no { color: #a28850; font-size: 12px; letter-spacing: .16em; }
.footer {
  position: absolute; left: 64px; right: 64px; bottom: 28px;
  display: flex; justify-content: space-between; align-items: center;
  color: #8a8e80; font-size: 12px; letter-spacing: .03em;
}
.footer .rule { flex: 1; height: 1px; background: rgba(191,183,161,.55); margin: 0 18px; }
.eyebrow { color: #9c7b39; font-size: 12px; font-weight: 700; letter-spacing: .2em; text-transform: uppercase; }
h1, h2, h3 { margin: 0; font-family: "STZhongsong", "Songti SC", "SimSun", serif; font-weight: 400; }
h2 { font-size: 51px; line-height: 1.15; color: #294c35; letter-spacing: -.02em; }
.sub { color: #687163; font-size: 19px; line-height: 1.6; margin-top: 13px; }
.card { background: rgba(255,253,247,.86); border: 1px solid rgba(214,204,183,.85); border-radius: 18px; box-shadow: 0 10px 25px rgba(56,72,55,.06); }
.pill { display: inline-flex; align-items: center; gap: 7px; padding: 6px 12px; border-radius: 999px; border: 1px solid #cfd8c1; background: rgba(255,253,247,.55); color: #4e664f; font-size: 13px; }
.pill.gold { border-color: #dfc991; background: #fbf0d5; color: #8d6d2c; }
.num { font-family: Georgia, "Times New Roman", serif; font-size: 70px; line-height: 1; color: #294c35; font-weight: 400; }
.small-num { font-family: Georgia, serif; font-size: 34px; line-height: 1; color: #294c35; }
.label { color: #8d9284; font-size: 12px; letter-spacing: .04em; }
.accent { color: #d0a140; }
"""


def chrome(slide_no: str, page_label: str) -> str:
    return f"""
    <div class="ambient one"></div><div class="ambient two"></div>
    <div class="topbar">
      <div class="brand">{logo_svg()}<div><strong>FloraLens</strong><span>智能花卉识别</span></div></div>
      <div class="slide-no">DEEP LEARNING CASE PROJECT &nbsp; / &nbsp; {slide_no}</div>
    </div>
    <div class="footer"><span>FloraLens · PyTorch 五分类花卉识别</span><span class="rule"></span><span>{page_label}</span></div>
    """


def intro_slide() -> str:
    hero = data_uri(PROJECT_ROOT / "frontend/samples/hero_flower.jpg")
    return f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><style>{BASE_CSS}
    .content {{ position: absolute; left: 80px; top: 140px; width: 900px; }}
    .title-top {{ margin-top: 25px; }}
    h1 {{ font-size: 86px; line-height: 1.05; letter-spacing: -.035em; color: #294c35; }}
    h1 em {{ font-style: normal; }}
    .title-sub {{ margin-top: 16px; font-family: "Microsoft YaHei", sans-serif; font-size: 25px; color: #53604f; letter-spacing: .02em; }}
    .chips {{ display: flex; gap: 12px; margin-top: 36px; }}
    .chips .pill {{ font-size: 15px; padding: 9px 16px; }}
    .hero-wrap {{ position: absolute; right: 88px; top: 142px; width: 470px; height: 608px; }}
    .hero-frame {{ width: 100%; height: 100%; border: 1.5px solid rgba(66,94,74,.7); border-radius: 235px 235px 25px 25px; padding: 13px 13px 75px; background: rgba(255,251,240,.78); transform: rotate(1.5deg); box-shadow: 24px 26px 0 rgba(207,197,172,.3), 0 25px 55px rgba(53,72,52,.12); }}
    .hero-frame img {{ width: 100%; height: 100%; object-fit: cover; border-radius: 220px 220px 15px 15px; filter: saturate(.92); }}
    .hero-label {{ position: absolute; left: 30px; right: 30px; bottom: 26px; display: flex; justify-content: space-between; align-items: baseline; color: #4c624f; font-size: 12px; letter-spacing: .12em; }}
    .hero-label small {{ color: #8c9182; letter-spacing: 0; }}
    .stamp {{ position: absolute; right: -25px; bottom: 15px; padding: 11px 18px; border: 1px solid rgba(41,76,53,.2); border-radius: 999px; background: #fffaf0; color: #294c35; font-family: Consolas, monospace; font-size: 11px; box-shadow: 0 10px 22px rgba(45,66,47,.1); transform: rotate(-3deg); }}
    .note {{ position: absolute; left: 80px; margin-top: 33px; color: #8c907f; font-size: 13px; }}
    .rec {{ display: inline-flex; align-items: center; gap: 7px; color: #8b6d32; }}
    .rec i {{ width: 8px; height: 8px; border-radius: 50%; background: #d0a140; box-shadow: 0 0 0 4px rgba(208,161,64,.16); }}
    </style></head><body>{chrome('01 / 05', '屏幕录制 · 真实运行')}
    <div class="content"><div class="eyebrow">IMAGE CLASSIFICATION · COURSE PROJECT</div>
      <h1 class="title-top">识花，也读懂<br>它的名字</h1>
      <div class="title-sub">FloraLens 智能花卉识别系统</div>
      <div class="title-sub" style="font-size:18px;color:#727b6e;margin-top:14px;">基于 PyTorch、ResNet18 与 Flask 的五分类视觉应用</div>
      <div class="chips"><span class="pill">5 类花卉</span><span class="pill">1,000 张真实图像</span><span class="pill gold">3 组对照实验</span></div>
      <div class="note"><span class="rec"><i></i>屏幕录制与模型实测 · 合成旁白</span></div>
    </div>
    <div class="hero-wrap"><div class="hero-frame"><img src="{hero}" alt="真实花卉样例"><div class="hero-label"><span>REAL DATA</span><small>测试集样例 · CC-BY 2.0</small></div></div><div class="stamp">PyTorch · ResNet18 · 5 classes</div></div>
    </body></html>"""


def dataset_slide() -> str:
    images = [
        ("雏菊", "daisy", "dataset/samples/daisy_01.jpg"),
        ("蒲公英", "dandelion", "dataset/samples/dandelion_01.jpg"),
        ("玫瑰", "roses", "dataset/samples/roses_01.jpg"),
        ("向日葵", "sunflowers", "dataset/samples/sunflowers_01.jpg"),
        ("郁金香", "tulips", "dataset/samples/tulips_01.jpg"),
    ]
    tiles = "".join(
        f'<div class="tile"><img src="{data_uri(PROJECT_ROOT / path)}" alt="{zh}"><div class="tile-label"><b>{zh}</b><span>{latin}</span></div></div>'
        for zh, latin, path in images
    )
    return f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><style>{BASE_CSS}
    .inner {{ position: absolute; left: 80px; right: 80px; top: 133px; }}
    .sub {{ max-width: 1080px; }}
    .grid {{ display: grid; grid-template-columns: 510px 1fr; gap: 60px; margin-top: 37px; }}
    .stats {{ display: flex; flex-direction: column; gap: 21px; }}
    .bigstat {{ padding: 24px 28px; }}
    .fromto {{ display: flex; align-items: center; gap: 18px; }}
    .arrow {{ color: #b18c48; font-size: 28px; }}
    .splits {{ display: flex; gap: 11px; margin-top: 14px; }}
    .split {{ flex: 1; padding: 12px 12px 13px; background: #f0f4e9; border-radius: 13px; }}
    .split b {{ display: block; font-family: Georgia, serif; font-size: 31px; color: #294c35; font-weight: 400; }}
    .split span {{ color: #7e8778; font-size: 12px; }}
    .lic {{ padding: 17px 21px; line-height: 1.65; color: #697263; font-size: 13px; }}
    .lic strong {{ color: #3d5b42; }}
    .tiles {{ display: grid; grid-template-columns: repeat(5, 1fr); gap: 13px; align-content: start; }}
    .tile {{ overflow: hidden; background: #fffdf7; border: 1px solid #d8cfbd; border-radius: 16px; box-shadow: 0 7px 16px rgba(57,79,58,.07); }}
    .tile img {{ width: 100%; height: 170px; object-fit: cover; display: block; }}
    .tile-label {{ padding: 10px 12px 12px; }}
    .tile-label b {{ display: block; font-size: 16px; font-weight: 500; color: #36543d; }}
    .tile-label span {{ display: block; color: #8a9082; font-family: Georgia, serif; font-style: italic; font-size: 12px; margin-top: 3px; }}
    .strip {{ grid-column: 1 / -1; display: flex; gap: 13px; margin-top: 2px; }}
    .strip .tile {{ flex: 1; }}
    .strip .tile img {{ height: 190px; }}
    .quote {{ margin-top: 5px; color: #929686; font-size: 12px; line-height: 1.6; }}
    </style></head><body>{chrome('02 / 05', '真实数据 · 独立划分')}
    <div class="inner"><div class="eyebrow">DATASET · CC-BY 2.0</div><h2 style="margin-top:12px;">五类真实照片，独立划分，来源可查</h2>
      <div class="sub">TensorFlow Flowers 原始数据 3,670 张；课程项目固定每类 200 张。</div>
      <div class="grid">
        <div class="stats">
          <div class="card bigstat"><div class="label">FULL ARCHIVE → COURSE SUBSET</div><div class="fromto"><span class="num">3,670</span><span class="arrow">→</span><span class="num">1,000</span></div><div class="label" style="margin-top:7px;">张真实图像 · 五类 · 每类 200 张</div></div>
          <div class="card" style="padding:20px 25px 21px;"><div class="label">INDEPENDENT SPLIT</div><div class="splits"><div class="split"><b>700</b><span>训练集</span></div><div class="split"><b>150</b><span>验证集</span></div><div class="split"><b>150</b><span>测试集</span></div></div></div>
          <div class="card lic"><strong>CC-BY 2.0</strong> · 逐图作者名单随包保留<br>SHA-256 去重；train / val / test 哈希两两不相交<br>样例经隐私复核并移除 EXIF</div>
        </div>
        <div>
          <div class="tiles">{tiles}</div>
          <div class="strip">
            <div class="tile"><img src="{data_uri(PROJECT_ROOT / 'dataset/samples/daisy_02.jpg')}" alt="雏菊样例"><div class="tile-label"><b>雏菊</b><span>daisy · sample 02</span></div></div>
            <div class="tile"><img src="{data_uri(PROJECT_ROOT / 'dataset/samples/dandelion_02.jpg')}" alt="蒲公英样例"><div class="tile-label"><b>蒲公英</b><span>dandelion · sample 02</span></div></div>
            <div class="tile"><img src="{data_uri(PROJECT_ROOT / 'dataset/samples/roses_02.jpg')}" alt="玫瑰样例"><div class="tile-label"><b>玫瑰</b><span>roses · sample 02</span></div></div>
            <div class="tile"><img src="{data_uri(PROJECT_ROOT / 'dataset/samples/sunflowers_02.jpg')}" alt="向日葵样例"><div class="tile-label"><b>向日葵</b><span>sunflowers · sample 02</span></div></div>
            <div class="tile"><img src="{data_uri(PROJECT_ROOT / 'dataset/samples/tulips_02.jpg')}" alt="郁金香样例"><div class="tile-label"><b>郁金香</b><span>tulips · sample 02</span></div></div>
          </div>
          <div class="quote">样例来自实际下载的公开数据集，未使用生成图像；完整数据可凭脚本重建。</div>
        </div>
      </div>
    </div>
    </body></html>"""


def model_slide() -> str:
    arch = data_uri(PROJECT_ROOT / "figures/model_architecture.png")
    return f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><style>{BASE_CSS}
    .inner {{ position: absolute; left: 80px; right: 80px; top: 133px; }}
    .grid {{ display: grid; grid-template-columns: 720px 1fr; gap: 37px; margin-top: 38px; align-items: start; }}
    .arch-panel {{ padding: 20px 18px 12px; }}
    .arch-panel img {{ width: 100%; display: block; }}
    .arch-cap {{ color: #858d7e; font-size: 12px; margin-top: 4px; }}
    .runs {{ display: flex; flex-direction: column; gap: 13px; }}
    .run {{ padding: 16px 20px 17px; display: flex; align-items: center; justify-content: space-between; gap: 16px; }}
    .run .name {{ font-size: 14px; color: #263e2c; font-weight: 600; }}
    .run .meta {{ font-size: 12px; color: #899083; margin-top: 4px; }}
    .run .score {{ font-family: Georgia, serif; font-size: 31px; color: #294c35; white-space: nowrap; }}
    .run.best {{ border-color: #c9a259; background: #fffaeb; }}
    .bestline {{ margin-top: 16px; padding: 16px 20px; border-left: 3px solid #c49a43; background: rgba(250,240,214,.72); color: #5e502f; font-size: 13px; line-height: 1.65; }}
    .bestline b {{ color: #3b4d37; }}
    .mini {{ display: flex; gap: 10px; margin-top: 23px; }}
    .mini .pill {{ font-size: 12px; }}
    .code {{ margin-top: 19px; padding: 15px 18px; border-radius: 13px; background: #f4f0e4; border: 1px solid #ded6c5; color: #465647; font-family: Consolas, "SFMono-Regular", monospace; font-size: 12px; line-height: 1.7; white-space: pre-wrap; }}
    .code span {{ color: #a08045; }}
    </style></head><body>{chrome('03 / 05', '模型与训练 · 真实日志')}
    <div class="inner"><div class="eyebrow">PYTORCH · RESNET18 · TRANSFER LEARNING</div><h2 style="margin-top:12px;">从 ImageNet 迁移到五类花卉</h2>
      <div class="sub">ResNet18 主干 + Dropout(0.3) + Linear(512→5)；输入 3×224×224；参数量约 11.18 M。</div>
      <div class="grid">
        <div class="card arch-panel"><img src="{arch}" alt="ResNet18 结构"><div class="arch-cap">ImageNet 预训练权重 ResNet18_Weights.IMAGENET1K_V1；训练时替换分类头。</div></div>
        <div class="runs">
          <div class="card run"><div><div class="name">E1 · SimpleFlowerCNN</div><div class="meta">从零训练 · 12 轮 · AdamW · lr 1e-3</div></div><div class="score">70.00%</div></div>
          <div class="card run"><div><div class="name">E2 · ResNet18 冻结主干</div><div class="meta">仅训练分类头 · 8 轮 · AdamW · lr 1e-3</div></div><div class="score">86.67%</div></div>
          <div class="card run best"><div><div class="name">E3 · ResNet18 全量微调</div><div class="meta">12 轮 · AdamW · lr 3e-4 · 最佳 Epoch 5</div></div><div class="score">92.67%</div></div>
          <div class="bestline"><b>最终权重：</b>models/best_model.pth<br>验证集 Macro-F1 89.35%；测试集 Top-1 92.67%；Top-3 99.33%。</div>
        </div>
      </div>
      <div class="mini"><span class="pill">随机种子 42</span><span class="pill">CosineAnnealingLR</span><span class="pill">label_smoothing 0.05</span><span class="pill gold">TensorBoard 全程记录</span></div>
      <div class="code"><span>[actual]</span> epoch 05/12  loss 0.2902/0.5491  acc 0.9900/0.8933  f1 0.9900/0.8935  *best*<br><span>[selection]</span> best validation macro-F1: 0.8935  ·  final test Top-1: 0.9267</div>
    </div>
    </body></html>"""


def results_slide() -> str:
    confusion = data_uri(PROJECT_ROOT / "figures/confusion_matrix.png")
    return f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><style>{BASE_CSS}
    .inner {{ position: absolute; left: 80px; right: 80px; top: 133px; }}
    .metrics {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 17px; margin-top: 32px; }}
    .metric {{ padding: 19px 24px 21px; }}
    .metric .val {{ font-family: Georgia, serif; font-size: 45px; line-height: 1.05; color: #294c35; }}
    .metric .lbl {{ margin-top: 5px; color: #828a7c; font-size: 13px; }}
    .lower {{ display: grid; grid-template-columns: 505px 1fr; gap: 38px; margin-top: 25px; align-items: start; }}
    .conf {{ padding: 13px 15px 8px; }}
    .conf img {{ width: 100%; display: block; }}
    .errors {{ display: flex; flex-direction: column; gap: 15px; }}
    .err {{ display: flex; gap: 17px; padding: 16px 18px; }}
    .err img {{ width: 180px; height: 160px; object-fit: cover; border-radius: 10px; flex: 0 0 auto; }}
    .err h3 {{ font-family: "Microsoft YaHei", sans-serif; font-size: 16px; font-weight: 600; color: #96412f; margin-top: 3px; }}
    .err p {{ margin: 7px 0 0; color: #6c7568; font-size: 13px; line-height: 1.6; }}
    .err .tag {{ display: inline-block; margin-top: 9px; padding: 3px 8px; border-radius: 5px; background: #f5e3dd; color: #96412f; font-size: 11px; }}
    .note {{ margin-top: 15px; color: #858c7f; font-size: 13px; line-height: 1.6; }}
    </style></head><body>{chrome('04 / 05', '独立测试 · 误差分析')}
    <div class="inner"><div class="eyebrow">HELD-OUT TEST · 150 IMAGES</div><h2 style="margin-top:12px;">92.67% 的 Top-1，错误集中在相似花型</h2>
      <div class="metrics">
        <div class="card metric"><div class="val">92.67%</div><div class="lbl">Top-1 Accuracy · 139 / 150</div></div>
        <div class="card metric"><div class="val">92.65%</div><div class="lbl">Macro-F1</div></div>
        <div class="card metric"><div class="val">99.33%</div><div class="lbl">Top-3 Accuracy</div></div>
      </div>
      <div class="lower">
        <div class="card conf"><img src="{confusion}" alt="混淆矩阵"></div>
        <div class="errors">
          <div class="card err"><img src="{data_uri(PROJECT_ROOT / 'data/splits/test/tulips/7166552648_28b6dce578.jpg')}" alt="错误案例 1"><div><h3>郁金香 → 玫瑰</h3><p>白色重瓣花，花瓣层叠展开，外观接近玫瑰；模型置信度 95.0%，同时可能存在源标签歧义。</p><span class="tag">错误案例 1 · p=0.95</span></div></div>
          <div class="card err"><img src="{data_uri(PROJECT_ROOT / 'data/splits/test/roses/17090993740_fcc8b60b81.jpg')}" alt="错误案例 2"><div><h3>玫瑰 → 郁金香</h3><p>闭合杯状花苞与郁金香相近；真实类别仍在 Top-3 第 2 位（10.2%），模型置信度 85.6%。</p><span class="tag">错误案例 2 · p=0.86</span></div></div>
        </div>
      </div>
      <div class="note">类别之间的混淆主要发生在玫瑰、向日葵和郁金香；Top-3 99.33% 说明多数错误只是排序问题。</div>
    </div>
    </body></html>"""


def summary_slide() -> str:
    return f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><style>{BASE_CSS}
    .inner {{ position: absolute; left: 80px; right: 80px; top: 140px; }}
    .cols {{ display: grid; grid-template-columns: 1.08fr .92fr; gap: 48px; margin-top: 44px; }}
    .done {{ display: flex; flex-direction: column; gap: 14px; }}
    .done-item {{ display: flex; align-items: flex-start; gap: 15px; padding: 16px 20px; }}
    .tick {{ display: grid; place-items: center; flex: 0 0 auto; width: 26px; height: 26px; border-radius: 50%; background: #e4eedb; color: #3c6b47; font-size: 15px; }}
    .done-item b {{ display: block; color: #2d4935; font-size: 17px; }}
    .done-item span {{ display: block; color: #7b8375; font-size: 13px; margin-top: 4px; line-height: 1.5; }}
    .next {{ padding: 26px 28px; background: #fffaed; border-color: #d8bd81; }}
    .next h3 {{ font-family: "STZhongsong", "SimSun", serif; font-size: 31px; color: #6b5228; margin: 0 0 16px; }}
    .next p {{ color: #7d6c49; font-size: 14px; line-height: 1.75; margin: 0 0 16px; }}
    .next .pill {{ font-size: 12px; margin: 4px 5px 0 0; }}
    .end {{ margin-top: 44px; color: #a2854a; font-size: 13px; letter-spacing: .06em; }}
    </style></head><body>{chrome('05 / 05', '总结 · 可复核的证据链')}
    <div class="inner"><div class="eyebrow">REAL DATA · REAL TRAINING · REAL INFERENCE</div><h2 style="margin-top:12px;">一条可复核的完整闭环</h2>
      <div class="cols">
        <div class="done">
          <div class="card done-item"><span class="tick">✓</span><div><b>真实数据与独立划分</b><span>公开 CC-BY 2.0 照片；SHA-256 去重；700 / 150 / 150。</span></div></div>
          <div class="card done-item"><span class="tick">✓</span><div><b>可复现训练与证据</b><span>三组实验、TensorBoard 日志、Best Checkpoint、SHA-256 校验。</span></div></div>
          <div class="card done-item"><span class="tick">✓</span><div><b>本地实时推理</b><span>Flask + 前端；Top-3、置信度、耗时、模型版本、异常提示。</span></div></div>
          <div class="card done-item"><span class="tick">✓</span><div><b>独立测试与误差分析</b><span>混淆矩阵、5 个正确案例、2 个错误案例和原因分析。</span></div></div>
        </div>
        <div class="card next"><h3>仍可改进</h3><p>只支持五类、单张图片；极端特写、重瓣花型、遮挡和类别外植物仍可能误判。</p><p>后续可补充本机拍摄样本、复核源标签、做困难样本挖掘，并加入目标检测、分割或置信度校准。</p><span class="pill gold">真实数据</span><span class="pill gold">真实训练</span><span class="pill gold">真实推理</span><div class="end">谢谢观看 · FloraLens</div></div>
      </div>
    </div>
    </body></html>"""


def main() -> None:
    slides = {
        "slide_01_intro": intro_slide(),
        "slide_02_dataset": dataset_slide(),
        "slide_03_model": model_slide(),
        "slide_04_results": results_slide(),
        "slide_05_summary": summary_slide(),
    }
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel="msedge", headless=True, args=["--disable-gpu"])
        context = browser.new_context(viewport={"width": 1600, "height": 900}, device_scale_factor=1, locale="zh-CN")
        page = context.new_page()
        for name, html in slides.items():
            path = OUT / f"{name}.html"
            path.write_text(html, encoding="utf-8")
            page.set_content(html, wait_until="load")
            page.wait_for_timeout(500)
            page.screenshot(path=str(OUT / f"{name}.png"))
            print("screenshot", name)
        browser.close()
    (OUT / "notes.txt").write_text(
        "Slides use real project data, the actual model architecture diagram, and actual screenshots.\n"
        "No synthetic sample images are used.\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
