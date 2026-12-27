"""Shared flower class metadata used by training, inference, and the web UI."""

CLASS_ORDER = ["daisy", "dandelion", "roses", "sunflowers", "tulips"]

CLASS_ZH = {
    "daisy": "雏菊",
    "dandelion": "蒲公英",
    "roses": "玫瑰",
    "sunflowers": "向日葵",
    "tulips": "郁金香",
}

CLASS_DESCRIPTIONS = {
    "daisy": "花瓣细密、花心明黄，常见于草坪与花境。",
    "dandelion": "黄色头状花序，成熟后形成白色冠毛绒球。",
    "roses": "花冠层叠、花瓣舒展，颜色与花型变化丰富。",
    "sunflowers": "花盘宽大、花盘深色，具有明显的向光性。",
    "tulips": "花形杯状或钟状，叶片宽长，花色明快。",
}

CLASS_CARE = {
    "daisy": "喜光、耐寒，保持土壤微湿但避免积水。",
    "dandelion": "适应力强，喜光，为野生草本，不建议作为盆栽长期养护。",
    "roses": "需充足日照与定期修剪，开花期注意水肥平衡。",
    "sunflowers": "喜强光，需较大空间与支架，生长期耗水量较高。",
    "tulips": "喜冷凉、排水良好的环境，花后需养球。",
}
