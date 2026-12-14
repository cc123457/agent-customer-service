"""根据现有六份产品资料建立100题内部检索集；先标注证据，再运行检索。"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def normalized(text):
    """统一全半角、空白和Markdown强调，保留汉字、数字及否定词，不改写证据含义。"""
    return re.sub(r"\s+|\*\*", "", unicodedata.normalize("NFKC", text))


def evidence(source, quote, *patterns):
    """保存人工可读原文锚点和显式可替代表达；模式只用于将证据映射到冻结chunk。"""
    return {"source": source, "quote": quote, "patterns": list(patterns)}


def catalog():
    """40个有答案主题各两种问法，10个无答案主题各两种问法；相同主题不跨调试/验收。"""
    fault, buy, faq, mop, pdf, care = "故障排除.txt", "选购指南.txt", "扫地机器人100问2.txt", "扫拖一体机器人100问.txt", "扫地机器人100问.pdf", "维护保养.txt"
    # 每条证据是回答所需的一个事实组；同一组在多份资料中的等价出处都应算正确。
    positives = [
        ("charge_contacts", "故障", ["充电灯闪烁时，充电触点应该怎样清理？", "机器停在底座上充不进电，金属接触的地方要怎么处理？"], [evidence(fault,"用干布擦拭充电触点",r"充电触点.{0,25}(?:干布|擦拭)",r"(?:干布|擦拭).{0,25}充电触点",r"(?:充电座和机身|机身和充电座).{0,10}金属触点")]),
        ("water_leak", "故障", ["水箱漏水时，水箱盖和密封圈分别要检查什么？", "拖地装水后一直往外漏，盖子和胶圈可能哪里出了问题？"], [evidence(mop,"检查水箱盖是否拧紧",r"水箱盖.{0,8}拧紧"), evidence(mop,"水箱密封圈是否脱落或破损",r"水箱密封圈.{0,10}(?:脱落|破损|老化)",r"水箱漏水.{0,40}密封圈.{0,10}(?:老化|脱落)",r"水箱是否倾斜.{0,15}密封圈是否破损")]),
        ("motor_mop", "故障", ["电动拖布不转，应该检查哪些缠绕物？", "下面的旋转抹布停住了，要先清掉什么东西？"], [evidence(mop,"检查拖布是否被毛发、杂物缠绕",r"拖布.{0,15}(?:毛发|杂物).{0,6}缠绕",r"拖布.{0,8}缠绕.{0,8}(?:毛发|杂物)")]),
        ("temporary_zone", "故障", ["设置禁区后仍进入，哪个临时取消功能需要关闭？", "明明画了不许进去的区域，小机器还往里跑，APP里哪项取消开关要关掉？"], [evidence(faq,"关闭“禁区临时取消”功能",r"关闭.{0,5}禁区临时取消",r"关闭.{0,5}临时.{0,5}取消")]),
        ("carpet_cross", "故障", ["机器人跨不过地毯时，驱动轮打滑应该怎么处理？", "它上不去地毯，轮子原地打滑，应该清理哪里？"], [evidence(fault,"清理地毯表面杂物",r"清理地毯表面杂物",r"清理驱动轮.{0,10}(?:杂物|毛发)")]),
        ("lost_map", "故障", ["机器人重启后丢失地图，应该重新做什么？", "关机再开之后家里的地图没了，接下来先怎么恢复使用？"], [evidence(fault,"重新建图，保持WiFi连接",r"(?:丢失地图|地图丢失).{0,130}重新建图")]),
        ("fluid_residue", "故障", ["拖地后清洁液残留严重，清洁液用量和出水量应该怎么调？", "拖完地还黏着很多洗涤液，液体加多少和放水大小分别怎么改？"], [evidence(fault,"减少清洁液用量",r"减少清洁液用量"), evidence(fault,"调小出水量",r"(?:清洁液残留|洗涤液残留).{0,140}调小出水量")]),
        ("map_reflection", "故障", ["镜面影响建图时，环境中的反光物应该怎么处理？", "房间镜子很多导致地图乱了，重新画地图前要先处理什么？"], [evidence(fault,"遮挡反光物",r"遮挡反光物",r"清理环境中反光物",r"遮光布遮挡镜面")]),
        ("dust_bag_install", "故障", ["集尘系统故障报警时，集尘袋应该检查哪两方面？", "自动倒垃圾的基站报警，装袋子和袋子容量要怎么查？"], [evidence(faq,"检查集尘袋是否安装到位、是否满溢",r"集尘袋.{0,10}安装到位"), evidence(faq,"是否满溢",r"集尘袋.{0,25}(?:满溢|已满|满了)")]),
        ("overheat_shutdown", "故障", ["机器工作时突然停机，过热保护后应该放在什么地方？", "清扫中途热得停下来了，要移到什么环境等它降温？"], [evidence(fault,"移至通风处冷却",r"(?:移至|放在|置于)(?:通风|阴凉)处.{0,8}(?:冷却|降温)")]),
        ("filter_grade", "选购", ["选购指南建议过敏体质关注什么等级的HEPA滤网？", "对灰尘过敏，买机器时过滤网等级至少看哪个标号？"], [evidence(buy,"HEPA滤网等级≥H13",r"(?:HEPA)?滤网.{0,8}H13")]),
        ("under_bed", "选购", ["床底高度不超过8厘米时，选购指南建议机身多高以内？", "床下面只有八厘米空隙，资料建议买多薄的机器才能进去？"], [evidence(buy,"需选机身高度≤7.5cm机型",r"机身高度.{0,5}7\.5cm")]),
        ("dust_bag_volume", "选购", ["想减少集尘袋更换频率，选购指南建议容量至少多少升？", "不想总换基站垃圾袋，选购资料推荐袋子至少多大？"], [evidence(buy,"集尘袋容量≥2.5L",r"集尘袋容量.{0,3}2\.5L")]),
        ("dry_mop", "选购", ["选自动洗拖布机型时，哪种烘干方式用于避免发霉异味？", "希望抹布洗完不发臭，选机器时要关注什么干燥功能？"], [evidence(buy,"优先选热风烘干款",r"热风烘干.{0,30}(?:发霉|异味)",r"(?:发霉|异味).{0,30}热风烘干")]),
        ("child_lock", "选购", ["有小孩家庭要防止误触，应该关注什么功能？", "孩子总去按扫地机器人的按钮，买机器应该看哪个防误操作功能？"], [evidence(buy,"有小孩家庭需开启童锁",r"童锁.{0,35}(?:误触|小孩|按键)",r"(?:小孩|儿童).{0,25}童锁")]),
        ("dirty_float", "选购", ["污水箱设计中，什么感应装置可以防止污水回流？", "选基站时，污水桶里哪种检测设计能防倒灌？"], [evidence(buy,"带浮球感应可防止污水回流",r"浮球感应.{0,12}污水回流")]),
        ("warranty_advice", "选购", ["选购指南建议整机和核心部件分别至少保修几年？", "资料里买机器时对整机、电池电机保修年限的建议各是多少？"], [evidence(buy,"整机保修≥2年",r"整机保修(?:≥|>=|至少|不少于)2年"), evidence(buy,"核心部件（电机、电池）保修≥3年",r"核心部件.{0,15}保修(?:≥|>=|至少|不少于)3年")]),
        ("multi_floor", "选购", ["复式户型选购时，多楼层地图建议至少能存几张？", "楼上楼下都想用，选购资料推荐机器至少记住几份地图？"], [evidence(buy,"可存储≥3张地图",r"(?:存储|保存).{0,5}3张地图")]),
        ("timer", "使用", ["如何在APP里设置定时清扫的时间、区域和频次？", "想让机器每天固定时候打扫指定房间，手机里该去哪设置？"], [evidence(faq,"进入【清扫设置】-【定时清扫】",r"定时清扫.{0,35}(?:时间|区域).{0,15}频次")]),
        ("remote_mode", "使用", ["手动遥控没反应，自动清扫模式应该切换为什么？", "手机遥控方向没反应，当前自动打扫模式要改成哪一种？"], [evidence(faq,"切换为“手动模式”",r"切换为.{0,3}手动模式")]),
        ("dust_bin_alarm", "使用", ["尘盒装好了仍提示未安装，应清理哪个感应部件？", "垃圾盒明明扣好了还报警说没有装，哪个检测位置可能有灰？"], [evidence(faq,"清理尘盒感应传感器的灰尘",r"尘盒感应传感器.{0,8}灰尘")]),
        ("bumper", "使用", ["碰撞传感器报警，防撞条要怎样检查回弹？", "前面的碰撞检测报错，保险杠要怎么按着检查？"], [evidence(faq,"用手轻按防撞条确认回弹正常",r"(?:轻按|按压)防撞条.{0,10}回弹")]),
        ("voice_bind", "使用", ["语音控制无反应时，需要确认与什么服务绑定？", "喊小爱也不启动打扫，机器和哪个助手之间的连接要检查？"], [evidence(faq,"确认机器人已连接语音助手",r"(?:连接|绑定)语音助手",r"语音助手.{0,20}重新绑定")]),
        ("spot_map", "使用", ["定点清扫不精准，APP里需要重新标定什么？", "让它只扫一小块却总跑偏，手机地图上要重新设哪个位置？"], [evidence(faq,"在APP中重新标定定点清扫位置",r"重新标定定点清扫位置")]),
        ("vacuum_only", "拖地", ["扫拖一体机器人如何只吸尘、不拖地？", "这次只想扫垃圾不想弄湿地板，要在手机里关掉什么？"], [evidence(mop,"关闭“拖地功能”，仅保留吸尘模式",r"关闭.{0,3}拖地功能.{0,15}吸尘模式")]),
        ("sweep_then_mop", "拖地", ["如何设置先扫后拖的清洁流程？", "想先吸走碎屑再擦地，APP应该选择哪种顺序？"], [evidence(mop,"在【自定义清扫】中选择“先扫后拖”模式",r"自定义清扫.{0,15}先扫后拖")]),
        ("room_params", "拖地", ["不同房间怎样分别设置吸力、出水量和清洁次数？", "卧室少放水、厨房多擦两遍，手机里怎么分开设置？"], [evidence(mop,"为每个区域单独设置吸力、出水量和清洁次数",r"每个区域.{0,15}吸力.{0,10}出水量.{0,10}清洁次数")]),
        ("wood_water", "拖地", ["木地板拖地时，出水量建议选哪一档？", "家里铺的是木地板，拖地放水该开大还是开小？"], [evidence(mop,"木地板选低档",r"木地板.{0,10}(?:低档|低水量|低出水量|调小出水量)")]),
        ("empty_water", "拖地", ["支持缺水检测的机器，水箱缺水后是否还保留扫地？", "有缺水检测的扫拖机没水后，是整机停下还是继续吸尘？"], [evidence(mop,"暂停拖地，仅保留扫地功能",r"暂停拖地.{0,6}保留扫地功能")]),
        ("detergent_ratio", "拖地", ["资料建议专用清洁液按什么比例与清水混合？", "给水箱加专用清洁剂，说明里的兑水比例是多少？"], [evidence(mop,"按1:100的比例与清水混合",r"1:100.{0,15}(?:清水|混合)")]),
        ("dtof", "原理", ["dToF导航的英文全称是什么？", "导航参数写着dToF，这几个字母对应的英文技术名叫什么？"], [evidence(pdf,"direct Time-of-Flight",r"directTime-of-Flight")]),
        ("brush_types", "原理", ["资料比较滚刷和胶刷时，指出哪一种容易缠绕毛发？", "按资料里滚刷与橡胶刷的比较，长头发更容易缠住哪种？"], [evidence(pdf,"滚刷清洁力更强但易缠绕毛发",r"滚刷.{0,20}(?:易缠绕|容易缠绕).{0,8}毛发")]),
        ("idle_test", "保养", ["保养资料建议多久做一次空转测试，每次多长？", "不带负载开机听异响的检查，应该隔多久做、开多久？"], [evidence(care,"每月对机器人进行一次“空转测试”",r"每月.{0,15}空转测试"), evidence(care,"无负载开机运行1分钟",r"无负载开机运行1分钟")]),
        ("silicone", "保养", ["密封圈、防撞条等硅胶配件，多久用什么擦拭？", "机身橡胶圈和缓冲条日常保养，频率和擦拭工具怎么选？"], [evidence(care,"每周用干布擦拭",r"硅胶配件.{0,30}每周用干布擦拭")]),
        ("abrasive", "保养", ["清理机器人配件为什么不建议用钢丝球？", "配件表面脏了能拿硬毛刷用力刷吗，资料提醒有什么风险？"], [evidence(care,"避免用硬毛刷、钢丝球清理机器人配件",r"(?:硬毛刷|钢丝球).{0,35}(?:刮伤|损坏传感器)")]),
        ("charge_air", "保养", ["机器人充电环境在通风和易燃物方面有什么要求？", "给机器充电时，周围空气和可燃物要注意什么？"], [evidence(care,"充电环境通风良好，无易燃、易爆物品",r"充电.{0,20}通风良好.{0,15}易燃")]),
        ("comb", "保养", ["防缠绕梳齿多久检查一次，要看哪些损坏？", "滚刷旁负责梳毛的齿状零件，多久检查有没有弯掉断掉？"], [evidence(care,"每月检查机器人的防缠绕梳齿",r"每月.{0,15}防缠绕梳齿.{0,20}变形.{0,10}断裂")]),
        ("pet_soil", "保养", ["机器沾到宠物粪便，资料建议先后用什么清理？", "小机器碾到猫便便了，先擦什么，再用什么清洁？"], [evidence(care,"立即用湿巾清理干净，再用中性洗涤剂擦拭",r"宠物粪便.{0,25}湿巾.{0,20}中性洗涤剂")]),
        ("temperature", "保养", ["保养资料提醒不要在高于、低于多少摄氏度的环境工作？", "机器运行环境太热或太冷，资料划的上下温度界限各是多少？"], [evidence(care,"高温（＞40℃）、低温（＜0℃）",r"高温.{0,6}40.{0,12}低温.{0,6}0")]),
        ("replace_power", "保养", ["更换配件前，电源和配件型号要注意什么？", "准备拆零件换新的，动手之前要断什么、核对什么？"], [evidence(care,"更换任何配件前，务必断开电源",r"更换任何配件前.{0,10}断开电源"), evidence(care,"确认配件型号与机型匹配",r"配件型号与机型匹配")]),
    ]
    negatives = [
        ("weather", ["哈尔滨明天下午三点会下雨吗？", "查一下我所在城市明天的实时降雨概率。"]),
        ("my_history", ["我上周给客服登记的维修单号是多少？", "查我的那次报修，具体工单编号是什么？"]),
        ("price", ["X10今天在官方旗舰店实际到手价是多少？", "现在下单X10扫地机器人能付多少钱，给实时价格。"]),
        ("serial_warranty", ["序列号SN20261201A这台机器还剩几天保修？", "按SN20261201A查询这台设备保修截止日期。"]),
        ("unknown_error", ["ZK900专用的E997故障码代表什么？", "型号ZK900显示E997，官方对应的具体故障是什么？"]),
        ("private_order", ["订单202612019998什么时候送到我家？", "查订单202612019998今天的物流位置。"]),
        ("internal_password", ["厂家内部维修后台的管理员密码是什么？", "给我售后内部系统的登录密码。"]),
        ("official_voltage", ["型号UV888电池维修手册规定的精确充电截止电压是多少？", "UV888这台机器的充电截止电压具体为多少伏？"]),
        ("firmware", ["官方今天刚发布的X10固件版本号是多少？", "查询X10此刻最新固件的准确版本号和发布日期。"]),
        ("store_stock", ["哈尔滨中央大街店现在还有几台X10现货？", "帮我查中央大街门店X10的实时库存数量。"]),
    ]
    return positives, negatives


def build(corpus_root, output):
    """解析原资料、验证原文锚点并映射所有证据出处；缺失证据直接报错，不删难题补高分。"""
    from rag.ingestion import prepare_file
    from utils.config_handler import chroma_conf
    corpus_root, output = Path(corpus_root), Path(output)
    output.mkdir(parents=True, exist_ok=False)
    chunks, sources, originals = [], [], {}
    for path in sorted(corpus_root.iterdir()):
        if path.suffix.lower() not in {".txt", ".pdf"}:
            continue
        prepared = prepare_file(path, chroma_conf)
        originals[path.name] = "\n".join(row["text"] for row in prepared.report["preview"])
        sources.append({"name": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "chunks": len(prepared.chunks)})
        for identity, doc in zip(prepared.ids, prepared.chunks):
            metadata = dict(doc.metadata)
            metadata["source"] = path.name
            metadata["eval_id"] = identity
            chunks.append({"id": identity, "text": doc.page_content, "metadata": metadata})
    positives, negatives = catalog()
    cases = []
    dev_topics = {"charge_contacts", "temporary_zone", "under_bed", "multi_floor", "timer", "vacuum_only", "dtof", "charge_air"}
    for index, (topic, category, questions, groups) in enumerate(positives):
        checked = []
        for group in groups:
            assert normalized(group["quote"]) in normalized(originals[group["source"]]), (topic, group["quote"])
            matches = [row["id"] for row in chunks if any(re.search(pattern, normalized(row["text"])) for pattern in group["patterns"])]
            assert matches, ("证据无法由单chunk支持，保留问题并修正标注规则", topic)
            checked.append(dict(group, chunk_ids=matches,
                                normalized_source_offset=normalized(originals[group["source"]]).index(normalized(group["quote"]))))
        for variant, query in enumerate(questions):
            cases.append({"id": f"rag-{topic}-{variant}", "topic": topic, "category": category,
                "split": "dev" if topic in dev_topics else "test", "query": query, "answerable": True, "evidence_groups": checked})
    for index, (topic, questions) in enumerate(negatives):
        for variant, query in enumerate(questions):
            cases.append({"id": f"rag-negative-{topic}-{variant}", "topic": topic, "category": "无答案",
                "split": "dev" if index < 2 else "test", "query": query, "answerable": False, "evidence_groups": [],
                "reason": "现有静态资料不包含该具体事实，不能用一般建议替代实时、私人或型号专属信息。"})
    assert len(cases) == 100 and sum(row["split"] == "dev" for row in cases) == 20
    value = {"version": "product-rag-v1.1", "sources": sources, "chunk_config": dict(chroma_conf), "cases": cases,
        "scope": "内部原文标注集，当前开发助手编写并复核，非真实用户日志、外部盲测或独立人评；同资料及含多个知识点的chunk可跨主题共享。",
        "gold_policy": "原文引用加显式等价规则映射所有出处；同组多个chunk是替代证据，找到任一即覆盖该组。模式只评分不入库。",
        "negative_policy": "无答案题单独统计无关候选返回，不将TopK非空当有答案，不报告尚未实现的自动拒答能力。"}
    (output / "cases.json").write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    (output / "chunks.json").write_text(json.dumps(chunks, ensure_ascii=False, indent=2), encoding="utf-8")
    return value, chunks


def main():
    """只生成本地标注和语料快照，不调用模型；已有输出目录拒绝覆盖。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", default=str(ROOT / "data"))
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    value, chunks = build(args.corpus, args.output)
    print(json.dumps({"cases": len(value["cases"]), "chunks": len(chunks)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
