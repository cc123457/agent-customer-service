"""在重排调参前建立80题新问法验收集；新事实取自原六份资料，不用旧失败题改写冒充新题。"""
from copy import deepcopy
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evals.build_rag_knowledge_cases import evidence, normalized


def topics():
    """20个未在上一轮标注的事实主题，各两种问法；原文引用和替代匹配在调用API前核验。"""
    buy, pdf, mop, care = '选购指南.txt','扫地机器人100问.pdf','扫拖一体机器人100问.txt','维护保养.txt'
    return [
        ('energy','选购',['选购资料说节能模式能将续航延长多少以上？','平时用省电档，按选购指南能多用百分之多少以上？'],[evidence(buy,'节能模式下续航可延长30%以上',r'节能模式.{0,15}续航.{0,8}30%')]),
        ('fall_count','选购',['选购指南建议底部至少配几组防跌落传感器？','买机器看防掉楼梯检测，底部感应器资料推荐至少几组？'],[evidence(buy,'底部≥4组防跌落传感器',r'底部.{0,3}4组防跌落传感器')]),
        ('bin_capacity','选购',['选购指南建议普通与宠物家庭尘盒容量分别至少多少毫升？','垃圾盒买多大合适，资料对普通家庭和养宠家庭的容量下限各是多少？'],[evidence(buy,'≥500ml可减少清理频率',r'尘盒容量.{0,5}500ml'),evidence(buy,'宠物家庭建议选≥600ml',r'宠物家庭.{0,10}600ml')]),
        ('motor_life','选购',['资料建议无刷电机的寿命至少多少小时？','选无刷的吸尘电机，选购资料给的最低寿命参考是多少小时？'],[evidence(buy,'寿命长（≥5000小时）',r'无刷电机.{0,25}5000小时')]),
        ('suction','选购',['选购指南对家用和地毯场景的吸力下限分别是多少Pa？','买机器时，普通家用和有地毯的情况，资料建议吸力至少分别多大？'],[evidence(buy,'家用建议选择≥3000Pa',r'家用.{0,12}3000Pa'),evidence(buy,'地毯场景需≥4000Pa',r'地毯场景.{0,8}4000Pa')]),
        ('battery_capacity','选购',['选购指南建议大户型电池容量至少多少mAh？','房子面积大，选购材料建议电池的毫安时容量至少看多少？'],[evidence(buy,'容量≥5200mAh适配大户型',r'容量.{0,3}5200mAh适配大户型',r'大电池\(>5200mAh\)')]),
        ('nav_light','原理',['LDS和VSLAM相比，哪种导航较不受光线影响？','房间明暗变化大，资料比较激光和视觉导航时说哪种更抗光线干扰？'],[evidence(pdf,'LDS 精度更高、不受光线影响',r'LDS.{0,20}不受光线影响',r'激光导航.{0,20}抗干扰强')]),
        ('virtual_wall','原理',['资料把虚拟墙分为哪两种实现方式？','不让机器进入指定范围，虚拟墙有哪两种实现？'],[evidence(pdf,'物理磁条虚拟墙和 APP 电子虚拟墙两种',r'物理磁条虚拟墙.{0,10}APP电子虚拟墙')]),
        ('sponge','保养',['资料说海绵滤网是否可以水洗，洗后还需注意什么？','海绵过滤片能冲水吗，清洗之外还要做什么维护？'],[evidence(pdf,'海绵滤网可水洗但需定期更换',r'海绵滤网可水洗.{0,10}定期更换')]),
        ('map_privacy','隐私',['保护家庭地图隐私时，资料建议关闭什么同步？','不想把家里的地图传到远端，资料说应该关哪个功能？'],[evidence(pdf,'关闭云同步功能',r'地图.{0,40}关闭云同步功能')]),
        ('pump_descale','保养',['长期不用时水泵如何处理，每隔多久除垢？','洗拖布基站的泵要长期闲置，存放前和后续除水垢分别怎么做？'],[evidence(mop,'排空清洁仓和水箱内的水分',r'排空清洁仓和水箱内的水分'),evidence(mop,'每3个月用除垢剂清洁一次',r'每3个月用除垢剂清洁一次')]),
        ('dry_no_balcony','使用',['租房没有阳台，怎样在室内弄干拖布？','住的地方没地方晾抹布，可以用吹风机的哪一档来干燥？'],[evidence(mop,'用吹风机冷风档吹干',r'吹风机冷风档吹干')]),
        ('baby_water','使用',['有婴儿的家庭，资料建议拖地时用什么液体？','孩子还小要在地上爬，资料建议水箱里放清水还是清洁液？'],[evidence(mop,'仅用清水拖地，避免添加清洁液',r'(?:仅用清水拖地|拖地仅用清水).{0,10}避免添加清洁液')]),
        ('concentration','故障',['清洁液浓度过高报警后，水箱里原有液体怎么处理？','洗涤剂放多了机器报警，旧的混合液该倒掉还是直接继续用？'],[evidence(mop,'将水箱内的液体全部排空',r'将水箱内的液体全部排空')]),
        ('level_sensor','故障',['清洁仓水位异常报警时，应清理哪个传感器？','基站一直报洗布池水位不对，哪个检测部件需要擦干净？'],[evidence(mop,'清理清洁仓的水位传感器',r'清理清洁仓的水位传感器',r'清理清洁仓的水位传感器')]),
        ('scratches','故障',['拖地出现黑色划痕时，拖布里要检查什么硬物？','擦地后地上有黑道子，抹布里面是不是要查有没有什么东西？'],[evidence(mop,'拖布内是否夹杂沙粒、硬物',r'拖布(?:内|里|是否).{0,10}(?:沙粒|砂粒|硬物)')]),
        ('renovation','使用',['装修后的开荒清洁能直接交给扫拖机器人吗，为什么？','刚装修完满地细沙水泥渣，能让小机器直接做第一次大扫除吗？'],[evidence(mop,'大量水泥渣、沙粒、尖锐杂物',r'装修后.{0,40}水泥渣.{0,20}(?:刮伤|堵塞)')]),
        ('airway_direction','保养',['每周清理风道时，软毛刷应从哪一端向哪一端刷？','吸尘通道保养时，用刷子从垃圾盒出口往哪里清扫？'],[evidence(care,'从尘盒出风口向吸口方向清扫',r'从尘盒出风口向吸口方向清扫')]),
        ('bristles','保养',['边刷刷毛短于多少厘米时，资料要求立即更换？','边刷的毛磨得很短了，保养资料给的立刻换新的长度界限是多少？'],[evidence(care,'刷毛长度＜1cm时，立即更换',r'刷毛(?:长度|磨损至)?.{0,4}(?:<|＜)1cm.{0,20}(?:立即)?更换')]),
        ('tank_descale','保养',['保养资料建议水箱柠檬酸除垢时的稀释比例和浸泡时长？','给水箱泡柠檬酸去水垢，说明里兑到什么比例、泡几分钟？'],[evidence(care,'柠檬酸溶液（1:50稀释）浸泡水箱10分钟',r'柠檬酸溶液.{0,8}1:50.{0,15}浸泡水箱10分钟')]),
    ]


def build(output):
    """构建64有答案及16无答案题，包含24道跨片段组合；缺失原文或证据直接停止。"""
    from rag.ingestion import prepare_file
    from utils.config_handler import chroma_conf
    output=Path(output)
    output.mkdir(parents=True,exist_ok=False)
    chunks, sources, originals=[],[],{}
    for path in sorted((ROOT/'data').iterdir()):
        if path.suffix.lower() not in ('.txt','.pdf'): continue
        prepared=prepare_file(path,chroma_conf)
        originals[path.name]='\n'.join(row['text'] for row in prepared.report['preview'])
        sources.append({'name':path.name,'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'chunks':len(prepared.chunks)})
        for identity,doc in zip(prepared.ids,prepared.chunks):
            metadata=dict(doc.metadata,source=path.name,eval_id=identity)
            chunks.append({'id':identity,'text':doc.page_content,'metadata':metadata})
    known={}
    cases=[]
    for topic,category,queries,groups in topics():
        mapped=[]
        for group in groups:
            assert normalized(group['quote']) in normalized(originals[group['source']]),(topic,group['quote'])
            ids=[row['id'] for row in chunks if any(re.search(pattern,normalized(row['text'])) for pattern in group['patterns'])]
            assert ids,('没有可评分证据',topic)
            mapped.append(dict(group,chunk_ids=ids))
        known[topic]=mapped
        for index,query in enumerate(queries):
            cases.append({'id':f'rerank-{topic}-{index}','topic':topic,'category':category,'split':'test','query':query,'answerable':True,'evidence_groups':mapped})
    combinations=[
        ('energy','renovation',['节能模式能延长多少续航？装修后的水泥渣能直接让机器人清理吗？','买机时省电档的续航增幅资料写多少，另外刚装完修可否直接让它开荒？']),
        ('fall_count','bin_capacity',['防跌落检测建议至少几组？普通和宠物家庭的尘盒容量下限各是多少？','选购指南里防掉楼梯的感应器至少配几个，垃圾盒普通家和养宠家分别选多大？']),
        ('motor_life','sponge',['无刷电机建议寿命至少多久？海绵滤网能否水洗，还需做什么维护？','购买时无刷电机参考寿命多少小时，海绵过滤片洗过之后还需不需要定期换？']),
        ('suction','dry_no_balcony',['普通家用与地毯场景吸力分别推荐多少？没有阳台能用什么风吹干拖布？','资料对家用和地毯吸力下限怎么建议，室内没地方晒抹布时吹风机该用哪档？']),
        ('battery_capacity','map_privacy',['大户型建议电池至少多大？想保护家庭地图隐私要关闭什么？','选购电池毫安时容量的最低建议是多少，避免上传家中地图又要关哪项同步？']),
        ('nav_light','baby_water',['光线变化大时LDS与VSLAM哪个更抗干扰？有婴儿时拖地用什么液体？','激光和视觉定位谁较不受房间明暗影响，孩子在地上爬时水箱该加什么？']),
        ('virtual_wall','bristles',['虚拟墙有哪些实现？边刷刷毛磨到什么长度需立即更换？','不许进入的范围可用哪两种墙来设置，边刷毛短于多少厘米就得换新？']),
        ('pump_descale','concentration',['长期不用水泵前怎么处理、多久除垢？清洁液浓度过高报警时旧液体怎么办？','基站的泵闲置要如何排水和定期去水垢，洗涤剂过浓报错后水箱液体该怎么处理？']),
        ('level_sensor','airway_direction',['清洁仓水位异常应清理哪个感应部件？风道刷洗方向是什么？','洗抹布的池子报水位故障要擦哪里，清理吸尘气道的刷子又从哪头往哪头走？']),
        ('scratches','tank_descale',['黑色划痕要查拖布里哪些异物？柠檬酸水箱除垢比例和时长是多少？','拖完地出现黑道子，抹布里可能夹了什么，水箱泡柠檬酸又要兑多稀泡多久？']),
        ('baby_water','motor_life',['婴儿家庭拖地建议用什么液体？选购无刷电机的寿命参考下限是多少？','孩子在地上爬需要怎样选拖地用水，同时买机时无刷电机至少看多少小时寿命？']),
        ('renovation','map_privacy',['装修开荒能否直接用扫拖机？保护地图隐私应关闭哪项同步？','满地水泥渣时能直接开机器打扫吗，想避免家中地图上传远端该怎么设置？']),
    ]
    for first,second,queries in combinations:
        groups=deepcopy(known[first]+known[second])
        assert not set.intersection(*(set(group['chunk_ids']) for group in groups)),('组合仍在同一片段',first,second)
        for index,query in enumerate(queries):
            cases.append({'id':f'rerank-multi-{first}-{second}-{index}','topic':first+'+'+second,'category':'跨片段组合','split':'test','query':query,'answerable':True,'evidence_groups':groups})
    negatives=[
        ('wifi_password',['我家当前WiFi的密码具体是什么？','读取我家路由器保存的无线网密码。']),
        ('map_area',['我家卧室刚刚建图测得的面积是多少平方米？','查我这台机器人最新地图里卧室的实际面积。']),
        ('certification',['型号RAG-Z88的HEPA厂家认证编号是什么？','提供RAG-Z88滤网第三方检测报告的准确编号。']),
        ('battery_supplier',['型号RAG-B76电池是哪家工厂哪一批次生产的？','查询RAG-B76原装电池的供应商和出厂批号。']),
        ('support_phone',['品牌RAG-H91的官方售后客服电话具体是多少？','给出RAG-H91厂家售后热线的完整号码。']),
        ('warranty_claim',['我的报修申请RMA-20261201-77是否已经审核通过？','查询RMA-20261201-77这张保修申请的当前审核状态。']),
        ('subscription',['型号RAG-P12云服务订阅会员本月实际续费价格是多少？','查询RAG-P12云地图会员这个月准确的自动扣款金额。']),
        ('revision',['序列号RAG-SN-0088主板的硬件修订版本是什么？','根据RAG-SN-0088查询主板PCB的具体版本号。']),
    ]
    corpus='\n'.join(originals.values())
    for topic,queries in negatives:
        for index,query in enumerate(queries):
            codes=re.findall(r'(?:RAG-[A-Z0-9-]+|RMA-[0-9-]+)',query)
            assert all(code not in corpus for code in codes)
            cases.append({'id':f'rerank-negative-{topic}-{index}','topic':topic,'category':'无答案','split':'test','query':query,'answerable':False,'evidence_groups':[]})
    assert len(cases)==80 and sum(row['answerable'] for row in cases)==64
    value={'version':'product-rag-rerank-holdout-v1.1','sources':sources,'chunk_config':dict(chroma_conf),'cases':cases,
        'scope':'内部新问法验收，当前助手基于原资料编写；20个新事实主题及其组合，主题复用导致样本相关，非独立人评/外部盲测。',
        'gold_policy':'原文引用及显式替代表达匹配所有冻结片段；同事实的等价片段为替代组，标注不进入索引。'}
    (output/'cases.json').write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
    (output/'chunks.json').write_text(json.dumps(chunks,ensure_ascii=False,indent=2),encoding='utf-8')
    return value,chunks


def main():
    """只建立新题和标注，不调用任何模型；输出已存在则拒绝覆盖。"""
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    value,chunks=build(args.output)
    print(json.dumps({'cases':len(value['cases']),'chunks':len(chunks)},ensure_ascii=False))


if __name__=='__main__':
    main()
