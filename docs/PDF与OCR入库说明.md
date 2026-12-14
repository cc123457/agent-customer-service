# PDF与OCR入库：原来、改后和为什么

本次补齐知识库离线PDF入库，普通聊天仍沿用现有Agent、BM25、向量检索与RRF。扫描文件需要先作为知识资料入库；没有新增前端文件上传入口。

## 一、改动范围

| 位置 | 原来 | 改后及原因 |
|---|---|---|
| utils/file_handler.py：pdf_loader | PyPDFLoader读取文字层 | 委托utils/pdf_parser.py按页读取文字并按需OCR，仍返回Document列表 |
| utils/pdf_parser.py（新增） | 无 | 用PDFium提取文字、渲染，RapidOCR本地CPU识字，区分文字/扫描/混合页 |
| rag/ingestion.py（新增） | 文件读取和切分混在入库循环 | 完整解析后再切分，预览与正式入库复用同一准备流程，不创建模型客户端 |
| rag/vector_store.py：load_document | 随机片段ID、逐文件追加MD5 | 固定片段ID用于重试，全部解析和写入成功后才更新清单，异常尝试清理本文件片段 |
| scripts/ingest_knowledge.py（新增） | 缺少独立预览 | 默认只解析并生成逐页报告，--apply才调用Embedding写独立集合 |
| config/chroma.yml：pdf | 无OCR配置 | 显式记录模式、版本、清晰度及资源上限 |

每个新增或改动函数下有中文说明，关键识别、重复内容、失败和登记分支写明原因。

## 二、按一份文件看流程

1. 读取PDF，先取得每页文字层、文字矩形和图片区域。
2. 文字页保留原文字，不加载OCR模型。整页没有可用文字层时渲染为图片后识别；真正全白的页面跳过。
3. 混合页检查图片区域。图片中缺少已有文字覆盖时补OCR；不能因页面已有标题就跳过图片。
4. 新增识别文字与原文字按位置合并，标准化后判断重复，避免重复拼接同一层。复杂多栏、表格不重建语义结构。
5. 若OCR检测框主要纵向排列，比较整幅图像90/270度方向的识别质量，再使用较合适方向的行序。此规则用于常见横排文档旋转，不代表支持任意竖排布局。
6. 每页生成Document，保留source、page（从0开始）、page_number（从1开始）、extraction_method和parser_version。OCR页还记录平均置信度，低置信度行标记待核对，不自动把XIO改成X10。
7. 整份文件成功后才进入现有200字符/20字符目标重叠切分，再Embedding并写Chroma。BM25继续从同一集合的正文建立。

OCR使用RapidOCR 3.10.0、ONNX Runtime CPU；页面渲染使用pypdfium2 5.13.0。识别本身不调用百炼聊天或Embedding接口。Embedding只在显式入库或检索查询时调用。模型包自带的模型与依赖安装仍需准备；生产新环境应先验证一次模型加载。

## 三、配置与失败规则

- mode=auto：默认，文字层优先并补识别图片。mode=force：整页OCR，适合判断不准的文件；OCR结果不与原文字层重复拼接。mode=text：仅文字层，供对照和诊断。
- dpi=200：正常渲染清晰度；max_pixels=16000000限制每页像素，必要时降低实际渲染比例。
- max_pages=200：大文件先明确报错，不无界处理。超过预算可分文件后再入库。
- min_native_chars=20：图片区域已有文字覆盖的启发式阈值，不是图片文字完整性的证明；异常文件可以使用force预览。
- min_image_area_ratio=0.005：跳过极小图片。小字号截图、小图中的关键编号仍可能漏识别，应结合真实材料调整。
- low_confidence=0.65：标记阈值，不把模型置信度解释成真实正确率。
- 整页扫描有可见内容却识别为空、密码错误、损坏文件或必须的OCR调用异常，均抛PdfParseError，整文件不登记成功。
- 字体文字的提取顺序和图片区域排序是有限规则；手写、复杂公式、表格结构和图示含义没有保证。

PDFium不能跨线程同时调用。本实现用进程内锁保护PDF解析，入库按顺序运行；没有为每一页创建线程池或新服务。

## 四、MD5、版本与重试

本次保留已有MD5清单和现有Chroma集合命名，没有为OCR迁移旧资料。新生成的扫描版/混合版PDF是新文件，其内容指纹不同，可以直接在独立集合验证。

文件MD5仍只根据完整文件内容计算。解析配置和切分配置另生成parser_profile，参与片段固定ID；两种指纹用途不同。parser_version不会自动使清单中已完成的旧文件重新入库。

需要重新解析同一份已入库文件或更改切分配置时，使用新集合和独立清单重建、核验后再明确切换；不要直接把新旧解析结果追加到原集合。默认入库依旧跳过原清单中已成功文件。

失败重试使用相同文件、同配置的固定片段ID执行upsert。Chroma写入失败或清单更新失败时，尝试删除本文件这组ID；清理失败会记录cleanup_error，不宣称不存在残留。Chroma与文本清单不是一个数据库事务，重复执行靠固定ID和成功后登记恢复。单进程入库锁不支持多进程并发写清单，请串行运行入库命令。

## 五、预览与入库命令

在项目根目录先安装requirements.txt，生成验收资料还需requirements-dev.txt和可用中文字体。

```powershell
# 先生成新资料；默认不覆盖非空目录。
.\.venv\Scripts\python.exe scripts/build_pdf_ocr_cases.py --output evals/runs/ocr-fixtures-new --source-pdf data/扫地机器人100问.pdf

# 只预览，不创建聊天/Embedding客户端，不写Chroma或MD5。
.\.venv\Scripts\python.exe scripts/ingest_knowledge.py evals/runs/ocr-fixtures-new/mixed-01.pdf --output evals/runs/ocr-preview.json

# 写入独立验证目录；此命令会调用真实Embedding。
.\.venv\Scripts\python.exe scripts/ingest_knowledge.py evals/runs/ocr-fixtures-new/mixed-01.pdf --apply --collection ocr_verified_v1 --persist-directory evals/runs/ocr-chroma-new --output evals/runs/ocr-index-report.json

# 真实OCR与BM25受控评测，不调用聊天或Embedding。
.\.venv\Scripts\python.exe scripts/evaluate_pdf_ocr.py --cases evals/runs/ocr-fixtures-new/cases.json --output evals/runs/ocr-evaluation-new

# 显式增加真实Embedding混合检索、计量实际usage；仍不调用聊天模型。
.\.venv\Scripts\python.exe scripts/evaluate_pdf_ocr.py --cases evals/runs/ocr-fixtures-new/cases.json --output evals/runs/ocr-live-new --live-embedding --env-file .env
```

CLI的--apply必须明确给出集合和独立目录，并拒绝使用当前配置的生产Chroma目录。默认预览报告包含实际识别正文、页码、方式和片段数，先核查再入库。

## 六、验证口径

程序测试中的OCR替身只用于模拟失败、低置信度等分支，本地向量替身只验证真实Chroma的ID/元数据/重复入库，不用于质量成绩。

真实OCR验收分别记录字符错误率CER、型号/故障码完整性、页数和耗时；检索分开报告BM25证据Recall@3及显式启用的真实Embedding混合检索结果。参考文字只用于评分，不进入OCR输入或Embedding文档。文字型资料额外核对与原PyPDFLoader提取的非空白内容一致、没有调用OCR。

短页模板、旋转和降低分辨率均为受控合成条件；现有长文档的扫描版也是程序渲染，不等于自然拍摄、真实旧扫描或线上分布。不得把这些成绩写成通用OCR准确率或最终客服问答准确率。
