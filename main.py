from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from contextlib import asynccontextmanager
import asyncio

from api.auth import router as auth_router
from api.chat import router as chat_router
from api.memory import router as memory_router


async def validation_error_response(request, error):
    """字段校验失败仅返回位置、类型和原因；不回显输入/上下文，避免泄露密码和超长请求正文。"""
    details = [{key: item[key] for key in ("loc", "msg", "type")} for item in error.errors()]
    return JSONResponse(status_code=422, content={"detail": details})


@asynccontextmanager
async def lifespan(app):
    """启动校验签名密钥并增量迁移账号状态，再运行维护；迁移失败不接收请求，退出关闭已有组件。"""
    from db.repository import migrate_user_status
    from utils.security import validate_signing_key
    validate_signing_key()
    await asyncio.to_thread(migrate_user_status)
    from memory.cache_maintenance import cache_maintenance_loop
    from utils.config_handler import memory_conf
    from api.deps import get_memory_lifecycle
    stop = asyncio.Event()
    maintenance = asyncio.create_task(cache_maintenance_loop(
        stop, memory_conf.get("cache_maintenance", {}), cleanup_provider=get_memory_lifecycle))
    try:
        yield
    finally:
        stop.set()
        await maintenance
        from api.deps import get_chat_service, get_history_retriever, get_memory_lifecycle
        if get_memory_lifecycle.cache_info().currsize:
            get_memory_lifecycle().close()
        if get_chat_service.cache_info().currsize:
            service = get_chat_service()
            if service.semantic_index:
                service.semantic_index.close()
        if get_history_retriever.cache_info().currsize:
            get_history_retriever().close()


app = FastAPI(title="智能客服 Agent API", version="1.0.0", lifespan=lifespan)
app.add_exception_handler(RequestValidationError, validation_error_response)

# 注册路由：所有具体接口都定义在 api/ 目录下，这里只负责挂载
app.include_router(auth_router)
app.include_router(chat_router)
app.include_router(memory_router)
