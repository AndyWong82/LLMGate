"""LLM 调用网关入口：启动 FastAPI 服务并初始化各模块"""
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.context import GatewayContext
from app.api.routes import router
from app.call_control import CallController
from app.capabilities import CapabilityRegistry, build_adapter_capabilities
from app.config import Settings
from app.errors import (GatewayError, error_from_gateway, to_openai_error,
                        get_suggestion)
from app.executors import NormalExecutor
from app.model_config import ModelConfigManager
from app.prompt_manager import PromptManager
from app.providers.registry import ProviderRegistry
from app.prompts.manager import PromptBundleManager
from app.prompts.store import PromptCallStore
from app.router.caller import RoutingCaller
from app.router.engine import RoutingEngine
from app.router.health import HealthTracker
from app.router.store import RoutingLogStore
from app.security import (ConcurrencyLimiter, SlidingWindowLimiter,
                          TokenBucketLimiter)
from app.structured_output import StructuredOutputHandler
from app.trace_logger import TraceLogger
from app.idempotency import IdempotencyStore
from app.audit import AuditLogger


@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期：启动时加载配置，退出时清理资源"""
    settings = Settings().resolve()

    models = ModelConfigManager(settings.models_file).load()
    prompts = PromptManager(settings.prompt_dir).load()
    traces = TraceLogger(settings.db_path)
    await traces.init()
    prompt_call_store = PromptCallStore(settings.db_path)
    await prompt_call_store.init()
    prompt_bundles = PromptBundleManager(settings.bundle_dir, store=prompt_call_store).load()

    registry = ProviderRegistry()
    controller = CallController(registry, models)
    structured = StructuredOutputHandler()
    normal_executor = NormalExecutor(controller, structured)

    # ---- 多模型适配与路由子系统 ----
    capabilities = CapabilityRegistry()
    for _ptype, _cls in registry._providers.items():   # 注册各适配器能力声明
        capabilities.register(build_adapter_capabilities(_cls.name,
                                                         _cls.declared_capabilities))
    health = HealthTracker()
    routing_engine = RoutingEngine(models, capabilities, health)
    routing_store = RoutingLogStore(settings.db_path)
    await routing_store.init()
    routing_caller = RoutingCaller(routing_engine, registry, health)

    # ---- 限流与安全子系统 ----
    # 请求数限流：默认 60/min = 1/秒，桶容量 60
    request_limiter = TokenBucketLimiter(
        rate_per_second=settings.rate_limit_per_minute / 60.0,
        capacity=settings.rate_limit_per_minute)
    # Token 限流：默认 100000/min ≈ 1666.67/秒
    token_limiter = TokenBucketLimiter(
        rate_per_second=100000 / 60.0,
        capacity=100000)
    # 按模型独立限流：每个模型独立令牌桶，超限返回 429
    model_limiter = TokenBucketLimiter(
        rate_per_second=settings.model_rate_limit_per_minute / 60.0,
        capacity=settings.model_rate_limit_per_minute)
    # 并发限制：默认 100
    concurrency_limiter = ConcurrencyLimiter(max_concurrent=100)
    # 幂等存储
    idempotency_store = IdempotencyStore()
    # 安全审计日志
    audit_logger = AuditLogger(settings.db_path)
    await audit_logger.init()

    ctx = GatewayContext(models=models, registry=registry, prompts=prompts,
                         traces=traces, controller=controller,
                         structured=structured,
                         prompt_bundles=prompt_bundles,
                         settings=settings,
                         rate_limiter=request_limiter,  # 向后兼容
                         request_limiter=request_limiter,
                         token_limiter=token_limiter,
                         concurrency_limiter=concurrency_limiter,
                         model_limiter=model_limiter,
                         idempotency_store=idempotency_store,
                         audit_logger=audit_logger,
                         normal_executor=normal_executor,
                         capabilities=capabilities, health=health,
                         routing_engine=routing_engine,
                         routing_caller=routing_caller,
                         routing_store=routing_store)
    app.state.gateway = ctx

    print(f"[gateway] 已加载 {len(models.all())} 个模型、"
          f"{len(prompts.list_templates())} 个 Prompt 模板、"
          f"{len(prompt_bundles.names())} 个 Prompt Bundle、"
          f"{len(capabilities.all())} 个适配器能力声明")
    try:
        yield
    finally:
        await traces.close()
        await prompt_call_store.close()
        await routing_store.close()
        await audit_logger.close()


app = FastAPI(title="LLM Gateway", version="1.0.0", lifespan=lifespan)


@app.middleware("http")
async def concurrency_release_middleware(request: Request, call_next):
    """并发限制释放中间件：在请求结束时递减并发计数"""
    try:
        response = await call_next(request)
    finally:
        ctx = getattr(request.app.state, "gateway", None)
        key = getattr(request.state, "concurrency_key", None)
        if ctx and key and ctx.concurrency_limiter is not None:
            ctx.concurrency_limiter.release(key)
    return response


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)


@app.get("/health", summary="健康检查")
async def health():
    return {"status": "ok"}


# ---- 统一错误处理：所有异常统一转换为 OpenAI 规范错误格式 {"error": {...}} ----

@app.exception_handler(RequestValidationError)
async def validation_handler(request: Request, exc: RequestValidationError):
    return JSONResponse(
        status_code=400,
        content=to_openai_error(400, f"请求参数校验失败: {exc.errors()}",
                                "request_validation_error"),
    )


@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    if isinstance(exc.detail, dict):
        message = exc.detail.get("message", str(exc.detail))
        code = exc.detail.get("code")
        rate_limit = exc.detail.get("rate_limit")
        suggestion = exc.detail.get("suggestion") or get_suggestion(code)
    else:
        message = str(exc.detail)
        code = None
        rate_limit = None
        suggestion = None
    headers = {}
    if exc.status_code == 429 and rate_limit:
        headers["X-RateLimit-Limit"] = str(rate_limit["limit"])
        headers["X-RateLimit-Remaining"] = str(rate_limit["remaining"])
        headers["X-RateLimit-Reset"] = str(int(rate_limit["reset"]))
        headers["Retry-After"] = str(rate_limit["retry_after"])
    return JSONResponse(
        status_code=exc.status_code,
        content=to_openai_error(exc.status_code, message, code,
                                suggestion=suggestion),
        headers=headers,
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    return JSONResponse(
        status_code=500,
        content=to_openai_error(500, f"内部错误: {exc}", "internal_error"),
    )


@app.exception_handler(GatewayError)
async def gateway_error_handler(request: Request, exc: GatewayError):
    """网关统一异常处理：按异常携带的状态码/错误码返回。

    修复并发超限（ConcurrencyLimitError，语义 429）此前落入通用
    Exception 处理器返回 500 的问题，保证 429 类错误正确返回。
    """
    headers = {"Retry-After": "1"} if exc.status_code == 429 else None
    return JSONResponse(
        status_code=exc.status_code,
        content=error_from_gateway(exc),
        headers=headers,
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
