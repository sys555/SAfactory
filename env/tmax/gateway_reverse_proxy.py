from __future__ import annotations

import logging
import os
from collections.abc import AsyncIterator

from aiohttp import ClientSession, ClientTimeout, web


LOG = logging.getLogger("tmax.gateway_reverse_proxy")
SESSION_KEY = web.AppKey("upstream_session", ClientSession)
UPSTREAM_KEY = web.AppKey("upstream_base_url", str)
HOP_BY_HOP_HEADERS = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailer",
    "transfer-encoding",
    "upgrade",
}


def _forward_headers(headers) -> dict[str, str]:
    return {
        name: value
        for name, value in headers.items()
        if name.lower() not in HOP_BY_HOP_HEADERS and name.lower() != "host"
    }


async def _session_context(app: web.Application) -> AsyncIterator[None]:
    timeout = ClientTimeout(total=None, connect=10, sock_connect=10, sock_read=None)
    app[SESSION_KEY] = ClientSession(timeout=timeout, auto_decompress=False)
    try:
        yield
    finally:
        await app[SESSION_KEY].close()


async def proxy(request: web.Request) -> web.StreamResponse:
    upstream_url = f"{request.app[UPSTREAM_KEY]}{request.rel_url.raw_path_qs}"
    session = request.app[SESSION_KEY]
    request_body = request.content.iter_chunked(64 * 1024) if request.can_read_body else None
    async with session.request(
        request.method,
        upstream_url,
        headers=_forward_headers(request.headers),
        data=request_body,
        allow_redirects=False,
    ) as upstream:
        response = web.StreamResponse(
            status=upstream.status,
            reason=upstream.reason,
            headers=_forward_headers(upstream.headers),
        )
        await response.prepare(request)
        try:
            async for chunk in upstream.content.iter_chunked(64 * 1024):
                await response.write(chunk)
        except ConnectionResetError:
            LOG.info("client disconnected: %s %s", request.method, request.path)
        finally:
            await response.write_eof()
        return response


def create_app() -> web.Application:
    upstream = os.environ.get("GATEWAY_PROXY_UPSTREAM", "").strip().rstrip("/")
    if not upstream.startswith(("http://", "https://")):
        raise RuntimeError("GATEWAY_PROXY_UPSTREAM must be an HTTP(S) URL")
    app = web.Application(client_max_size=1024**3)
    app[UPSTREAM_KEY] = upstream
    app.cleanup_ctx.append(_session_context)
    app.router.add_route("*", "/{path:.*}", proxy)
    return app


if __name__ == "__main__":
    logging.basicConfig(
        level=os.environ.get("LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    web.run_app(
        create_app(),
        host=os.environ.get("GATEWAY_PROXY_HOST", "0.0.0.0"),
        port=int(os.environ.get("GATEWAY_PROXY_PORT", "8000")),
        access_log=LOG,
    )
