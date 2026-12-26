"""Keep the bundled HTTPX 0.27 client usable with mixed proxy settings."""
import httpx
import openai


def _client_options(options, transport):
    if options.get("http_client") is not None or not httpx.__version__.startswith("0.27."):
        return options

    # Use the same environment/registry and NO_PROXY parsing as HTTPX.
    # 0.27 eagerly validates ALL_PROXY even when both HTTP schemes already
    # have dedicated routes. Never remove a route that could be needed.
    from httpx._utils import get_environment_proxies

    routes = get_environment_proxies()
    if not (routes.get("all://") or "").lower().startswith("socks5h://"):
        return options
    if not all(routes.get(key) for key in ("http://", "https://")):
        return options
    proxies = {key: value for key, value in routes.items() if key != "all://"}
    settings = {"timeout": options["timeout"]} if "timeout" in options else {}
    return dict(options, http_client=transport(proxies=proxies, **settings))


def OpenAI(**options) -> openai.OpenAI:
    return openai.OpenAI(**_client_options(options, openai.DefaultHttpxClient))


def AsyncOpenAI(**options) -> openai.AsyncOpenAI:
    return openai.AsyncOpenAI(**_client_options(options, openai.DefaultAsyncHttpxClient))
