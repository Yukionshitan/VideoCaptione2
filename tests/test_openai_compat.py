import unittest
from unittest.mock import Mock, patch

import isolated_app_data  # noqa: F401
from app.core.utils import openai_compat


class ProxyCompatibilityTests(unittest.TestCase):
    def setUp(self):
        self.routes = {
            "http://": "http://proxy.invalid:3128",
            "https://": "http://proxy.invalid:3129",
            "all://": "socks5h://proxy.invalid:8080",
            "all://localhost": None,
            "all://*.example.test": None,
        }

    def test_dedicated_routes_and_exclusions_preserved_without_mutation(self):
        original = self.routes.copy()
        for name, transport in (("OpenAI", "DefaultHttpxClient"), ("AsyncOpenAI", "DefaultAsyncHttpxClient")):
            with self.subTest(name=name), \
                    patch.object(openai_compat.httpx, "__version__", "0.27.2"), \
                    patch("httpx._utils.get_environment_proxies", return_value=self.routes), \
                    patch.object(openai_compat.openai, transport) as make_http, \
                    patch.object(openai_compat.openai, name) as sdk:
                getattr(openai_compat, name)(api_key="test", timeout=12)
                make_http.assert_called_once_with(
                    proxies={k: v for k, v in original.items() if k != "all://"}, timeout=12)
                sdk.assert_called_once_with(api_key="test", timeout=12, http_client=make_http.return_value)
                self.assertEqual(self.routes, original)

    def test_required_fallback_or_explicit_transport_is_untouched(self):
        transport = Mock()
        for missing in ("http://", "https://", "all://"):
            routes = {k: v for k, v in self.routes.items() if k != missing}
            with patch("httpx._utils.get_environment_proxies", return_value=routes):
                self.assertEqual(openai_compat._client_options({}, transport), {})
        with patch("httpx._utils.get_environment_proxies", return_value=self.routes):
            custom = {"http_client": object()}
            self.assertIs(openai_compat._client_options(custom, transport), custom)
        transport.assert_not_called()
