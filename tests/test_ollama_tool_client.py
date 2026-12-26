"""Tests hors réseau du client d'outils natifs Ollama."""

import json
from pathlib import Path
import sys
import unittest
from urllib import error


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from ollama_client import LLMResponseError, LLMUnavailableError  # noqa: E402
from ollama_tool_client import OllamaNativeToolClient  # noqa: E402


TOOL = {
    "type": "function",
    "function": {
        "name": "outil_fictif",
        "description": "Outil fictif de test.",
        "parameters": {
            "type": "object",
            "additionalProperties": False,
            "required": ["theme"],
            "properties": {"theme": {"type": "string", "enum": ["sommeil"]}},
        },
    },
}


class FakeResponse:
    def __init__(self, body):
        self.body = body

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        return False

    def getcode(self):
        return 200

    def read(self):
        return self.body


class FakeOpener:
    def __init__(self, response=None, exception=None):
        self.response = response
        self.exception = exception
        self.request = None

    def open(self, http_request, timeout):
        del timeout
        self.request = http_request
        if self.exception:
            raise self.exception
        return self.response


class TestOllamaNativeToolClient(unittest.TestCase):
    def test_envoie_tools_sans_format_et_lit_contenu_vide(self):
        body = json.dumps(
            {
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "function": {
                                "index": 0,
                                "name": "outil_fictif",
                                "arguments": {"theme": "sommeil"},
                            }
                        }
                    ],
                }
            }
        ).encode()
        client = OllamaNativeToolClient()
        opener = FakeOpener(FakeResponse(body))
        client._opener = opener
        response = client.chat_with_tools(
            [{"role": "user", "content": "Exemple fictif"}],
            tools=[TOOL],
        )
        payload = json.loads(opener.request.data)
        self.assertIn("tools", payload)
        self.assertNotIn("format", payload)
        self.assertFalse(payload["stream"])
        self.assertFalse(payload["think"])
        self.assertEqual(response.tool_calls[0].name, "outil_fictif")
        self.assertEqual(response.tool_calls[0].arguments, {"theme": "sommeil"})

    def test_zero_et_plusieurs_appels_sont_representes_sans_texte_brut(self):
        for raw_calls, expected_count in (([], 0), ([
            {"function": {"name": "outil_fictif", "arguments": {"theme": "sommeil"}}},
            {"function": {"name": "outil_fictif", "arguments": {"theme": "sommeil"}}},
        ], 2)):
            with self.subTest(expected_count=expected_count):
                body = json.dumps({"message": {"content": "texte ignoré", "tool_calls": raw_calls}}).encode()
                client = OllamaNativeToolClient()
                client._opener = FakeOpener(FakeResponse(body))
                response = client.chat_with_tools(
                    [{"role": "user", "content": "Exemple fictif"}],
                    tools=[TOOL],
                )
                self.assertEqual(len(response.tool_calls), expected_count)
                self.assertNotIn("texte ignoré", repr(response))

    def test_appel_malforme_et_panne_sont_controles(self):
        client = OllamaNativeToolClient()
        client._opener = FakeOpener(FakeResponse(b'{"message":{"tool_calls":[{}]}}'))
        with self.assertRaises(LLMResponseError):
            client.chat_with_tools(
                [{"role": "user", "content": "Exemple fictif"}],
                tools=[TOOL],
            )
        client._opener = FakeOpener(exception=error.URLError("fictif"))
        with self.assertRaises(LLMUnavailableError):
            client.chat_with_tools(
                [{"role": "user", "content": "Exemple fictif"}],
                tools=[TOOL],
            )


if __name__ == "__main__":
    unittest.main()
