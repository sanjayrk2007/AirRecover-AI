import json
from types import SimpleNamespace

import pytest

from src.assistant.advisory import advise
from src.assistant.ollama_adapter import OllamaAdapter, OllamaConfig

QUESTION = "Should we shift to AWS due to a hypothetical Microsoft outage?"


def test_advice_without_run(monkeypatch):
    def generate(self, system, prompt, budget):
        assert json.loads(prompt) == {"question": QUESTION, "previous_topic": ""}
        assert budget == 180
        return SimpleNamespace(error=None, done_reason="stop",
                               raw_response="Test identity failover before migrating.")

    monkeypatch.setattr(OllamaAdapter, "generate_explanation", generate)
    reply = advise({"question": QUESTION, "pipeline_result": "private"}, OllamaConfig(enabled=True))
    assert reply == {"kind": "advisory", "answer": "Test identity failover before migrating."}


@pytest.mark.parametrize("answer", ["F001 is cancelled", "Microsoft is down",
                                    "Costs are $500", "UNSUPPORTED", "<script>"])
def test_inappropriate_output(monkeypatch, answer):
    monkeypatch.setattr(OllamaAdapter, "generate_explanation", lambda *a, **k:
                        SimpleNamespace(error=None, done_reason="stop", raw_response=answer))
    assert advise({"question": QUESTION}, OllamaConfig(enabled=True))["kind"] == "unsupported"


def test_advisory_disabled_and_invalid():
    cfg = OllamaConfig(enabled=False)
    with pytest.raises(RuntimeError, match="disabled"):
        advise({"question": QUESTION}, cfg)
    with pytest.raises(ValueError):
        advise({"question": []}, cfg)
    assert advise({"question": "Cancel F001"}, cfg)["kind"] == "unsupported"


def test_advice_http_without_recovery(monkeypatch):
    import threading
    from http.server import ThreadingHTTPServer
    from urllib.request import Request, urlopen
    from src.api.server import AirRecoverHandler

    monkeypatch.setenv("AIRRECOVER_LLM_ENABLED", "true")
    monkeypatch.setattr(OllamaAdapter, "generate_explanation", lambda *a, **k:
                        SimpleNamespace(error=None, done_reason="stop", raw_response="Test failover."))
    with ThreadingHTTPServer(("127.0.0.1", 0), AirRecoverHandler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            request = Request(f"http://127.0.0.1:{server.server_port}/api/assistant/advice",
                              data=json.dumps({"question": QUESTION}).encode(),
                              headers={"Content-Type": "application/json"})
            with urlopen(request, timeout=5) as response:
                assert json.load(response) == {"kind": "advisory", "answer": "Test failover."}
        finally:
            server.shutdown()
            thread.join()
