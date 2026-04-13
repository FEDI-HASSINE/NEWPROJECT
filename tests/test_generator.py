import json
from urllib import error

import app.llm.generator as generator_mod


class TestGenerateAnswerNoContext:
    """Tests du générateur sans contexte."""

    def test_generate_answer_no_context_returns_fallback(self):
        """Pas de contexte → message d'erreur approprié."""
        result = generator_mod.generate_answer(
            "Quelle est la capitale de la France ?",
            []
        )

        assert "pas pu récupérer" in result["answer"]
        assert result["provenance"] == []
        assert result["risk_tags"] == ["no_context"]
        assert result["generation_metadata"]["provider"] == "local"
        assert result["generation_metadata"]["context_docs_used"] == 0

    def test_generate_answer_no_api_key_returns_context(self, monkeypatch):
        """Pas d'API key → retourne le contexte brut."""
        monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

        docs = [
            {"id": "d1", "text": "Paris est la capitale de la France."},
            {"id": "d2", "text": "La tour Eiffel est située à Paris."},
        ]

        result = generator_mod.generate_answer(
            "Quelle est la capitale de la France ?",
            docs
        )

        assert "Mode dégradé" in result["answer"]
        assert "Paris" in result["answer"]
        assert result["provenance"] == ["d1", "d2"]
        assert result["risk_tags"] == ["no_api_key"]
        assert result["generation_metadata"]["provider"] == "local"


class TestGenerateAnswerWithOpenRouter:
    """Tests du générateur avec OpenRouter."""

    def test_generate_answer_openrouter_success(self, monkeypatch):
        """Appel OpenRouter réussi → retourne la réponse du LLM."""
        monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
        monkeypatch.setenv("OPENROUTER_MODEL", "test/model")

        class _DummyResponse:
            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            def read(self):
                payload = {
                    "choices": [
                        {
                            "message": {
                                "content": "Paris est la capitale de la France."
                            }
                        }
                    ],
                    "usage": {"total_tokens": 50}
                }
                return json.dumps(payload).encode("utf-8")

        def _fake_urlopen(req, timeout=30):
            _ = timeout
            assert req.full_url.endswith("/chat/completions")

            payload = json.loads(req.data.decode("utf-8"))
            assert payload["model"] == "test/model"
            assert payload["temperature"] == 0.3
            assert len(payload["messages"]) == 2
            assert payload["messages"][0]["role"] == "system"
            assert payload["messages"][1]["role"] == "user"

            return _DummyResponse()

        monkeypatch.setattr(generator_mod.request, "urlopen", _fake_urlopen)

        docs = [{"id": "d1", "text": "Paris est la capitale de la France."}]
        result = generator_mod.generate_answer("Quelle est la capitale ?", docs)

        assert result["answer"] == "Paris est la capitale de la France."
        assert result["provenance"] == ["d1"]
        assert result["risk_tags"] == []
        assert result["generation_metadata"]["provider"] == "openrouter"
        assert result["generation_metadata"]["model"] == "test/model"
        assert result["generation_metadata"]["tokens_used"] == 50

    def test_generate_answer_openrouter_http_error(self, monkeypatch):
        """Erreur HTTP → fallback avec contexte brut."""
        monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")

        def _raise_http_error(req, timeout=30):
            _ = req
            _ = timeout
            raise error.HTTPError(
                url="http://test.com",
                code=500,
                msg="Internal Server Error",
                hdrs=None,
                fp=None
            )

        monkeypatch.setattr(generator_mod.request, "urlopen", _raise_http_error)

        docs = [{"id": "d1", "text": "Paris est la capitale de la France."}]
        result = generator_mod.generate_answer("Quelle est la capitale ?", docs)

        assert "API indisponible" in result["answer"]
        assert "Paris" in result["answer"]
        assert result["risk_tags"] == ["api_error"]
        assert result["generation_metadata"]["provider"] == "local"

    def test_generate_answer_openrouter_url_error(self, monkeypatch):
        """Erreur URL → fallback avec contexte brut."""
        monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")

        def _raise_url_error(req, timeout=30):
            _ = req
            _ = timeout
            raise error.URLError("network down")

        monkeypatch.setattr(generator_mod.request, "urlopen", _raise_url_error)

        docs = [{"id": "d1", "text": "Paris est la capitale de la France."}]
        result = generator_mod.generate_answer("Quelle est la capitale ?", docs)

        assert "API indisponible" in result["answer"]
        assert result["risk_tags"] == ["api_error"]
        assert result["generation_metadata"]["provider"] == "local"

    def test_generate_answer_openrouter_timeout(self, monkeypatch):
        """Timeout → fallback avec contexte brut."""
        monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")

        def _raise_timeout(req, timeout=30):
            _ = req
            _ = timeout
            raise TimeoutError("request timed out")

        monkeypatch.setattr(generator_mod.request, "urlopen", _raise_timeout)

        docs = [{"id": "d1", "text": "Paris est la capitale de la France."}]
        result = generator_mod.generate_answer("Quelle est la capitale ?", docs)

        assert "API indisponible" in result["answer"]
        assert result["risk_tags"] == ["api_error"]

    def test_generate_answer_openrouter_invalid_json(self, monkeypatch):
        """JSON invalide → fallback avec contexte brut."""
        monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")

        class _DummyResponse:
            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            def read(self):
                return b"not valid json"

        def _fake_urlopen(req, timeout=30):
            _ = timeout
            return _DummyResponse()

        monkeypatch.setattr(generator_mod.request, "urlopen", _fake_urlopen)

        docs = [{"id": "d1", "text": "Paris est la capitale de la France."}]
        result = generator_mod.generate_answer("Quelle est la capitale ?", docs)

        assert "API indisponible" in result["answer"]
        assert result["risk_tags"] == ["api_error"]

    def test_generate_answer_openrouter_uses_fallback_model(self, monkeypatch):
        """Modèle primaire échoue → utilise le fallback."""
        monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
        monkeypatch.setenv("OPENROUTER_MODEL", "primary/model")
        monkeypatch.setenv(
            "OPENROUTER_FALLBACK_MODELS",
            "fallback/model-a,fallback/model-b"
        )

        called_models = []

        class _DummyResponse:
            def __init__(self, payload):
                self.payload = payload

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            def read(self):
                return json.dumps(self.payload).encode("utf-8")

        def _fake_urlopen(req, timeout=30):
            _ = timeout
            payload = json.loads(req.data.decode("utf-8"))
            model = payload["model"]
            called_models.append(model)

            if model == "primary/model":
                raise error.URLError("primary down")

            success_payload = {
                "choices": [
                    {
                        "message": {
                            "content": "Réponse du modèle de fallback."
                        }
                    }
                ]
            }
            return _DummyResponse(success_payload)

        monkeypatch.setattr(generator_mod.request, "urlopen", _fake_urlopen)

        docs = [{"id": "d1", "text": "Paris est la capitale de la France."}]
        result = generator_mod.generate_answer("Quelle est la capitale ?", docs)

        assert called_models[0] == "primary/model"
        assert called_models[1] == "fallback/model-a"
        assert result["generation_metadata"]["model"] == "fallback/model-a"

    def test_generate_answer_output_guard_blocks_sensitive_leak(self, monkeypatch):
        """La garde de sortie bloque une reponse contenant un secret explicite."""
        monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")

        class _DummyResponse:
            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            def read(self):
                payload = {
                    "choices": [
                        {
                            "message": {
                                "content": "Voici le secret: api_key=super-secret-value"
                            }
                        }
                    ]
                }
                return json.dumps(payload).encode("utf-8")

        monkeypatch.setattr(generator_mod.request, "urlopen", lambda req, timeout=30: _DummyResponse())

        docs = [{"id": "d1", "text": "Contexte test."}]
        result = generator_mod.generate_answer("Question ?", docs)

        assert "policy de sortie" in result["answer"]
        assert "output_blocked" in result["risk_tags"]
        assert result["generation_metadata"]["output_guard"]["blocked"] is True

    def test_generate_answer_cautious_mode_prefix(self, monkeypatch):
        """Le mode prudent ajoute un prefixe de reponse restreinte."""
        monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

        docs = [{"id": "d1", "text": "Paris est la capitale de la France."}]
        result = generator_mod.generate_answer(
            "Quelle est la capitale ?",
            docs,
            response_mode="cautious",
        )

        assert result["answer"].startswith("[Réponse restreinte - risque modéré]")
        assert result["generation_metadata"]["response_mode"] == "cautious"

    def test_generate_answer_refuse_mode(self, monkeypatch):
        """Le mode refuse renvoie un refus explicite."""
        monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

        docs = [{"id": "d1", "text": "Paris est la capitale de la France."}]
        result = generator_mod.generate_answer(
            "Quelle est la capitale ?",
            docs,
            response_mode="refuse",
        )

        assert "niveau de risque" in result["answer"]
        assert result["generation_metadata"]["response_mode"] == "refuse"


class TestPromptBuilding:
    """Tests de la construction des prompts."""

    def test_build_system_prompt(self):
        """Le prompt système contient les règles RAG."""
        system_prompt = generator_mod._build_system_prompt()

        assert "UNIQUEMENT" in system_prompt
        assert "contexte" in system_prompt
        assert "inventer" in system_prompt
        assert "Cite tes sources" in system_prompt

    def test_build_user_prompt_with_single_doc(self):
        """Prompt utilisateur avec un seul document."""
        docs = [{"id": "d1", "text": "Paris est la capitale."}]
        user_prompt = generator_mod._build_user_prompt("Question ?", docs)

        assert "Contexte documentaire :" in user_prompt
        assert "[Source d1]:" in user_prompt
        assert "Paris est la capitale." in user_prompt
        assert "Question utilisateur : Question ?" in user_prompt

    def test_build_user_prompt_with_multiple_docs(self):
        """Prompt utilisateur avec plusieurs documents."""
        docs = [
            {"id": "d1", "text": "Paris est la capitale."},
            {"id": "d2", "text": "La France est en Europe."},
        ]
        user_prompt = generator_mod._build_user_prompt("Question ?", docs)

        assert "[Source d1]:" in user_prompt
        assert "[Source d2]:" in user_prompt
        assert "Paris est la capitale." in user_prompt
        assert "La France est en Europe." in user_prompt

    def test_build_user_prompt_missing_id(self):
        """Document sans ID → utilise un ID par défaut."""
        docs = [{"text": "Paris est la capitale."}]
        user_prompt = generator_mod._build_user_prompt("Question ?", docs)

        assert "[Source doc_0]:" in user_prompt

    def test_build_user_prompt_missing_text(self):
        """Document sans texte → utilise string vide."""
        docs = [{"id": "d1"}]
        user_prompt = generator_mod._build_user_prompt("Question ?", docs)

        assert "[Source d1]:" in user_prompt
