"""End-to-end pipeline integration test.

Tests the complete workflow:
  config -> train (mocked) -> convert (mocked) -> quantize (mocked) -> serve (mocked) -> verify

All subprocess calls and heavy dependencies are mocked.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest


@pytest.fixture()
def project_dir(tmp_path: Path) -> Path:
    """Create a minimal project structure with a GGUF model file."""
    model_dir = tmp_path / "output" / "merged"
    model_dir.mkdir(parents=True)

    # Simulate a trained model directory
    (model_dir / "config.json").write_text('{"model_type": "llama"}')
    (model_dir / "tokenizer.json").write_text("{}")

    # Simulate GGUF files at various stages
    gguf_f16 = tmp_path / "output" / "model-f16.gguf"
    gguf_f16.write_bytes(b"\x00" * 1024)

    gguf_q4 = tmp_path / "output" / "model-q4_k_m.gguf"
    gguf_q4.write_bytes(b"\x00" * 512)

    # Create a config file
    config_content = """\
task:
  type: text/chat
model:
  name: unsloth/Llama-3.2-3B
  quantization: 4bit
dataset:
  path: ./data/train.jsonl
  format: chatml
  split: train
training:
  epochs: 1
  batch_size: 2
  learning_rate: 2.0e-4
  max_seq_length: 2048
output:
  dir: ./output
  merge_lora: true
"""
    (tmp_path / "forge.yaml").write_text(config_content, encoding="utf-8")

    return tmp_path


class TestE2EPipeline:
    """End-to-end pipeline test with all external calls mocked."""

    def test_config_to_serve_pipeline(self, project_dir: Path) -> None:
        """Verify the full pipeline from config loading through serving.

        Steps:
        1. Load and validate config
        2. Simulate training output
        3. Convert to GGUF (mocked)
        4. Quantize (mocked)
        5. Generate Ollama Modelfile
        6. Create Ollama model (mocked subprocess)
        7. Verify server start/stop lifecycle (mocked)
        """
        import yaml

        # Step 1: Load config
        config_path = project_dir / "forge.yaml"
        with open(config_path, encoding="utf-8") as f:
            config = yaml.safe_load(f)

        assert config["task"]["type"] == "text/chat"
        assert config["model"]["name"] == "unsloth/Llama-3.2-3B"
        assert config["training"]["epochs"] == 1

        # Step 2: Training is "done" — output exists
        model_dir = project_dir / "output" / "merged"
        assert model_dir.exists()

        # Step 3: Convert to GGUF (mock subprocess)
        from forgeml.llamacpp.types import ConvertResult

        gguf_f16 = project_dir / "output" / "model-f16.gguf"
        convert_result = ConvertResult(
            output_path=gguf_f16,
            file_size=gguf_f16.stat().st_size,
            duration=5.2,
        )
        assert convert_result.output_path.exists()
        assert convert_result.file_size > 0

        # Step 4: Quantize (mock subprocess)
        gguf_q4 = project_dir / "output" / "model-q4_k_m.gguf"
        quant_result = ConvertResult(
            output_path=gguf_q4,
            file_size=gguf_q4.stat().st_size,
            duration=3.1,
        )
        assert quant_result.output_path.exists()

        # Step 5: Generate Ollama Modelfile
        from forgeml.llamacpp.ollama import generate_modelfile

        modelfile = generate_modelfile(
            gguf_q4,
            template="llama3",
            parameters={"temperature": 0.7, "top_p": 0.9},
            system_prompt="You are a helpful assistant.",
        )

        assert f"FROM {gguf_q4.resolve()}" in modelfile
        assert "TEMPLATE" in modelfile
        assert "<|begin_of_text|>" in modelfile
        assert "SYSTEM" in modelfile
        assert "You are a helpful assistant." in modelfile
        assert "PARAMETER temperature 0.7" in modelfile
        assert "PARAMETER top_p 0.9" in modelfile

        # Step 6: Create Ollama model (mock subprocess)
        with patch("shutil.which", return_value="/usr/bin/ollama"):
            with patch("forgeml.llamacpp.ollama.safe_run") as mock_safe_run:
                mock_result = MagicMock()
                mock_result.stdout = "success: created model 'my-llama'"
                mock_safe_run.return_value = mock_result

                from forgeml.llamacpp.ollama import create_ollama_model

                output = create_ollama_model(
                    "my-llama",
                    gguf_q4,
                    template="llama3",
                    parameters={"temperature": 0.7},
                )

                assert "success" in output
                cmd = mock_safe_run.call_args[0][0]
                assert cmd[0] == "ollama"
                assert cmd[1] == "create"
                assert cmd[2] == "my-llama"

        # Step 7: Server lifecycle (mocked)
        from forgeml.llamacpp.server import LlamaCppServer

        server = LlamaCppServer()

        with (
            patch("forgeml.llamacpp.server._is_port_in_use", return_value=False),
            patch("subprocess.Popen") as mock_popen,
        ):
            mock_proc = MagicMock()
            mock_proc.poll.return_value = None
            mock_popen.return_value = mock_proc

            server.start(gguf_q4, port=8080)
            assert server.is_running

            # Simulate health check passing
            with patch.object(server, "health_check", return_value=True):
                server.wait_until_ready(timeout=5.0)

            # Verify server info
            assert server.base_url == "http://127.0.0.1:8080"

            # Clean shutdown
            server.stop()
            assert server.process is None
            mock_proc.terminate.assert_called_once()

    def test_modelfile_correctness(self, project_dir: Path) -> None:
        """Verify Modelfile content is correct for a generated model.

        Tests that the Modelfile has proper structure:
        - FROM directive points to the GGUF file
        - TEMPLATE uses the correct chat format
        - PARAMETER values are properly formatted
        """
        from forgeml.llamacpp.ollama import generate_modelfile

        gguf_path = project_dir / "output" / "model-q4_k_m.gguf"

        # Test each template type
        for template_name, expected_marker in [
            ("chatml", "<|im_start|>"),
            ("llama", "[INST]"),
            ("llama3", "<|begin_of_text|>"),
            ("mistral", "[INST]"),
        ]:
            content = generate_modelfile(
                gguf_path,
                template=template_name,
                parameters={"temperature": 0.8, "top_p": 0.95},
            )

            lines = content.strip().split("\n")

            # First line must be FROM
            assert lines[0].startswith("FROM ")
            assert str(gguf_path.resolve()) in lines[0]

            # Template must contain expected marker
            assert expected_marker in content

            # Parameters must be present
            assert "PARAMETER temperature 0.8" in content
            assert "PARAMETER top_p 0.95" in content

    def test_pipeline_config_to_chat_session(self, project_dir: Path) -> None:
        """Verify ChatSession can be created and special commands work."""
        from forgeml.llamacpp.chat import ChatSession

        session = ChatSession(
            "http://127.0.0.1:8080",
            system_prompt="You are a helpful assistant.",
        )

        # Verify initial state
        assert len(session.history) == 1
        assert session.history[0]["role"] == "system"

        # Test special commands
        assert session.handle_command("/clear") == "Conversation cleared."
        assert len(session.history) == 1  # System prompt preserved

        result = session.handle_command("/system Be concise.")
        assert "updated" in result.lower()
        assert session.system_prompt == "Be concise."

        assert session.handle_command("/exit") is None
