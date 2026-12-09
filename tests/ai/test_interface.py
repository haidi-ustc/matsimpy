"""Provider parsing, REPL commands, terminal, CLI and doctor."""

from __future__ import annotations

import json
import re
import sys

import pytest

from matsimpy.ai.agent import Agent
from matsimpy.ai.doctor import Doctor, render_diagnostics
from matsimpy.ai.provider import (
    DEFAULT_BASE_URL,
    DEFAULT_MODEL,
    EFFORTS,
    MODELS,
    ChatMessage,
    DeepSeekProvider,
    ToolCall,
    parse_chat_completion,
)
from matsimpy.ai.repl import ReplController
from matsimpy.ai.skills import PACKAGED_SKILLS, SkillLibrary
from matsimpy.ai.terminal import PlainTerminal, format_event, markdown_printer

from .test_mcp import ROOT, our_server
from .test_skills import make_skill

typer_testing = pytest.importorskip("typer.testing")


# --------------------------------------------------------------------------- provider


def test_parse_chat_completion_with_tool_calls():
    response = parse_chat_completion({
        "choices": [{"finish_reason": "tool_calls", "message": {
            "role": "assistant", "content": None, "reasoning_content": "Translate first.", "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "translate", "arguments": '{"vector": [1, 0, 0]}'}},
            {"id": "c2", "type": "function", "function": {"name": "broken", "arguments": "{not json"}},
        ]}}],
        "usage": {"prompt_tokens": 12, "completion_tokens": 3, "total_tokens": 15, "details": {}},
    })
    assert response.finish_reason == "tool_calls" and response.message.content == ""
    assert response.tool_calls[0] == ToolCall("c1", "translate", {"vector": [1, 0, 0]})
    # invalid JSON reaches the executor as an argument it rejects, so the model sees the problem
    assert response.tool_calls[1].arguments == {"__invalid_json__": "{not json"}
    assert response.usage == {"prompt_tokens": 12, "completion_tokens": 3, "total_tokens": 15}
    assert response.message.to_dict()["tool_calls"][0]["function"]["arguments"] == '{"vector": [1, 0, 0]}'
    assert response.message.to_dict()["reasoning_content"] == "Translate first."
    assert ChatMessage.from_dict(response.message.to_dict()) == response.message


class Reply:
    def __init__(self, status=200, body=None, headers=None):
        self.status_code, self.headers = status, headers or {}
        self.body = body or {"choices": [{"message": {"content": "hi"}, "finish_reason": "stop"}]}
        self.text = json.dumps(self.body)

    def json(self):
        return self.body


@pytest.fixture
def post(monkeypatch):
    """Replace requests.post by a queue of replies; records every request."""
    sent, replies = [], []

    def fake(url, json, headers, timeout):
        sent.append({"url": url, "payload": json, "headers": headers})
        reply = replies.pop(0) if replies else Reply()
        if isinstance(reply, BaseException):
            raise reply
        return reply

    monkeypatch.setattr("requests.post", fake)
    return sent, replies


TOOLS = [{"type": "function", "function": {"name": "t", "parameters": {"type": "object"}}}]


def test_deepseek_provider_request(post, monkeypatch):
    sent, _ = post
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.delenv("MATSIMPY_AI_EFFORT", raising=False)
    with pytest.raises(ValueError, match="DEEPSEEK_API_KEY"):
        DeepSeekProvider()
    provider = DeepSeekProvider("key", "deepseek-flash", "https://example.org/v1/")
    assert provider.chat([ChatMessage.user("hello")], TOOLS).message.content == "hi"
    assert sent[0]["url"] == "https://example.org/v1/chat/completions"
    assert sent[0]["payload"]["model"] == "deepseek-flash" and sent[0]["payload"]["tool_choice"] == "auto"
    assert sent[0]["payload"]["reasoning_effort"] == "high"  # the shipped default
    assert sent[0]["headers"]["Authorization"] == "Bearer key"


def test_provider_settings_come_from_config_yaml_before_the_environment(monkeypatch, tmp_path):
    from matsimpy.config import ConfigManager

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))  # Windows
    for variable in ("DEEPSEEK_API_KEY", "MATSIMPY_AI_MODEL", "MATSIMPY_AI_BASE_URL", "MATSIMPY_AI_EFFORT"):
        monkeypatch.delenv(variable, raising=False)
    with pytest.raises(ValueError, match="DEEPSEEK_API_KEY"):
        DeepSeekProvider()

    config = ConfigManager()
    config.set("ai.provider.api_key", "sk-from-file")
    config.set("ai.provider.model", "deepseek-flash")
    config.set("ai.provider.base_url", "https://file.example/v1")
    config.set("ai.provider.reasoning_effort", "low")
    config.save()
    provider = DeepSeekProvider()
    assert provider.endpoint == "https://file.example/v1/chat/completions"
    assert (provider.api_key, provider.model, provider.reasoning_effort) == ("sk-from-file", "deepseek-flash", "low")

    # the stored value wins over the environment; an argument wins over both
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-from-env")
    assert DeepSeekProvider().api_key == "sk-from-file"
    assert DeepSeekProvider("sk-argument").api_key == "sk-argument"
    # a setting the file lacks still comes from its environment variable
    monkeypatch.setenv("MATSIMPY_AI_EFFORT", "max")
    config.set("ai.provider.reasoning_effort", None)
    config.save()
    assert DeepSeekProvider().reasoning_effort == "max"


def test_the_default_model_is_deepseek_flash(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))  # Windows
    monkeypatch.delenv("MATSIMPY_AI_MODEL", raising=False)
    provider = DeepSeekProvider("key")
    assert (provider.model, provider.base_url) == ("deepseek-flash", "https://api.deepseek.com")
    assert provider.reasoning_effort == "high"


def test_the_shipped_provider_defaults_are_offered():
    """config.yaml carries the defaults the provider documents; keep the two in step."""
    from matsimpy.config import get_default_config

    shipped = get_default_config()["ai"]["provider"]
    assert (shipped["model"], shipped["base_url"]) == (DEFAULT_MODEL, DEFAULT_BASE_URL)
    assert shipped["model"] in MODELS and shipped["reasoning_effort"] in EFFORTS
    assert shipped["api_key"] is None


@pytest.mark.parametrize("effort, fields", [
    ("low", {"reasoning_effort": "low"}),
    ("max", {"reasoning_effort": "max"}),
    ("off", {"thinking": {"type": "disabled"}}),
])
def test_deepseek_provider_reasoning_effort(effort, fields):
    payload = DeepSeekProvider("key", reasoning_effort=effort).payload([ChatMessage.user("hi")])
    assert {key: payload[key] for key in fields} == fields
    with pytest.raises(ValueError, match="reasoning_effort"):
        DeepSeekProvider("key", reasoning_effort="medium")


def test_a_null_effort_sends_no_effort_field(monkeypatch, tmp_path):
    """A null setting hands the choice to the environment, and None sends no field."""
    from matsimpy.config import ConfigManager

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))  # Windows
    monkeypatch.delenv("MATSIMPY_AI_EFFORT", raising=False)
    config = ConfigManager()
    config.set("ai.provider.reasoning_effort", None)
    config.save()
    payload = DeepSeekProvider("key").payload([ChatMessage.user("hi")])
    assert "reasoning_effort" not in payload and "thinking" not in payload


def test_deepseek_provider_retries_transient_failures(post):
    import requests

    sent, replies = post
    provider = DeepSeekProvider("key", max_retries=3)
    waits = []
    provider._sleep = waits.append
    replies += [requests.ConnectionError("reset"), Reply(503), Reply(429, headers={"Retry-After": "7"})]
    assert provider.chat([ChatMessage.user("hi")]).message.content == "hi"
    assert len(sent) == 4 and waits == [1, 2, 7.0]


def test_deepseek_provider_reports_the_api_error_and_gives_up(post):
    sent, replies = post
    provider = DeepSeekProvider("key", max_retries=1)
    provider._sleep = lambda seconds: None
    replies += [Reply(400, {"error": {"message": "reasoning_content is missing"}})]
    with pytest.raises(RuntimeError, match="HTTP 400 .*reasoning_content is missing"):
        provider.chat([ChatMessage.user("hi")])
    assert len(sent) == 1  # a client error is not retried
    replies += [Reply(503), Reply(503)]
    with pytest.raises(RuntimeError, match="HTTP 503"):
        provider.chat([ChatMessage.user("hi")])
    assert len(sent) == 3


# --------------------------------------------------------------------------- REPL


@pytest.fixture
def agent(tmp_path, scripted):
    agent = Agent(scripted("an answer", "retried", "after skill"), workspace=tmp_path / "ws",
                  skills=SkillLibrary(tmp_path / "ws", user=tmp_path / "skills", packaged=PACKAGED_SKILLS),
                  mcp_servers={"remote": our_server(tmp_path / "remote")})
    yield agent
    agent.close()


def test_repl_commands(agent, tmp_path):
    repl = ReplController(agent)
    assert "/resume" in repl.execute("/help").text
    assert repl.complete("/re") == ("/reject", "/resume", "/retry")
    assert not repl.execute("/nope").ok

    assert repl.execute("/sessions").text == "No saved sessions."
    agent.run("first")
    assert agent.session.id in repl.execute("/sessions").text
    assert repl.execute("/retry").text == "retried"
    assert repl.execute("/undo").text == "Removed the turn: first"
    assert repl.execute("/undo").ok is False
    assert repl.execute("/usage").data == {"prompt_tokens": 20, "completion_tokens": 4}
    saved = repl.execute(f"/save {tmp_path / 'copy.json'}")
    assert saved.ok and json.loads((tmp_path / "copy.json").read_text())["id"] == agent.session.id
    old = agent.session.id
    assert repl.execute("/new").ok and agent.session.id != old
    assert repl.execute(f"/resume {old}").text.startswith(f"Resumed {old}")
    assert repl.execute("/resume nope").ok is False

    assert "make_supercell" in repl.execute("/tools supercell").text
    assert repl.execute("/tool make_supercell").data.name == "make_supercell"
    assert repl.execute("/tools reload").ok
    assert "remote (stdio, protocol 2025-11-25): remote__" in repl.execute("/mcp").text
    assert repl.execute("/model other-model").text == "Model: other-model"
    assert str(agent.workspace.path) in repl.execute("/workspace").text
    assert repl.execute("/quit").exit


def test_repl_skill_commands(agent, tmp_path):
    repl = ReplController(agent)
    assert "vasp-inputs (packaged)" in repl.execute("/skills").text
    activated = repl.execute("/skill vasp-inputs")
    assert activated.text == "Activated vasp-inputs. Tools: kpoint_mesh."
    assert agent.session.messages[-1]["content"].startswith("[I activated the skill vasp-inputs.")
    assert "* vasp-inputs" in repl.execute("/skills").text

    source = make_skill(tmp_path / "src", "my-skill")
    assert repl.execute(f"/skills validate {source}").text == "Valid."
    assert repl.execute(f"/skills install {source}").ok
    assert repl.execute(f"/skills install {source}").ok is False
    assert repl.execute(f"/skills install {source} --replace").ok
    assert repl.execute("/skills remove my-skill").ok
    assert not repl.execute("/skills frobnicate").ok

    agent.skills.create_draft("draft-one", "A draft.", "Do it.")
    assert repl.execute("/drafts").text == "draft-one: A draft."
    assert repl.execute("/drafts draft-one").text.endswith("Do it.")
    assert repl.execute("/approve draft-one").ok
    agent.skills.create_draft("draft-two", "Another.", "x")
    assert repl.execute("/reject draft-two").ok and repl.execute("/drafts").text == "No drafts."


def test_plain_terminal(agent):
    lines = iter(["", "/usage", "hello", "/quit"])
    output = []
    PlainTerminal(ReplController(agent), input_reader=lambda prompt: next(lines), output_writer=output.append).run()
    assert output == [output[0], "No usage yet.", "an answer", "Goodbye."]

    output.clear()
    PlainTerminal(ReplController(agent), input_reader=lambda p: (_ for _ in ()).throw(EOFError()),
                  output_writer=output.append).run()
    assert output[-1] == "Goodbye."


MARKDOWN = "## Result\n\n**NaCl** has `2` atoms.\n\n| a | b |\n|---|---|\n| 1 | 2 |\n"


def test_markdown_printer_renders_on_a_terminal_and_keeps_source_when_piped():
    import io

    pytest.importorskip("rich")

    class Tty(io.StringIO):
        def isatty(self):
            return True

    piped, tty = io.StringIO(), Tty()
    markdown_printer(piped)(MARKDOWN)
    markdown_printer(tty)(MARKDOWN)
    assert piped.getvalue() == MARKDOWN + "\n"
    rendered = re.sub(r"\x1b\[[0-9;]*m", "", tty.getvalue())  # rich colours a terminal
    assert "NaCl has 2 atoms." in rendered and "**" not in rendered and "|---|" not in rendered
    raw = Tty()
    markdown_printer(raw, markdown=False)(MARKDOWN)
    assert raw.getvalue() == MARKDOWN + "\n"


def test_plain_terminal_renders_answers_as_markdown(agent, capsys):
    pytest.importorskip("rich")
    agent.provider.script[:] = [MARKDOWN]
    lines = iter(["show it", "/quit"])
    PlainTerminal(ReplController(agent), input_reader=lambda prompt: next(lines), markdown=True).run()
    output = re.sub(r"\x1b\[[0-9;]*m", "", capsys.readouterr().out)
    assert "NaCl has 2 atoms." in output and "**NaCl**" not in output
    assert output.rstrip().endswith("Goodbye.")


def test_format_event():
    assert format_event("tool_call", {"name": "t", "arguments": {"a": 1}}) == '  → t {"a": 1}'
    assert format_event("tool_result", {"name": "t", "ok": False, "result": {"error": "bad"}}) == "  ✗ t: bad"
    assert format_event("tool_result", {"name": "t", "ok": True, "result": {}}) is None


# --------------------------------------------------------------------------- doctor and CLI


def test_doctor_offline_and_network(tmp_path):
    workspace = tmp_path / "ws"
    make_skill(workspace / ".matsimpy" / "skills", "Bad_Name")
    (tmp_path / "mcp.json").write_text(json.dumps({"mcpServers": {"remote": {
        "command": our_server(tmp_path).command, "args": list(our_server(tmp_path).args),
        "cwd": our_server(tmp_path).cwd}}}))
    doctor = Doctor(workspace=workspace, environ={}, mcp_config=[tmp_path / "mcp.json"],
                    skills=SkillLibrary(workspace, user=tmp_path / "user"))
    offline = {d.code: d for d in doctor.run()}
    assert offline["provider-api-key"].status == "warn"
    assert offline["tools"].status == "pass" and offline["tools"].summary.endswith("tools")
    assert offline["skills"].status in {"pass", "warn"}
    assert offline["mcp:remote"].summary.startswith("stdio")
    assert "not connected" in offline["mcp:remote"].summary

    def failing_probe():
        raise RuntimeError("Authorization: Bearer sk-secret")

    online = Doctor(workspace=workspace, environ={"DEEPSEEK_API_KEY": "sk-secret"},
                    mcp_config=[tmp_path / "mcp.json"], network_probe=failing_probe,
                    skills=SkillLibrary(workspace, user=tmp_path / "user")).run(network=True)
    text = render_diagnostics(online)
    assert "sk-secret" not in text
    assert "[FAIL] provider-network" in text
    assert "connected (protocol 2025-11-25)" in text


def test_doctor_reports_bad_mcp_config(tmp_path):
    (tmp_path / "mcp.json").write_text('{"mcpServers": {"x": {}}}')
    (diagnostic,) = [d for d in Doctor(workspace=tmp_path, environ={}, mcp_config=[tmp_path / "mcp.json"]).run()
                     if d.code == "mcp-config"]
    assert diagnostic.status == "fail" and "exactly one of" in diagnostic.summary


def test_cli(tmp_path, monkeypatch, scripted):
    from matsimpy.ai import cli

    runner = typer_testing.CliRunner()
    result = runner.invoke(cli.app, ["tools", "list", "supercell"])
    assert result.exit_code == 0 and result.output.startswith("make_supercell:")
    shown = runner.invoke(cli.app, ["tools", "show", "make_supercell"])
    assert json.loads(shown.output)["name"] == "make_supercell"
    assert runner.invoke(cli.app, ["tools", "show", "nope"]).exit_code == 1

    workspace = str(tmp_path / "ws")
    source = make_skill(tmp_path / "src", "cli-skill")
    assert runner.invoke(cli.app, ["skills", "validate", str(source)]).output.strip() == "Valid."
    installed = runner.invoke(cli.app, ["skills", "install", str(source), "-w", workspace])
    assert installed.exit_code == 0, installed.output
    assert "cli-skill (user)" in runner.invoke(cli.app, ["skills", "list", "-w", workspace]).output
    assert runner.invoke(cli.app, ["skills", "install", str(source), "-w", workspace]).exit_code == 1
    assert runner.invoke(cli.app, ["skills", "remove", "cli-skill", "-w", workspace]).exit_code == 0

    doctor = runner.invoke(cli.app, ["doctor", "-w", workspace])
    assert "[PASS] tools" in doctor.output

    agents = []

    def build(*args, **kwargs):
        agents.append(Agent(scripted("Done."), workspace=workspace, mcp_servers={}))
        return agents[-1]

    monkeypatch.setattr(cli, "build_agent", build)
    one_shot = runner.invoke(cli.app, ["-c", "do it"])
    assert one_shot.exit_code == 0 and one_shot.stdout.strip() == "Done."
    session_id = agents[0].session.id
    assert one_shot.stderr.strip() == f"Session {session_id}; continue with: matsimpy-ai -r {session_id}"
    again = runner.invoke(cli.app, ["-r", "last", "-c", "and again"])
    assert again.exit_code == 0 and agents[1].session.id == session_id
    assert [m["content"] for m in agents[1].provider.requests[0]["messages"] if m["role"] == "user"] == [
        "do it", "and again"]
    missing = runner.invoke(cli.app, ["-r", "nope", "-c", "x"])
    assert missing.exit_code == 2 and "no saved session 'nope'" in missing.stderr

    def failing(*args, **kwargs):
        return Agent(scripted(RuntimeError("provider down")), workspace=workspace, mcp_servers={})

    monkeypatch.setattr(cli, "build_agent", failing)
    failed = runner.invoke(cli.app, ["-c", "do it", "--raw"])
    assert failed.exit_code == 1 and "provider down" in failed.output


def test_cli_config_shows_and_stores_the_provider_settings(tmp_path, monkeypatch):
    import stat

    import yaml

    from matsimpy.ai import cli

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))  # Windows
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    runner = typer_testing.CliRunner()
    config_file = tmp_path / ".matsimpy" / "config.yaml"

    shown = runner.invoke(cli.app, ["config"])
    assert shown.exit_code == 0, shown.output
    assert "ai.provider.api_key" in shown.output and "(not set)" in shown.output

    saved = runner.invoke(cli.app, ["config", "--api-key", "sk-secret-1234"])
    assert saved.exit_code == 0, saved.output
    assert "Saved ai.provider.api_key" in saved.output
    assert "...1234" in saved.output and "sk-secret-1234" not in saved.output  # the key is masked
    assert yaml.safe_load(config_file.read_text())["ai"]["provider"]["api_key"] == "sk-secret-1234"
    assert stat.S_IMODE(config_file.stat().st_mode) == 0o600

    asked = runner.invoke(cli.app, ["config", "--ask"], input="sk-asked-9876\nsk-asked-9876\n")
    assert asked.exit_code == 0, asked.output
    assert yaml.safe_load(config_file.read_text())["ai"]["provider"]["api_key"] == "sk-asked-9876"

    tuned = runner.invoke(cli.app, ["config", "--model", "deepseek-flash", "--effort", "low"])
    assert tuned.exit_code == 0, tuned.output
    stored = yaml.safe_load(config_file.read_text())["ai"]["provider"]
    assert stored["model"] == "deepseek-flash" and stored["reasoning_effort"] == "low"

    removed = runner.invoke(cli.app, ["config", "--unset-api-key"])
    assert removed.exit_code == 0 and "(not set)" in removed.output
    assert yaml.safe_load(config_file.read_text())["ai"]["provider"]["api_key"] is None

    assert runner.invoke(cli.app, ["config", "--effort", "medium"]).exit_code == 2
    assert runner.invoke(cli.app, ["config", "--api-key", "sk-x", "--ask"]).exit_code == 2


def test_cli_mcp_serve_is_a_working_server(tmp_path):
    from matsimpy.ai.mcp import MCPClient, MCPServerConfig

    config = MCPServerConfig("cli", command=sys.executable, timeout=60, cwd=str(ROOT),
                             args=("-m", "matsimpy.ai.cli", "mcp", "serve", "-w", str(tmp_path)))
    with MCPClient(config) as client:
        result = client.call_tool("from_prototype", {"prototype": "sc", "species": "Po", "lattice_constant": 3.35})
    assert result["structuredContent"]["formula"] == "Po"
