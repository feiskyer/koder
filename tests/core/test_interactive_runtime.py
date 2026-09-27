"""Tests for interactive runtime features: keybindings, notifications."""

import asyncio
import time
from unittest.mock import patch

from koder_agent.core.interactive import InteractivePrompt
from koder_agent.core.keybindings import KeybindingManager


class TestKeybindingOverrides:
    """Test keybinding override system."""

    def test_keybinding_manager_loads_defaults(self, tmp_path):
        """Keybinding manager should load defaults when no config exists."""
        config_path = tmp_path / "keybindings.json"
        mgr = KeybindingManager(config_path=config_path)

        # Should return default bindings
        assert mgr.get_key("submit") == "enter"
        assert mgr.get_key("cancel") == "c-c"
        assert mgr.get_key("newline") == "c-j"

    def test_keybinding_manager_loads_overrides(self, tmp_path):
        """Keybinding manager should load user overrides from config."""
        config_path = tmp_path / "keybindings.json"
        config_path.write_text('{"submit": "c-s", "cancel": null}')

        mgr = KeybindingManager(config_path=config_path)

        # Override should apply
        assert mgr.get_key("submit") == "c-s"
        # Null should unbind
        assert mgr.get_key("cancel") is None
        # Defaults should still work
        assert mgr.get_key("newline") == "c-j"

    def test_interactive_prompt_initializes_keybinding_manager(self, tmp_path):
        """InteractivePrompt should initialize KeybindingManager."""
        # Create a temporary koder dir
        koder_dir = tmp_path / ".koder"
        koder_dir.mkdir()

        with patch("koder_agent.core.interactive.Path.home", return_value=tmp_path):
            prompt = InteractivePrompt(commands={"/test": "Test command"})

            assert prompt.keybinding_manager is not None
            assert isinstance(prompt.keybinding_manager, KeybindingManager)


class TestNotifications:
    """Test desktop notifications for long operations."""

    def test_mark_response_timing(self):
        """mark_response_start/complete should track timing correctly."""
        prompt = InteractivePrompt(commands={})

        # Initially no start time
        assert prompt._last_response_start_time is None

        # Mark start
        prompt.mark_response_start()
        assert prompt._last_response_start_time is not None

        # Small delay
        time.sleep(0.1)

        # Mark complete without notification (< 30s)
        with patch("koder_agent.core.notifications.notify") as mock_notify:
            prompt.mark_response_complete()
            mock_notify.assert_not_called()

        # Start time should be reset
        assert prompt._last_response_start_time is None

    def test_notification_sent_for_long_operation(self):
        """Notification should be sent for operations > 30 seconds."""
        prompt = InteractivePrompt(commands={})

        # Mock the start time to be 35 seconds ago
        prompt._last_response_start_time = time.monotonic() - 35

        with patch("koder_agent.core.notifications.notify") as mock_notify:
            prompt.mark_response_complete()
            mock_notify.assert_called_once_with("Koder", "Task completed")

    def test_notification_not_sent_for_short_operation(self):
        """Notification should NOT be sent for operations < 30 seconds."""
        prompt = InteractivePrompt(commands={})

        # Mock the start time to be 10 seconds ago
        prompt._last_response_start_time = time.monotonic() - 10

        with patch("koder_agent.core.notifications.notify") as mock_notify:
            prompt.mark_response_complete()
            mock_notify.assert_not_called()

    def test_refresh_prompt_suggestion_sets_empty_prompt_ghost(self):
        """Post-turn suggestion generation should update ghost text state."""
        prompt = InteractivePrompt(commands={})

        suggestion = asyncio.run(
            prompt.refresh_prompt_suggestion("fix the bug", "The test suite failed")
        )

        assert suggestion == "Run the tests"
        assert prompt.auto_suggest.get_speculative_suggestion() == "Run the tests"

    def test_metadata_clears_a_stale_suggestion_without_another_inference(self):
        prompt = InteractivePrompt(commands={})
        prompt.auto_suggest.set_speculative_suggestion("Run the tests")

        with patch("asyncio.to_thread", side_effect=AssertionError("metadata must stay quiet")):
            suggestion = asyncio.run(
                prompt.refresh_prompt_suggestion(
                    "/version",
                    "build_time: scenario-build",
                    result_kind="command",
                )
            )

        assert suggestion is None
        assert prompt.auto_suggest.get_speculative_suggestion() is None

    def test_shell_errors_keep_useful_suggestions(self):
        prompt = InteractivePrompt(commands={})
        suggestion = asyncio.run(
            prompt.refresh_prompt_suggestion(
                "!synthetic-command", "synthetic command error", result_kind="shell"
            )
        )
        assert suggestion == "Fix the error"
        assert prompt.auto_suggest.get_speculative_suggestion() == "Fix the error"


class TestIntegration:
    """Integration tests for runtime features."""

    def test_full_response_lifecycle(self):
        """Test full lifecycle: start -> complete -> notification."""
        prompt = InteractivePrompt(commands={})

        # Simulate a long operation
        prompt.mark_response_start()
        prompt._last_response_start_time = time.monotonic() - 35  # Override to 35s ago

        with patch("koder_agent.core.notifications.notify") as mock_notify:
            prompt.mark_response_complete()

            # Should have notified
            mock_notify.assert_called_once()
