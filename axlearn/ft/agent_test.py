# Copyright © 2023 Apple Inc.

"""Tests for agent.py."""

# pylint: disable=protected-access,wrong-import-position,import-outside-toplevel,unused-argument

import sys
from unittest import mock

# Mock heavy dependencies before importing agent.py.
# agent.py imports axlearn.common.launch, launch_trainer, measurement which pull in
# JAX, TensorFlow, and many other heavy dependencies not needed for unit testing.
sys.modules.setdefault("axlearn.common.launch", mock.MagicMock())
sys.modules.setdefault("axlearn.common.launch_trainer", mock.MagicMock())
sys.modules.setdefault("axlearn.common.measurement", mock.MagicMock())

from absl.testing import absltest, parameterized  # noqa: E402

from axlearn.ft.agent import TerminationAction, _handle_termination_request
from axlearn.ft.utils import TrainerProcessController


class TerminationActionTest(absltest.TestCase):
    """Tests for TerminationAction enum."""

    def test_exit_value(self):
        self.assertEqual(TerminationAction.EXIT.value, "exit")

    def test_restart_value(self):
        self.assertEqual(TerminationAction.RESTART.value, "restart")

    def test_enum_members(self):
        members = list(TerminationAction)
        self.assertEqual(len(members), 2)
        self.assertIn(TerminationAction.EXIT, members)
        self.assertIn(TerminationAction.RESTART, members)


class HandleTerminationRequestTest(parameterized.TestCase):
    """Tests for _handle_termination_request."""

    def test_no_termination_requested(self):
        controller = TrainerProcessController()
        result = _handle_termination_request(controller)
        self.assertIsNone(result)

    @parameterized.parameters(
        "Pod shutdown signal 9",
        "Pod shutdown signal 15",
        "Pod shutdown signal 1",
    )
    def test_pod_shutdown_returns_exit(self, reason):
        controller = TrainerProcessController()
        controller.termination_requested = True
        controller.termination_reason = reason
        result = _handle_termination_request(controller)
        self.assertEqual(result, TerminationAction.EXIT)

    @parameterized.parameters(
        "hang detected",
        "manual restart",
        "JAX re-init after pod shutdown: worker-0",
        "coordinated restart",
        "some other reason",
    )
    def test_non_shutdown_returns_restart(self, reason):
        controller = TrainerProcessController()
        controller.termination_requested = True
        controller.termination_reason = reason
        result = _handle_termination_request(controller)
        self.assertEqual(result, TerminationAction.RESTART)

    def test_termination_resets_flag(self):
        controller = TrainerProcessController()
        controller.termination_requested = True
        controller.termination_reason = "test"
        _handle_termination_request(controller)
        # After handling, the flag should be reset via check_termination_requested.
        self.assertFalse(controller.termination_requested)
        self.assertEqual(controller.termination_reason, "")

    def test_no_termination_leaves_state_unchanged(self):
        controller = TrainerProcessController()
        self.assertFalse(controller.termination_requested)
        result = _handle_termination_request(controller)
        self.assertIsNone(result)
        self.assertFalse(controller.termination_requested)


class RunFtAgentTest(parameterized.TestCase):
    """Tests for run_ft_agent function."""

    @mock.patch("axlearn.ft.agent.StatusMonitor")
    @mock.patch("axlearn.ft.agent.flags")
    @mock.patch("subprocess.Popen")
    def test_successful_training(self, mock_popen, mock_flags, mock_monitor_cls):
        """Test that agent exits cleanly when training succeeds."""
        from axlearn.ft.agent import run_ft_agent

        mock_flags.FLAGS.max_restarts = 3

        mock_monitor = mock_monitor_cls.return_value
        mock_monitor.monitor_training_process.return_value = 0

        mock_process = mock.MagicMock()
        mock_process.__enter__ = mock.MagicMock(return_value=mock_process)
        mock_process.__exit__ = mock.MagicMock(return_value=False)
        mock_popen.return_value = mock_process

        run_ft_agent()
        mock_monitor.start.assert_called_once()
        mock_monitor.stop.assert_called_once()

    @mock.patch("axlearn.ft.agent.StatusMonitor")
    @mock.patch("axlearn.ft.agent.flags")
    @mock.patch("subprocess.Popen")
    def test_training_failure_triggers_restart(self, mock_popen, mock_flags, mock_monitor_cls):
        """Test that agent restarts on training failure."""
        from axlearn.ft.agent import run_ft_agent

        mock_flags.FLAGS.max_restarts = 1

        mock_monitor = mock_monitor_cls.return_value
        # First call fails, second succeeds.
        mock_monitor.monitor_training_process.side_effect = [1, 0]

        mock_process = mock.MagicMock()
        mock_process.__enter__ = mock.MagicMock(return_value=mock_process)
        mock_process.__exit__ = mock.MagicMock(return_value=False)
        mock_popen.return_value = mock_process

        run_ft_agent()
        self.assertEqual(mock_monitor.monitor_training_process.call_count, 2)

    @mock.patch("axlearn.ft.agent.StatusMonitor")
    @mock.patch("axlearn.ft.agent.flags")
    @mock.patch("subprocess.Popen")
    def test_max_restarts_exceeded(self, mock_popen, mock_flags, mock_monitor_cls):
        """Test that agent exits when max restarts exceeded."""
        from axlearn.ft.agent import run_ft_agent

        mock_flags.FLAGS.max_restarts = 0

        mock_monitor = mock_monitor_cls.return_value
        mock_monitor.monitor_training_process.return_value = 1

        mock_process = mock.MagicMock()
        mock_process.__enter__ = mock.MagicMock(return_value=mock_process)
        mock_process.__exit__ = mock.MagicMock(return_value=False)
        mock_popen.return_value = mock_process

        with self.assertRaises(SystemExit):
            run_ft_agent()

    @mock.patch("axlearn.ft.agent.StatusMonitor")
    @mock.patch("axlearn.ft.agent.flags")
    @mock.patch("subprocess.Popen")
    def test_popen_exception_triggers_restart(self, mock_popen, mock_flags, mock_monitor_cls):
        """Test that agent retries when Popen raises."""
        from axlearn.ft.agent import run_ft_agent

        mock_flags.FLAGS.max_restarts = 0

        mock_monitor = mock_monitor_cls.return_value
        mock_popen.side_effect = OSError("cannot start process")

        with self.assertRaises(SystemExit):
            run_ft_agent()

        mock_monitor.stop.assert_called_once()

    @mock.patch("axlearn.ft.agent.StatusMonitor")
    @mock.patch("axlearn.ft.agent.flags")
    @mock.patch("subprocess.Popen")
    def test_coordinated_restart_does_not_count(self, mock_popen, mock_flags, mock_monitor_cls):
        """Test that coordinated restarts don't count against max_restarts."""
        from axlearn.ft.agent import run_ft_agent

        mock_flags.FLAGS.max_restarts = 0  # No restarts allowed

        mock_monitor = mock_monitor_cls.return_value

        controller = TrainerProcessController()
        call_count = 0

        def side_effect(process):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                controller.termination_requested = True
                controller.termination_reason = "JAX re-init"
                return -9
            return 0

        mock_monitor.monitor_training_process.side_effect = side_effect

        mock_process = mock.MagicMock()
        mock_process.__enter__ = mock.MagicMock(return_value=mock_process)
        mock_process.__exit__ = mock.MagicMock(return_value=False)
        mock_popen.return_value = mock_process

        with mock.patch("axlearn.ft.agent.TrainerProcessController", return_value=controller):
            run_ft_agent()

        self.assertEqual(call_count, 2)

    @mock.patch("axlearn.ft.agent.StatusMonitor")
    @mock.patch("axlearn.ft.agent.flags")
    @mock.patch("subprocess.Popen")
    def test_pod_shutdown_exits_gracefully(self, mock_popen, mock_flags, mock_monitor_cls):
        """Test that pod shutdown signal causes graceful exit."""
        from axlearn.ft.agent import run_ft_agent

        mock_flags.FLAGS.max_restarts = 5

        mock_monitor = mock_monitor_cls.return_value
        controller = TrainerProcessController()

        def side_effect(process):
            controller.termination_requested = True
            controller.termination_reason = "Pod shutdown signal 15"
            return -15

        mock_monitor.monitor_training_process.side_effect = side_effect

        mock_process = mock.MagicMock()
        mock_process.__enter__ = mock.MagicMock(return_value=mock_process)
        mock_process.__exit__ = mock.MagicMock(return_value=False)
        mock_popen.return_value = mock_process

        with mock.patch("axlearn.ft.agent.TrainerProcessController", return_value=controller):
            run_ft_agent()

        # Should exit after first run without restarting.
        self.assertEqual(mock_monitor.monitor_training_process.call_count, 1)

    @mock.patch("axlearn.ft.agent.StatusMonitor")
    @mock.patch("axlearn.ft.agent.flags")
    @mock.patch("subprocess.Popen")
    def test_monitor_stop_called_on_success(self, mock_popen, mock_flags, mock_monitor_cls):
        """Test that monitor.stop() is always called in the finally block."""
        from axlearn.ft.agent import run_ft_agent

        mock_flags.FLAGS.max_restarts = 0

        mock_monitor = mock_monitor_cls.return_value
        mock_monitor.monitor_training_process.return_value = 0

        mock_process = mock.MagicMock()
        mock_process.__enter__ = mock.MagicMock(return_value=mock_process)
        mock_process.__exit__ = mock.MagicMock(return_value=False)
        mock_popen.return_value = mock_process

        run_ft_agent()
        mock_monitor.stop.assert_called_once()

    @mock.patch("axlearn.ft.agent.StatusMonitor")
    @mock.patch("axlearn.ft.agent.flags")
    @mock.patch("subprocess.Popen")
    def test_monitor_stop_called_on_failure(self, mock_popen, mock_flags, mock_monitor_cls):
        """Test that monitor.stop() is called even when training fails."""
        from axlearn.ft.agent import run_ft_agent

        mock_flags.FLAGS.max_restarts = 0

        mock_monitor = mock_monitor_cls.return_value
        mock_monitor.monitor_training_process.return_value = 1

        mock_process = mock.MagicMock()
        mock_process.__enter__ = mock.MagicMock(return_value=mock_process)
        mock_process.__exit__ = mock.MagicMock(return_value=False)
        mock_popen.return_value = mock_process

        with self.assertRaises(SystemExit):
            run_ft_agent()

        mock_monitor.stop.assert_called_once()


if __name__ == "__main__":
    absltest.main()
