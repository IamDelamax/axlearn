# Copyright © 2023 Apple Inc.

"""Tests for monitor.py."""

# pylint: disable=protected-access,unused-argument

import io
import subprocess
import time
from unittest import mock

from absl.testing import absltest, parameterized

from axlearn.ft.monitor import StatusMonitor
from axlearn.ft.utils import TrainerProcessController, WorkerIdentity


def _make_env(replica_id=0, worker_id=0):
    """Create environment variables for a specific worker identity."""
    return {
        "HOSTNAME": f"model-job-{replica_id}-{worker_id}.model-job",
        "MEGASCALE_SLICE_ID": str(replica_id),
        "TPU_WORKER_ID": str(worker_id),
        "TPU_WORKER_HOSTNAMES": f"model-job-{replica_id}-0.model-job",
        "NUM_TPU_SLICES": "1",
    }


class StatusMonitorInitTest(absltest.TestCase):
    """Tests for StatusMonitor initialization."""

    @mock.patch("axlearn.ft.monitor.Manager")
    def test_default_init(self, mock_manager_cls):
        monitor = StatusMonitor()
        self.assertEqual(monitor.current_step, -1)
        self.assertTrue(monitor.hang_detection_enabled)
        self.assertEqual(monitor.hang_threshold_seconds, 600)
        self.assertEqual(monitor.current_tensorcore_util, -1.0)
        self.assertIsNone(monitor.trainer)

    @mock.patch("axlearn.ft.monitor.Manager")
    def test_custom_hang_threshold(self, mock_manager_cls):
        monitor = StatusMonitor(hang_threshold_in_seconds=300)
        self.assertEqual(monitor.hang_threshold_seconds, 300)

    @mock.patch("axlearn.ft.monitor.Manager")
    def test_init_with_trainer(self, mock_manager_cls):
        mock_trainer = mock.MagicMock()
        monitor = StatusMonitor(trainer=mock_trainer)
        self.assertIs(monitor.trainer, mock_trainer)

    @mock.patch("axlearn.ft.monitor.Manager")
    def test_init_with_process_controller(self, mock_manager_cls):
        controller = TrainerProcessController()
        StatusMonitor(process_controller=controller)
        mock_manager_cls.assert_called_once_with(process_controller=controller)


class ParseStepFromLogTest(parameterized.TestCase):
    """Tests for StatusMonitor.parse_step_from_log."""

    @mock.patch("axlearn.ft.monitor.Manager")
    def test_parse_step_success(self, mock_manager_cls):
        monitor = StatusMonitor()

        self.assertEqual(monitor.parse_step_from_log("Training step 100 completed"), 100)
        self.assertEqual(monitor.parse_step_from_log("step 0 loss=1.23"), 0)
        self.assertEqual(monitor.parse_step_from_log("step 9999"), 9999)

    @mock.patch("axlearn.ft.monitor.Manager")
    def test_parse_step_no_match(self, mock_manager_cls):
        monitor = StatusMonitor()

        self.assertIsNone(monitor.parse_step_from_log("No step info here"))
        self.assertIsNone(monitor.parse_step_from_log(""))
        self.assertIsNone(monitor.parse_step_from_log("training loss=0.5"))


class UpdateStepTest(absltest.TestCase):
    """Tests for StatusMonitor.update_step."""

    @mock.patch("axlearn.ft.monitor.Manager")
    def test_update_step_forward(self, mock_manager_cls):
        monitor = StatusMonitor()
        monitor.update_step(10)
        self.assertEqual(monitor.current_step, 10)

    @mock.patch("axlearn.ft.monitor.Manager")
    def test_update_step_no_backward(self, mock_manager_cls):
        monitor = StatusMonitor()
        monitor.update_step(10)
        monitor.update_step(5)
        self.assertEqual(monitor.current_step, 10)

    @mock.patch("axlearn.ft.monitor.Manager")
    def test_update_step_updates_time(self, mock_manager_cls):
        monitor = StatusMonitor()
        old_time = monitor.last_step_time
        time.sleep(0.01)
        monitor.update_step(1)
        self.assertGreater(monitor.last_step_time, old_time)

    @mock.patch("axlearn.ft.monitor.Manager")
    def test_update_step_from_callback(self, mock_manager_cls):
        monitor = StatusMonitor()
        monitor.update_step_from_callback(42)
        self.assertEqual(monitor.current_step, 42)


class GetTensorcoreUtilizationTest(absltest.TestCase):
    """Tests for StatusMonitor.get_tensorcore_utilization."""

    @mock.patch("axlearn.ft.monitor.Manager")
    def test_no_sdk(self, mock_manager_cls):
        monitor = StatusMonitor()
        with mock.patch("axlearn.ft.monitor.sdk", None):
            result = monitor.get_tensorcore_utilization()
            self.assertEqual(result, -1.0)

    @mock.patch("axlearn.ft.monitor.Manager")
    def test_sdk_available(self, mock_manager_cls):
        monitor = StatusMonitor()
        mock_sdk = mock.MagicMock()
        mock_metric = mock.MagicMock()
        mock_metric.data.return_value = [0.5, 0.6, 0.7]
        mock_sdk.monitoring.get_metric.return_value = mock_metric

        with mock.patch("axlearn.ft.monitor.sdk", mock_sdk):
            result = monitor.get_tensorcore_utilization()
            self.assertAlmostEqual(result, 0.6, places=1)

    @mock.patch("axlearn.ft.monitor.Manager")
    def test_sdk_empty_data(self, mock_manager_cls):
        monitor = StatusMonitor()
        mock_sdk = mock.MagicMock()
        mock_metric = mock.MagicMock()
        mock_metric.data.return_value = []
        mock_sdk.monitoring.get_metric.return_value = mock_metric

        with mock.patch("axlearn.ft.monitor.sdk", mock_sdk):
            result = monitor.get_tensorcore_utilization()
            self.assertEqual(result, -1.0)

    @mock.patch("axlearn.ft.monitor.Manager")
    def test_sdk_exception(self, mock_manager_cls):
        monitor = StatusMonitor()
        mock_sdk = mock.MagicMock()
        mock_sdk.monitoring.get_metric.side_effect = RuntimeError("fail")

        with mock.patch("axlearn.ft.monitor.sdk", mock_sdk):
            result = monitor.get_tensorcore_utilization()
            self.assertEqual(result, -1.0)


class IsManagerTest(absltest.TestCase):
    """Tests for is_global_manager and is_replica_manager properties."""

    @mock.patch("axlearn.ft.monitor.Manager")
    def test_is_global_manager(self, mock_manager_cls):
        monitor = StatusMonitor()
        identity = WorkerIdentity(hostname="h", replica_id=0, worker_id=0)
        monitor.manager._identity = identity
        self.assertTrue(monitor.is_global_manager)
        self.assertTrue(monitor.is_replica_manager)

    @mock.patch("axlearn.ft.monitor.Manager")
    def test_is_replica_manager_not_global(self, mock_manager_cls):
        monitor = StatusMonitor()
        identity = WorkerIdentity(hostname="h", replica_id=1, worker_id=0)
        monitor.manager._identity = identity
        self.assertTrue(monitor.is_replica_manager)
        self.assertFalse(monitor.is_global_manager)

    @mock.patch("axlearn.ft.monitor.Manager")
    def test_is_regular_worker(self, mock_manager_cls):
        monitor = StatusMonitor()
        identity = WorkerIdentity(hostname="h", replica_id=0, worker_id=1)
        monitor.manager._identity = identity
        self.assertFalse(monitor.is_replica_manager)
        self.assertFalse(monitor.is_global_manager)


class DetectGlobalTrainingHangTest(absltest.TestCase):
    """Tests for StatusMonitor.detect_global_training_hang."""

    @mock.patch("axlearn.ft.monitor.Manager")
    def test_not_global_manager(self, mock_manager_cls):
        monitor = StatusMonitor()
        identity = WorkerIdentity(hostname="h", replica_id=0, worker_id=1)
        monitor.manager._identity = identity
        self.assertFalse(monitor.detect_global_training_hang())

    @mock.patch("axlearn.ft.monitor.Manager")
    def test_no_replicas(self, mock_manager_cls):
        monitor = StatusMonitor()
        identity = WorkerIdentity(hostname="h", replica_id=0, worker_id=0)
        monitor.manager._identity = identity
        monitor.manager.get_detailed_global_status.return_value = {"replicas": {}}
        self.assertFalse(monitor.detect_global_training_hang())

    @mock.patch("axlearn.ft.monitor.Manager")
    def test_hang_detected(self, mock_manager_cls):
        monitor = StatusMonitor(hang_threshold_in_seconds=60)
        identity = WorkerIdentity(hostname="h", replica_id=0, worker_id=0)
        monitor.manager._identity = identity

        old_time = time.time() - 120  # 2 minutes ago
        monitor.manager.get_detailed_global_status.return_value = {
            "replicas": {
                0: {
                    "workers": [
                        {"last_update": old_time, "worker_identity": {"hostname": "w0"}},
                    ]
                }
            }
        }
        self.assertTrue(monitor.detect_global_training_hang())

    @mock.patch("axlearn.ft.monitor.Manager")
    def test_no_hang(self, mock_manager_cls):
        monitor = StatusMonitor(hang_threshold_in_seconds=600)
        identity = WorkerIdentity(hostname="h", replica_id=0, worker_id=0)
        monitor.manager._identity = identity

        monitor.manager.get_detailed_global_status.return_value = {
            "replicas": {
                0: {
                    "workers": [
                        {"last_update": time.time(), "worker_identity": {"hostname": "w0"}},
                    ]
                }
            }
        }
        self.assertFalse(monitor.detect_global_training_hang())

    @mock.patch("axlearn.ft.monitor.Manager")
    def test_exception_during_detection(self, mock_manager_cls):
        monitor = StatusMonitor()
        identity = WorkerIdentity(hostname="h", replica_id=0, worker_id=0)
        monitor.manager._identity = identity
        monitor.manager.get_detailed_global_status.side_effect = RuntimeError("fail")
        self.assertFalse(monitor.detect_global_training_hang())


class CountHangingReplicasTest(parameterized.TestCase):
    """Tests for StatusMonitor._count_hanging_replicas."""

    @mock.patch("axlearn.ft.monitor.Manager")
    def test_no_hanging_replicas(self, mock_manager_cls):
        monitor = StatusMonitor(hang_threshold_in_seconds=600)
        replicas = {
            0: {"workers": [{"last_update": time.time()}]},
            1: {"workers": [{"last_update": time.time()}]},
        }
        self.assertEqual(monitor._count_hanging_replicas(replicas), 0)

    @mock.patch("axlearn.ft.monitor.Manager")
    def test_one_hanging_replica(self, mock_manager_cls):
        monitor = StatusMonitor(hang_threshold_in_seconds=60)
        old_time = time.time() - 120
        replicas = {
            0: {"workers": [{"last_update": time.time()}]},
            1: {"workers": [{"last_update": old_time}]},
        }
        self.assertEqual(monitor._count_hanging_replicas(replicas), 1)

    @mock.patch("axlearn.ft.monitor.Manager")
    def test_empty_workers(self, mock_manager_cls):
        monitor = StatusMonitor(hang_threshold_in_seconds=60)
        replicas = {0: {"workers": []}}
        self.assertEqual(monitor._count_hanging_replicas(replicas), 0)


class TriggerGlobalRestartTest(absltest.TestCase):
    """Tests for StatusMonitor.trigger_global_restart."""

    @mock.patch("axlearn.ft.monitor.Manager")
    def test_not_global_manager(self, mock_manager_cls):
        monitor = StatusMonitor()
        identity = WorkerIdentity(hostname="h", replica_id=0, worker_id=1)
        monitor.manager._identity = identity
        self.assertFalse(monitor.trigger_global_restart("test"))

    @mock.patch("axlearn.ft.monitor.Manager")
    def test_global_restart_success(self, mock_manager_cls):
        monitor = StatusMonitor()
        identity = WorkerIdentity(hostname="h", replica_id=0, worker_id=0)
        monitor.manager._identity = identity
        monitor.manager.send_restart_to_all_replicas.return_value = {0: True, 1: True}
        self.assertTrue(monitor.trigger_global_restart("hang detected"))

    @mock.patch("axlearn.ft.monitor.Manager")
    def test_global_restart_no_acknowledgments(self, mock_manager_cls):
        monitor = StatusMonitor()
        identity = WorkerIdentity(hostname="h", replica_id=0, worker_id=0)
        monitor.manager._identity = identity
        monitor.manager.send_restart_to_all_replicas.return_value = {0: False, 1: False}
        self.assertFalse(monitor.trigger_global_restart("hang detected"))

    @mock.patch("axlearn.ft.monitor.Manager")
    def test_global_restart_exception(self, mock_manager_cls):
        monitor = StatusMonitor()
        identity = WorkerIdentity(hostname="h", replica_id=0, worker_id=0)
        monitor.manager._identity = identity
        monitor.manager.send_restart_to_all_replicas.side_effect = RuntimeError("fail")
        self.assertFalse(monitor.trigger_global_restart("hang detected"))


class StartStopTest(absltest.TestCase):
    """Tests for StatusMonitor start and stop."""

    @mock.patch("axlearn.ft.monitor.Manager")
    def test_start_creates_thread(self, mock_manager_cls):
        monitor = StatusMonitor()
        monitor.stop_event.set()  # Prevent actual loop from running.
        monitor.start()
        self.assertTrue(hasattr(monitor, "monitor_thread"))
        self.assertTrue(monitor.monitor_thread.daemon)
        monitor.monitor_thread.join(timeout=2)

    @mock.patch("axlearn.ft.monitor.Manager")
    def test_stop(self, mock_manager_cls):
        monitor = StatusMonitor()
        monitor.stop_event.set()
        monitor.start()
        monitor.stop()
        self.assertTrue(monitor.stop_event.is_set())
        monitor.manager.cleanup.assert_called_once()


class GetRestartStatusTest(absltest.TestCase):
    """Tests for StatusMonitor.get_restart_status."""

    @mock.patch("axlearn.ft.monitor.Manager")
    def test_get_restart_status(self, mock_manager_cls):
        monitor = StatusMonitor()
        monitor.manager.get_restart_status.return_value = (True, "test reason")
        requested, reason = monitor.get_restart_status()
        self.assertTrue(requested)
        self.assertEqual(reason, "test reason")

    @mock.patch("axlearn.ft.monitor.Manager")
    def test_get_restart_status_not_requested(self, mock_manager_cls):
        monitor = StatusMonitor()
        monitor.manager.get_restart_status.return_value = (False, "")
        requested, reason = monitor.get_restart_status()
        self.assertFalse(requested)
        self.assertEqual(reason, "")


class MonitorTrainingProcessTest(absltest.TestCase):
    """Tests for StatusMonitor.monitor_training_process."""

    @mock.patch("axlearn.ft.monitor.Manager")
    def test_monitor_process_success(self, mock_manager_cls):
        monitor = StatusMonitor()
        monitor.manager.get_restart_status.return_value = (False, "")

        mock_process = mock.MagicMock(spec=subprocess.Popen)
        mock_process.stdout = io.StringIO("step 1\nstep 2\nstep 3\n")
        mock_process.wait.return_value = 0

        returncode = monitor.monitor_training_process(mock_process)
        self.assertEqual(returncode, 0)
        self.assertEqual(monitor.current_step, 3)

    @mock.patch("axlearn.ft.monitor.Manager")
    def test_monitor_process_no_stdout(self, mock_manager_cls):
        monitor = StatusMonitor()

        mock_process = mock.MagicMock(spec=subprocess.Popen)
        mock_process.stdout = None
        mock_process.wait.return_value = 0

        returncode = monitor.monitor_training_process(mock_process)
        self.assertEqual(returncode, 0)

    @mock.patch("axlearn.ft.monitor.Manager")
    def test_monitor_process_termination_requested(self, mock_manager_cls):
        monitor = StatusMonitor()
        # First call no termination, second call terminated.
        monitor.manager.get_restart_status.side_effect = [
            (False, ""),
            (True, "restart"),
        ]

        mock_process = mock.MagicMock(spec=subprocess.Popen)
        mock_process.stdout = io.StringIO("step 1\nstep 2\n")
        mock_process.wait.return_value = -9

        returncode = monitor.monitor_training_process(mock_process)
        self.assertEqual(returncode, -9)

    @mock.patch("axlearn.ft.monitor.Manager")
    def test_monitor_process_exception(self, mock_manager_cls):
        monitor = StatusMonitor()

        mock_process = mock.MagicMock(spec=subprocess.Popen)
        mock_process.stdout = mock.MagicMock()
        mock_process.stdout.__iter__ = mock.MagicMock(side_effect=RuntimeError("read error"))

        returncode = monitor.monitor_training_process(mock_process)
        self.assertEqual(returncode, 1)


class UpdateCurrentStepTest(absltest.TestCase):
    """Tests for StatusMonitor._update_current_step."""

    @mock.patch("axlearn.ft.monitor.Manager")
    def test_update_from_trainer(self, mock_manager_cls):
        mock_trainer = mock.MagicMock()
        mock_trainer.step = 42
        monitor = StatusMonitor(trainer=mock_trainer)
        monitor._update_current_step()
        self.assertEqual(monitor.current_step, 42)

    @mock.patch("axlearn.ft.monitor.Manager")
    def test_update_no_trainer(self, mock_manager_cls):
        monitor = StatusMonitor()
        monitor._update_current_step()
        self.assertEqual(monitor.current_step, -1)


class ReportWorkerStatusTest(absltest.TestCase):
    """Tests for StatusMonitor._report_worker_status."""

    @mock.patch("axlearn.ft.monitor.Manager")
    def test_report_with_positive_tc_util(self, mock_manager_cls):
        monitor = StatusMonitor()
        monitor.current_step = 10
        mock_get_tc = mock.patch.object(monitor, "get_tensorcore_utilization", return_value=85.0)
        with mock_get_tc:
            monitor._report_worker_status()
        monitor.manager.report_status.assert_called_once_with(step=10, tensorcore_util=85.0)
        self.assertEqual(monitor.current_tensorcore_util, 85.0)

    @mock.patch("axlearn.ft.monitor.Manager")
    def test_report_with_negative_tc_util(self, mock_manager_cls):
        monitor = StatusMonitor()
        monitor.current_step = 5
        mock_get_tc = mock.patch.object(monitor, "get_tensorcore_utilization", return_value=-1.0)
        with mock_get_tc:
            monitor._report_worker_status()
        monitor.manager.report_status.assert_called_once_with(step=5, tensorcore_util=-1.0)


class ReportReplicaStatusTest(absltest.TestCase):
    """Tests for StatusMonitor._report_replica_status."""

    @mock.patch("axlearn.ft.monitor.Manager")
    def test_report_replica_status_success(self, mock_manager_cls):
        monitor = StatusMonitor()
        monitor._report_replica_status()
        monitor.manager.report_replica_status.assert_called_once()

    @mock.patch("axlearn.ft.monitor.Manager")
    def test_report_replica_status_exception(self, mock_manager_cls):
        monitor = StatusMonitor()
        monitor.manager.report_replica_status.side_effect = RuntimeError("fail")
        # Should not raise — exception is caught and logged.
        monitor._report_replica_status()


class HandleGlobalManagerTasksTest(absltest.TestCase):
    """Tests for StatusMonitor._handle_global_manager_tasks."""

    @mock.patch("axlearn.ft.monitor.Manager")
    def test_handle_tasks_no_hang_detection(self, mock_manager_cls):
        monitor = StatusMonitor()
        monitor.hang_detection_enabled = False
        mock_log = mock.patch.object(monitor, "_log_global_status")
        mock_check = mock.patch.object(monitor, "_check_and_handle_hangs")
        with mock_log as ml, mock_check as mc:
            monitor._handle_global_manager_tasks()
            ml.assert_called_once()
            mc.assert_not_called()

    @mock.patch("axlearn.ft.monitor.Manager")
    def test_handle_tasks_with_hang_detection(self, mock_manager_cls):
        monitor = StatusMonitor()
        monitor.hang_detection_enabled = True
        mock_log = mock.patch.object(monitor, "_log_global_status")
        mock_check = mock.patch.object(monitor, "_check_and_handle_hangs")
        with mock_log as ml, mock_check as mc:
            monitor._handle_global_manager_tasks()
            ml.assert_called_once()
            mc.assert_called_once()

    @mock.patch("axlearn.ft.monitor.Manager")
    def test_handle_tasks_exception(self, mock_manager_cls):
        monitor = StatusMonitor()
        mock_log = mock.patch.object(
            monitor, "_log_global_status", side_effect=RuntimeError("fail")
        )
        with mock_log:
            # Should not raise — exception is caught and logged.
            monitor._handle_global_manager_tasks()


class LogReplicaDetailsTest(absltest.TestCase):
    """Tests for StatusMonitor._log_replica_details."""

    @mock.patch("axlearn.ft.monitor.Manager")
    def test_log_with_workers_and_tc_util(self, mock_manager_cls):
        monitor = StatusMonitor()
        replica_info = {
            "workers": [
                {
                    "worker_identity": {"hostname": "w0", "worker_id": 0},
                    "training_step": 10,
                    "tensorcore_util": 90.0,
                },
                {
                    "worker_identity": {"hostname": "w1", "worker_id": 1},
                    "training_step": 10,
                    "tensorcore_util": 80.0,
                },
            ]
        }
        # Should not raise.
        monitor._log_replica_details(0, replica_info)

    @mock.patch("axlearn.ft.monitor.Manager")
    def test_log_with_workers_no_tc_util(self, mock_manager_cls):
        monitor = StatusMonitor()
        replica_info = {
            "workers": [
                {
                    "worker_identity": {"hostname": "w0", "worker_id": 0},
                    "training_step": 5,
                    "tensorcore_util": -1.0,
                },
            ]
        }
        monitor._log_replica_details(0, replica_info)

    @mock.patch("axlearn.ft.monitor.Manager")
    def test_log_no_workers(self, mock_manager_cls):
        monitor = StatusMonitor()
        monitor._log_replica_details(0, {"workers": []})

    @mock.patch("axlearn.ft.monitor.Manager")
    def test_log_missing_workers_key(self, mock_manager_cls):
        monitor = StatusMonitor()
        monitor._log_replica_details(0, {})


class LogGlobalStatusTest(absltest.TestCase):
    """Tests for StatusMonitor._log_global_status."""

    @mock.patch("axlearn.ft.monitor.Manager")
    def test_log_global_status(self, mock_manager_cls):
        monitor = StatusMonitor()
        monitor.manager.get_global_status.return_value = {
            "total_replicas": 2,
            "total_reported_workers": 4,
            "total_workers": 4,
        }
        monitor.manager.get_detailed_global_status.return_value = {
            "replicas": {
                0: {"workers": []},
                1: {"workers": []},
            }
        }
        # Should not raise.
        monitor._log_global_status()


class CheckAndHandleHangsTest(absltest.TestCase):
    """Tests for StatusMonitor._check_and_handle_hangs."""

    @mock.patch("axlearn.ft.monitor.Manager")
    def test_check_hangs_too_soon(self, mock_manager_cls):
        monitor = StatusMonitor()
        monitor.last_hang_check = time.time()  # Just checked.
        mock_detect = mock.patch.object(monitor, "detect_global_training_hang")
        with mock_detect as md:
            monitor._check_and_handle_hangs()
            md.assert_not_called()

    @mock.patch("axlearn.ft.monitor.Manager")
    def test_check_hangs_no_hang(self, mock_manager_cls):
        monitor = StatusMonitor()
        monitor.last_hang_check = time.time() - 120  # Over 60s ago.
        mock_detect = mock.patch.object(monitor, "detect_global_training_hang", return_value=False)
        with mock_detect as md:
            monitor._check_and_handle_hangs()
            md.assert_called_once()

    @mock.patch("axlearn.ft.monitor.Manager")
    def test_check_hangs_hang_detected_restart_success(self, mock_manager_cls):
        monitor = StatusMonitor()
        monitor.last_hang_check = time.time() - 120
        mock_detect = mock.patch.object(monitor, "detect_global_training_hang", return_value=True)
        mock_restart = mock.patch.object(monitor, "trigger_global_restart", return_value=True)
        with mock_detect, mock_restart as mr:
            monitor._check_and_handle_hangs()
            mr.assert_called_once()

    @mock.patch("axlearn.ft.monitor.Manager")
    def test_check_hangs_hang_detected_restart_failure(self, mock_manager_cls):
        monitor = StatusMonitor()
        monitor.last_hang_check = time.time() - 120
        mock_detect = mock.patch.object(monitor, "detect_global_training_hang", return_value=True)
        mock_restart = mock.patch.object(monitor, "trigger_global_restart", return_value=False)
        with mock_detect, mock_restart as mr:
            monitor._check_and_handle_hangs()
            mr.assert_called_once()


class MonitorLoopTest(absltest.TestCase):
    """Tests for StatusMonitor.monitor_loop."""

    @mock.patch("axlearn.ft.monitor.Manager")
    def test_monitor_loop_one_iteration(self, mock_manager_cls):
        monitor = StatusMonitor()

        call_count = 0

        def side_effect(timeout):
            nonlocal call_count
            call_count += 1
            if call_count >= 2:
                return True  # Stop after one iteration.
            return False

        monitor.stop_event = mock.MagicMock()
        monitor.stop_event.wait.side_effect = side_effect

        mock_update = mock.patch.object(monitor, "_update_current_step")
        mock_report = mock.patch.object(monitor, "_report_worker_status")
        with mock_update as mu, mock_report as mr:
            monitor.monitor_loop()
            mu.assert_called_once()
            mr.assert_called_once()

    @mock.patch("axlearn.ft.monitor.Manager")
    def test_monitor_loop_exception_continues(self, mock_manager_cls):
        monitor = StatusMonitor()

        call_count = 0

        def side_effect(timeout):
            nonlocal call_count
            call_count += 1
            if call_count >= 2:
                return True
            return False

        monitor.stop_event = mock.MagicMock()
        monitor.stop_event.wait.side_effect = side_effect

        mock_update = mock.patch.object(
            monitor, "_update_current_step", side_effect=RuntimeError("fail")
        )
        with mock_update:
            # Should not raise — exception is caught in the loop.
            monitor.monitor_loop()


if __name__ == "__main__":
    absltest.main()
