# Copyright © 2023 Apple Inc.

"""Tests for manager.py."""

# pylint: disable=protected-access,unused-argument

from unittest import mock

from absl.testing import absltest, parameterized

from axlearn.ft.manager import Manager
from axlearn.ft.utils import TrainerProcessController


def _make_env(replica_id=0, worker_id=0):
    """Create environment variables for a specific worker identity."""
    return {
        "HOSTNAME": f"model-job-{replica_id}-{worker_id}.model-job",
        "MEGASCALE_SLICE_ID": str(replica_id),
        "TPU_WORKER_ID": str(worker_id),
        "TPU_WORKER_HOSTNAMES": f"model-job-{replica_id}-0.model-job",
        "NUM_TPU_SLICES": "2",
    }


class ManagerInitTest(parameterized.TestCase):
    """Tests for Manager initialization."""

    @mock.patch("axlearn.ft.manager.ManagerServer")
    @mock.patch("axlearn.ft.manager.ManagerClient")
    @mock.patch.dict("os.environ", _make_env(0, 0))
    def test_init_global_manager(self, mock_client_cls, mock_server_cls):
        manager = Manager()
        self.assertTrue(manager._identity.is_global_manager)
        self.assertEqual(manager.port, 8901)
        mock_client_cls.assert_called_once()
        mock_server_cls.assert_called_once()
        mock_server_cls.return_value.start_server.assert_called_once()

    @mock.patch("axlearn.ft.manager.ManagerServer")
    @mock.patch("axlearn.ft.manager.ManagerClient")
    @mock.patch.dict("os.environ", _make_env(1, 0))
    def test_init_replica_manager(self, mock_client_cls, mock_server_cls):
        manager = Manager()
        self.assertTrue(manager._identity.is_replica_manager)
        self.assertFalse(manager._identity.is_global_manager)

    @mock.patch("axlearn.ft.manager.ManagerServer")
    @mock.patch("axlearn.ft.manager.ManagerClient")
    @mock.patch.dict("os.environ", _make_env(0, 1))
    def test_init_regular_worker(self, mock_client_cls, mock_server_cls):
        manager = Manager()
        self.assertFalse(manager._identity.is_replica_manager)

    @mock.patch("axlearn.ft.manager.ManagerServer")
    @mock.patch("axlearn.ft.manager.ManagerClient")
    @mock.patch.dict("os.environ", _make_env(0, 0))
    def test_init_custom_port(self, mock_client_cls, mock_server_cls):
        manager = Manager(port=9999)
        self.assertEqual(manager.port, 9999)

    @mock.patch("axlearn.ft.manager.ManagerServer")
    @mock.patch("axlearn.ft.manager.ManagerClient")
    @mock.patch.dict("os.environ", _make_env(0, 0))
    def test_init_with_process_controller(self, mock_client_cls, mock_server_cls):
        controller = TrainerProcessController()
        manager = Manager(process_controller=controller)
        mock_server_cls.assert_called_once_with(port=manager.port, process_controller=controller)

    @mock.patch("axlearn.ft.manager.ManagerServer")
    @mock.patch("axlearn.ft.manager.ManagerClient")
    @mock.patch.dict("os.environ", _make_env(0, 0))
    def test_init_failure_cleans_up(self, mock_client_cls, mock_server_cls):
        mock_server_cls.side_effect = RuntimeError("server init failed")
        with self.assertRaises(RuntimeError):
            Manager()


class ReportStatusTest(absltest.TestCase):
    """Tests for Manager.report_status."""

    @mock.patch("axlearn.ft.manager.ManagerServer")
    @mock.patch("axlearn.ft.manager.ManagerClient")
    @mock.patch.dict("os.environ", _make_env(0, 0))
    def test_report_status_success(self, mock_client_cls, mock_server_cls):
        manager = Manager()
        manager._client.report_status.return_value = True
        manager.report_status(step=100, tensorcore_util=0.5)
        manager._client.report_status.assert_called_once()

    @mock.patch("axlearn.ft.manager.ManagerServer")
    @mock.patch("axlearn.ft.manager.ManagerClient")
    @mock.patch.dict("os.environ", _make_env(0, 0))
    def test_report_status_failure_raises(self, mock_client_cls, mock_server_cls):
        manager = Manager()
        manager._client.report_status.return_value = False
        with self.assertRaises(RuntimeError):
            manager.report_status(step=100)


class ReportReplicaStatusTest(absltest.TestCase):
    """Tests for Manager.report_replica_status."""

    @mock.patch("axlearn.ft.manager.ManagerServer")
    @mock.patch("axlearn.ft.manager.ManagerClient")
    @mock.patch.dict("os.environ", _make_env(0, 0))
    def test_report_replica_status_success(self, mock_client_cls, mock_server_cls):
        manager = Manager()
        mock_replica_status = mock.MagicMock()
        manager._server.get_replica_status.return_value = mock_replica_status
        manager._client.report_replica_status.return_value = True
        manager.report_replica_status()
        manager._client.report_replica_status.assert_called_once()

    @mock.patch("axlearn.ft.manager.ManagerServer")
    @mock.patch("axlearn.ft.manager.ManagerClient")
    @mock.patch.dict("os.environ", _make_env(0, 0))
    def test_report_replica_status_failure_raises(self, mock_client_cls, mock_server_cls):
        manager = Manager()
        mock_replica_status = mock.MagicMock()
        manager._server.get_replica_status.return_value = mock_replica_status
        manager._client.report_replica_status.return_value = False
        with self.assertRaises(RuntimeError):
            manager.report_replica_status()

    @mock.patch("axlearn.ft.manager.ManagerServer")
    @mock.patch("axlearn.ft.manager.ManagerClient")
    @mock.patch.dict("os.environ", _make_env(0, 1))
    def test_report_replica_status_wrong_role(self, mock_client_cls, mock_server_cls):
        manager = Manager()
        with self.assertRaises(RuntimeError):
            manager.report_replica_status()


class CheckRoleTest(parameterized.TestCase):
    """Tests for Manager._check_role."""

    @mock.patch("axlearn.ft.manager.ManagerServer")
    @mock.patch("axlearn.ft.manager.ManagerClient")
    @mock.patch.dict("os.environ", _make_env(0, 0))
    def test_global_manager_passes(self, mock_client_cls, mock_server_cls):
        manager = Manager()
        manager._check_role("global_manager", "test action")

    @mock.patch("axlearn.ft.manager.ManagerServer")
    @mock.patch("axlearn.ft.manager.ManagerClient")
    @mock.patch.dict("os.environ", _make_env(0, 1))
    def test_global_manager_fails(self, mock_client_cls, mock_server_cls):
        manager = Manager()
        with self.assertRaises(RuntimeError):
            manager._check_role("global_manager", "test action")

    @mock.patch("axlearn.ft.manager.ManagerServer")
    @mock.patch("axlearn.ft.manager.ManagerClient")
    @mock.patch.dict("os.environ", _make_env(0, 0))
    def test_replica_manager_passes(self, mock_client_cls, mock_server_cls):
        manager = Manager()
        manager._check_role("replica_manager", "test action")

    @mock.patch("axlearn.ft.manager.ManagerServer")
    @mock.patch("axlearn.ft.manager.ManagerClient")
    @mock.patch.dict("os.environ", _make_env(0, 1))
    def test_replica_manager_fails(self, mock_client_cls, mock_server_cls):
        manager = Manager()
        with self.assertRaises(RuntimeError):
            manager._check_role("replica_manager", "test action")


class GetReplicaStatusTest(absltest.TestCase):
    """Tests for Manager.get_replica_status."""

    @mock.patch("axlearn.ft.manager.ManagerServer")
    @mock.patch("axlearn.ft.manager.ManagerClient")
    @mock.patch.dict("os.environ", _make_env(0, 0))
    def test_get_replica_status(self, mock_client_cls, mock_server_cls):
        manager = Manager()
        mock_status = mock.MagicMock()
        manager._server.get_replica_status.return_value = mock_status
        result = manager.get_replica_status()
        self.assertIs(result, mock_status)

    @mock.patch("axlearn.ft.manager.ManagerServer")
    @mock.patch("axlearn.ft.manager.ManagerClient")
    @mock.patch.dict("os.environ", _make_env(0, 1))
    def test_get_replica_status_wrong_role(self, mock_client_cls, mock_server_cls):
        manager = Manager()
        with self.assertRaises(RuntimeError):
            manager.get_replica_status()


class GetGlobalStatusTest(absltest.TestCase):
    """Tests for Manager.get_global_status and get_detailed_global_status."""

    @mock.patch("axlearn.ft.manager.ManagerServer")
    @mock.patch("axlearn.ft.manager.ManagerClient")
    @mock.patch.dict("os.environ", _make_env(0, 0))
    def test_get_global_status(self, mock_client_cls, mock_server_cls):
        manager = Manager()
        mock_status = {"total_replicas": 2, "total_workers": 8}
        manager._server.get_global_status.return_value = mock_status
        result = manager.get_global_status()
        self.assertEqual(result, mock_status)

    @mock.patch("axlearn.ft.manager.ManagerServer")
    @mock.patch("axlearn.ft.manager.ManagerClient")
    @mock.patch.dict("os.environ", _make_env(0, 0))
    def test_get_detailed_global_status(self, mock_client_cls, mock_server_cls):
        manager = Manager()
        mock_status = {"total_replicas": 1, "replicas": {}}
        manager._server.get_detailed_global_status.return_value = mock_status
        result = manager.get_detailed_global_status()
        self.assertEqual(result, mock_status)

    @mock.patch("axlearn.ft.manager.ManagerServer")
    @mock.patch("axlearn.ft.manager.ManagerClient")
    @mock.patch.dict("os.environ", _make_env(1, 0))
    def test_get_global_status_wrong_role(self, mock_client_cls, mock_server_cls):
        manager = Manager()
        with self.assertRaises(RuntimeError):
            manager.get_global_status()

    @mock.patch("axlearn.ft.manager.ManagerServer")
    @mock.patch("axlearn.ft.manager.ManagerClient")
    @mock.patch.dict("os.environ", _make_env(1, 0))
    def test_get_detailed_global_status_wrong_role(self, mock_client_cls, mock_server_cls):
        manager = Manager()
        with self.assertRaises(RuntimeError):
            manager.get_detailed_global_status()


class SendRestartTest(absltest.TestCase):
    """Tests for Manager restart functionality."""

    @mock.patch("axlearn.ft.manager.ManagerServer")
    @mock.patch("axlearn.ft.manager.ManagerClient")
    @mock.patch.dict("os.environ", _make_env(0, 0))
    def test_send_restart_to_all_replicas(self, mock_client_cls, mock_server_cls):
        manager = Manager()
        manager._client.restart_replica.return_value = True
        results = manager.send_restart_to_all_replicas("hang detected")
        self.assertEqual(len(results), 2)  # NUM_TPU_SLICES=2
        self.assertTrue(all(results.values()))

    @mock.patch("axlearn.ft.manager.ManagerServer")
    @mock.patch("axlearn.ft.manager.ManagerClient")
    @mock.patch.dict("os.environ", _make_env(0, 0))
    def test_send_restart_partial_failure(self, mock_client_cls, mock_server_cls):
        manager = Manager()
        manager._client.restart_replica.side_effect = [True, False]
        results = manager.send_restart_to_all_replicas("hang detected")
        self.assertTrue(results[0])
        self.assertFalse(results[1])

    @mock.patch("axlearn.ft.manager.ManagerServer")
    @mock.patch("axlearn.ft.manager.ManagerClient")
    @mock.patch.dict("os.environ", _make_env(0, 1))
    def test_send_restart_wrong_role(self, mock_client_cls, mock_server_cls):
        manager = Manager()
        with self.assertRaises(RuntimeError):
            manager.send_restart_to_all_replicas("test")


class ReportPodShutdownTest(absltest.TestCase):
    """Tests for Manager.report_pod_shutdown."""

    @mock.patch("axlearn.ft.manager.ManagerServer")
    @mock.patch("axlearn.ft.manager.ManagerClient")
    @mock.patch.dict("os.environ", _make_env(0, 0))
    def test_report_pod_shutdown(self, mock_client_cls, mock_server_cls):
        manager = Manager()
        manager._client.report_pod_shutdown.return_value = True
        result = manager.report_pod_shutdown("termination")
        self.assertTrue(result)

    @mock.patch("axlearn.ft.manager.ManagerServer")
    @mock.patch("axlearn.ft.manager.ManagerClient")
    @mock.patch.dict("os.environ", _make_env(0, 0))
    def test_report_pod_shutdown_no_client(self, mock_client_cls, mock_server_cls):
        manager = Manager()
        manager._client = None
        with self.assertRaises(RuntimeError):
            manager.report_pod_shutdown("test")


class RestartLocalTrainingTest(absltest.TestCase):
    """Tests for Manager.restart_local_training."""

    @mock.patch("axlearn.ft.manager.ManagerServer")
    @mock.patch("axlearn.ft.manager.ManagerClient")
    @mock.patch.dict("os.environ", _make_env(0, 0))
    def test_restart_with_controller(self, mock_client_cls, mock_server_cls):
        controller = mock.MagicMock(spec=TrainerProcessController)
        controller.terminate_training.return_value = True
        manager = Manager()
        manager._server.process_controller = controller
        result = manager.restart_local_training("manual")
        self.assertTrue(result)
        controller.terminate_training.assert_called_once_with("manual")

    @mock.patch("axlearn.ft.manager.ManagerServer")
    @mock.patch("axlearn.ft.manager.ManagerClient")
    @mock.patch.dict("os.environ", _make_env(0, 0))
    def test_restart_no_controller(self, mock_client_cls, mock_server_cls):
        manager = Manager()
        manager._server.process_controller = None
        result = manager.restart_local_training("manual")
        self.assertFalse(result)

    @mock.patch("axlearn.ft.manager.ManagerServer")
    @mock.patch("axlearn.ft.manager.ManagerClient")
    @mock.patch.dict("os.environ", _make_env(0, 0))
    def test_restart_no_server(self, mock_client_cls, mock_server_cls):
        manager = Manager()
        manager._server = None
        result = manager.restart_local_training("manual")
        self.assertFalse(result)


class GetRestartStatusTest(absltest.TestCase):
    """Tests for Manager.get_restart_status."""

    @mock.patch("axlearn.ft.manager.ManagerServer")
    @mock.patch("axlearn.ft.manager.ManagerClient")
    @mock.patch.dict("os.environ", _make_env(0, 0))
    def test_get_restart_status_with_controller(self, mock_client_cls, mock_server_cls):
        controller = mock.MagicMock(spec=TrainerProcessController)
        controller.check_termination_requested.return_value = (True, "restart")
        manager = Manager()
        manager._server.process_controller = controller
        requested, reason = manager.get_restart_status()
        self.assertTrue(requested)
        self.assertEqual(reason, "restart")

    @mock.patch("axlearn.ft.manager.ManagerServer")
    @mock.patch("axlearn.ft.manager.ManagerClient")
    @mock.patch.dict("os.environ", _make_env(0, 0))
    def test_get_restart_status_no_controller(self, mock_client_cls, mock_server_cls):
        manager = Manager()
        manager._server.process_controller = None
        requested, reason = manager.get_restart_status()
        self.assertFalse(requested)
        self.assertEqual(reason, "")

    @mock.patch("axlearn.ft.manager.ManagerServer")
    @mock.patch("axlearn.ft.manager.ManagerClient")
    @mock.patch.dict("os.environ", _make_env(0, 0))
    def test_get_restart_status_no_server(self, mock_client_cls, mock_server_cls):
        manager = Manager()
        manager._server = None
        requested, reason = manager.get_restart_status()
        self.assertFalse(requested)
        self.assertEqual(reason, "")


class CleanupTest(absltest.TestCase):
    """Tests for Manager.cleanup."""

    @mock.patch("axlearn.ft.manager.ManagerServer")
    @mock.patch("axlearn.ft.manager.ManagerClient")
    @mock.patch.dict("os.environ", _make_env(0, 0))
    def test_cleanup(self, mock_client_cls, mock_server_cls):
        manager = Manager()
        manager.cleanup()
        manager._client.close.assert_called_once()
        manager._server.stop_server.assert_called_once()

    @mock.patch("axlearn.ft.manager.ManagerServer")
    @mock.patch("axlearn.ft.manager.ManagerClient")
    @mock.patch.dict("os.environ", _make_env(0, 0))
    def test_cleanup_no_client(self, mock_client_cls, mock_server_cls):
        manager = Manager()
        manager._client = None
        # Should not raise.
        manager.cleanup()

    @mock.patch("axlearn.ft.manager.ManagerServer")
    @mock.patch("axlearn.ft.manager.ManagerClient")
    @mock.patch.dict("os.environ", _make_env(0, 0))
    def test_cleanup_no_server(self, mock_client_cls, mock_server_cls):
        manager = Manager()
        manager._server = None
        # Should not raise.
        manager.cleanup()


if __name__ == "__main__":
    absltest.main()
