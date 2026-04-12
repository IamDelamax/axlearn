# Copyright © 2023 Apple Inc.

"""Tests for manager_client.py."""

# pylint: disable=protected-access

from unittest import mock

from absl.testing import absltest, parameterized

from axlearn.ft import manager_pb2
from axlearn.ft.manager_client import ManagerClient
from axlearn.ft.utils import DEFAULT_MANAGER_PORT


def _make_mock_stub():
    """Create a mock gRPC stub with standard responses."""
    stub = mock.MagicMock()

    status_response = manager_pb2.StatusUpdateResponse()
    status_response.acknowledged = True
    stub.ReportStatus.return_value = status_response

    replica_response = manager_pb2.ReplicaStatusResponse()
    replica_response.acknowledged = True
    stub.ReportReplicaStatus.return_value = replica_response

    restart_replica_response = manager_pb2.RestartReplicaResponse()
    restart_replica_response.acknowledged = True
    restart_replica_response.message = "ok"
    stub.RestartReplicaTraining.return_value = restart_replica_response

    restart_response = manager_pb2.RestartResponse()
    restart_response.acknowledged = True
    restart_response.message = "ok"
    stub.RestartTraining.return_value = restart_response

    shutdown_response = manager_pb2.PodShutdownResponse()
    shutdown_response.acknowledged = True
    shutdown_response.message = "ok"
    stub.ReportPodShutdown.return_value = shutdown_response

    return stub


class ManagerClientInitTest(absltest.TestCase):
    """Tests for ManagerClient initialization."""

    def test_default_init(self):
        client = ManagerClient()
        self.assertEqual(client.timeout, 10.0)
        self.assertEqual(client.port, DEFAULT_MANAGER_PORT)

    def test_custom_init(self):
        client = ManagerClient(timeout=30.0, port=9999)
        self.assertEqual(client.timeout, 30.0)
        self.assertEqual(client.port, 9999)

    def test_context_manager(self):
        with ManagerClient() as client:
            self.assertIsInstance(client, ManagerClient)


class ReportStatusTest(parameterized.TestCase):
    """Tests for ManagerClient.report_status."""

    def _create_client_with_mock_stub(self):
        client = ManagerClient(timeout=5.0)
        mock_stub = _make_mock_stub()
        client._create_stub = mock.MagicMock(return_value=mock_stub)
        return client, mock_stub

    @mock.patch.dict(
        "os.environ",
        {"HOSTNAME": "test-host", "MEGASCALE_SLICE_ID": "0", "TPU_WORKER_ID": "0"},
    )
    def test_report_status_success(self):
        client, mock_stub = self._create_client_with_mock_stub()

        worker_status = manager_pb2.WorkerStatus(training_step=100)
        result = client.report_status("target-host", worker_status)
        self.assertTrue(result)
        mock_stub.ReportStatus.assert_called_once()

    @mock.patch.dict(
        "os.environ",
        {"HOSTNAME": "test-host", "MEGASCALE_SLICE_ID": "0", "TPU_WORKER_ID": "0"},
    )
    def test_report_status_custom_port(self):
        client, _ = self._create_client_with_mock_stub()

        worker_status = manager_pb2.WorkerStatus(training_step=50)
        result = client.report_status("target-host", worker_status, port=9000)
        self.assertTrue(result)
        client._create_stub.assert_called_with("target-host", 9000)

    @mock.patch.dict(
        "os.environ",
        {"HOSTNAME": "test-host", "MEGASCALE_SLICE_ID": "0", "TPU_WORKER_ID": "0"},
    )
    def test_report_status_failure(self):
        client = ManagerClient(timeout=5.0)
        mock_stub = _make_mock_stub()
        mock_stub.ReportStatus.side_effect = Exception("connection failed")
        client._create_stub = mock.MagicMock(return_value=mock_stub)

        worker_status = manager_pb2.WorkerStatus(training_step=100)
        result = client.report_status("target-host", worker_status)
        self.assertFalse(result)

    @mock.patch.dict(
        "os.environ",
        {"HOSTNAME": "test-host", "MEGASCALE_SLICE_ID": "0", "TPU_WORKER_ID": "0"},
    )
    def test_report_status_not_acknowledged(self):
        client = ManagerClient(timeout=5.0)
        mock_stub = _make_mock_stub()
        response = manager_pb2.StatusUpdateResponse()
        response.acknowledged = False
        mock_stub.ReportStatus.return_value = response
        client._create_stub = mock.MagicMock(return_value=mock_stub)

        worker_status = manager_pb2.WorkerStatus(training_step=100)
        result = client.report_status("target-host", worker_status)
        self.assertFalse(result)


class ReportReplicaStatusTest(parameterized.TestCase):
    """Tests for ManagerClient.report_replica_status."""

    @mock.patch.dict(
        "os.environ",
        {"HOSTNAME": "test-host", "MEGASCALE_SLICE_ID": "0", "TPU_WORKER_ID": "0"},
    )
    def test_report_replica_status_success(self):
        client = ManagerClient(timeout=5.0)
        mock_stub = _make_mock_stub()
        client._create_stub = mock.MagicMock(return_value=mock_stub)

        replica_status = manager_pb2.ReplicaStatus(total_workers=4, reported_workers=4)
        result = client.report_replica_status("global-host", 0, replica_status)
        self.assertTrue(result)
        mock_stub.ReportReplicaStatus.assert_called_once()

    @mock.patch.dict(
        "os.environ",
        {"HOSTNAME": "test-host", "MEGASCALE_SLICE_ID": "0", "TPU_WORKER_ID": "0"},
    )
    def test_report_replica_status_failure(self):
        client = ManagerClient(timeout=5.0)
        mock_stub = _make_mock_stub()
        mock_stub.ReportReplicaStatus.side_effect = Exception("rpc error")
        client._create_stub = mock.MagicMock(return_value=mock_stub)

        replica_status = manager_pb2.ReplicaStatus(total_workers=4, reported_workers=4)
        result = client.report_replica_status("global-host", 0, replica_status)
        self.assertFalse(result)


class RestartReplicaTest(parameterized.TestCase):
    """Tests for ManagerClient.restart_replica."""

    @mock.patch.dict(
        "os.environ",
        {"HOSTNAME": "test-host", "MEGASCALE_SLICE_ID": "0", "TPU_WORKER_ID": "0"},
    )
    def test_restart_replica_success(self):
        client = ManagerClient(timeout=5.0)
        mock_stub = _make_mock_stub()
        client._create_stub = mock.MagicMock(return_value=mock_stub)

        result = client.restart_replica("replica-host", 1, "hang detected")
        self.assertTrue(result)
        mock_stub.RestartReplicaTraining.assert_called_once()

    @mock.patch.dict(
        "os.environ",
        {"HOSTNAME": "test-host", "MEGASCALE_SLICE_ID": "0", "TPU_WORKER_ID": "0"},
    )
    def test_restart_replica_failure(self):
        client = ManagerClient(timeout=5.0)
        mock_stub = _make_mock_stub()
        mock_stub.RestartReplicaTraining.side_effect = Exception("rpc error")
        client._create_stub = mock.MagicMock(return_value=mock_stub)

        result = client.restart_replica("replica-host", 1, "hang detected")
        self.assertFalse(result)


class RestartWorkerTest(parameterized.TestCase):
    """Tests for ManagerClient.restart_worker."""

    @mock.patch.dict(
        "os.environ",
        {"HOSTNAME": "test-host", "MEGASCALE_SLICE_ID": "0", "TPU_WORKER_ID": "0"},
    )
    def test_restart_worker_success(self):
        client = ManagerClient(timeout=5.0)
        mock_stub = _make_mock_stub()
        client._create_stub = mock.MagicMock(return_value=mock_stub)

        result = client.restart_worker("worker-host", 0, "restart needed", 1)
        self.assertTrue(result)
        mock_stub.RestartTraining.assert_called_once()

    @mock.patch.dict(
        "os.environ",
        {"HOSTNAME": "test-host", "MEGASCALE_SLICE_ID": "0", "TPU_WORKER_ID": "0"},
    )
    def test_restart_worker_failure(self):
        client = ManagerClient(timeout=5.0)
        mock_stub = _make_mock_stub()
        mock_stub.RestartTraining.side_effect = Exception("rpc error")
        client._create_stub = mock.MagicMock(return_value=mock_stub)

        result = client.restart_worker("worker-host", 0, "restart needed", 1)
        self.assertFalse(result)


class ReportPodShutdownTest(parameterized.TestCase):
    """Tests for ManagerClient.report_pod_shutdown."""

    @mock.patch.dict(
        "os.environ",
        {
            "HOSTNAME": "test-host",
            "MEGASCALE_SLICE_ID": "0",
            "TPU_WORKER_ID": "0",
            "TPU_WORKER_HOSTNAMES": "mymodel-job-0-0.mymodel-job",
        },
    )
    def test_report_pod_shutdown_success(self):
        client = ManagerClient(timeout=5.0)
        mock_stub = _make_mock_stub()
        client._create_stub = mock.MagicMock(return_value=mock_stub)

        result = client.report_pod_shutdown("Pod termination")
        self.assertTrue(result)
        mock_stub.ReportPodShutdown.assert_called_once()

    @mock.patch.dict(
        "os.environ",
        {
            "HOSTNAME": "test-host",
            "MEGASCALE_SLICE_ID": "0",
            "TPU_WORKER_ID": "0",
            "TPU_WORKER_HOSTNAMES": "mymodel-job-0-0.mymodel-job",
        },
    )
    def test_report_pod_shutdown_failure(self):
        client = ManagerClient(timeout=5.0)
        mock_stub = _make_mock_stub()
        mock_stub.ReportPodShutdown.side_effect = Exception("rpc error")
        client._create_stub = mock.MagicMock(return_value=mock_stub)

        result = client.report_pod_shutdown("Pod termination")
        self.assertFalse(result)


if __name__ == "__main__":
    absltest.main()
