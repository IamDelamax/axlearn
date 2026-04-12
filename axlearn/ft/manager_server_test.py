# Copyright © 2023 Apple Inc.

"""Tests for manager_server.py."""

# pylint: disable=protected-access

import time
from unittest import mock

import grpc
from absl.testing import absltest, parameterized

from axlearn.ft import manager_pb2
from axlearn.ft.manager_server import ManagerServer
from axlearn.ft.utils import (
    TrainerProcessController,
    WorkerIdentity,
    WorkerStatusRecord,
    create_current_timestamp,
)


def _make_env(replica_id=0, worker_id=0):
    """Create environment variables for a specific worker identity."""
    return {
        "HOSTNAME": f"model-job-{replica_id}-{worker_id}.model-job",
        "MEGASCALE_SLICE_ID": str(replica_id),
        "TPU_WORKER_ID": str(worker_id),
        "TPU_WORKER_HOSTNAMES": f"model-job-{replica_id}-0.model-job",
    }


class ManagerServerInitTest(parameterized.TestCase):
    """Tests for ManagerServer initialization."""

    @mock.patch.dict("os.environ", _make_env(0, 0))
    def test_init_global_manager(self):
        server = ManagerServer(port=9999)
        self.assertEqual(server.port, 9999)
        self.assertTrue(server._worker_identity.is_global_manager)
        self.assertTrue(server._worker_identity.is_replica_manager)
        self.assertIsNotNone(server._status_registry)
        self.assertIsNotNone(server._replica_registry)

    @mock.patch.dict("os.environ", _make_env(1, 0))
    def test_init_replica_manager(self):
        server = ManagerServer()
        self.assertTrue(server._worker_identity.is_replica_manager)
        self.assertFalse(server._worker_identity.is_global_manager)
        self.assertIsNotNone(server._status_registry)

    @mock.patch.dict("os.environ", _make_env(0, 1))
    def test_init_regular_worker(self):
        server = ManagerServer()
        self.assertFalse(server._worker_identity.is_replica_manager)
        self.assertFalse(server._worker_identity.is_global_manager)

    @mock.patch.dict("os.environ", _make_env(0, 0))
    def test_init_with_process_controller(self):
        controller = TrainerProcessController()
        server = ManagerServer(process_controller=controller)
        self.assertIs(server.process_controller, controller)


class HandleWorkerStatusTest(absltest.TestCase):
    """Tests for ManagerServer._handle_worker_status."""

    @mock.patch.dict("os.environ", _make_env(0, 0))
    def test_handle_worker_status(self):
        server = ManagerServer()
        request = manager_pb2.StatusUpdate()
        request.worker_identity.hostname = "worker-0"
        request.worker_identity.replica_id = 0
        request.worker_identity.worker_id = 1
        request.worker_status.training_step = 100
        request.worker_status.tensorcore_util = 0.5
        request.timestamp.CopyFrom(create_current_timestamp())

        context = mock.MagicMock()
        response = server._handle_worker_status(request, context)

        self.assertTrue(response.acknowledged)
        self.assertIn("worker-0", server._status_registry)
        record = server._status_registry["worker-0"]
        self.assertEqual(record.training_step, 100)

    @mock.patch.dict("os.environ", _make_env(0, 0))
    def test_handle_worker_status_updates_existing(self):
        server = ManagerServer()
        context = mock.MagicMock()

        # First status update.
        request1 = manager_pb2.StatusUpdate()
        request1.worker_identity.hostname = "worker-0"
        request1.worker_identity.replica_id = 0
        request1.worker_identity.worker_id = 1
        request1.worker_status.training_step = 100
        request1.worker_status.tensorcore_util = -1.0
        request1.timestamp.CopyFrom(create_current_timestamp())
        server._handle_worker_status(request1, context)

        # Second status update from same worker.
        request2 = manager_pb2.StatusUpdate()
        request2.worker_identity.hostname = "worker-0"
        request2.worker_identity.replica_id = 0
        request2.worker_identity.worker_id = 1
        request2.worker_status.training_step = 200
        request2.worker_status.tensorcore_util = 0.8
        request2.timestamp.CopyFrom(create_current_timestamp())
        server._handle_worker_status(request2, context)

        self.assertEqual(len(server._status_registry), 1)
        self.assertEqual(server._status_registry["worker-0"].training_step, 200)

    @mock.patch.dict("os.environ", _make_env(0, 0))
    def test_handle_multiple_workers(self):
        server = ManagerServer()
        context = mock.MagicMock()

        for i in range(3):
            request = manager_pb2.StatusUpdate()
            request.worker_identity.hostname = f"worker-{i}"
            request.worker_identity.replica_id = 0
            request.worker_identity.worker_id = i
            request.worker_status.training_step = i * 10
            request.worker_status.tensorcore_util = -1.0
            request.timestamp.CopyFrom(create_current_timestamp())
            server._handle_worker_status(request, context)

        self.assertEqual(len(server._status_registry), 3)


class HandleReplicaStatusTest(absltest.TestCase):
    """Tests for ManagerServer._handle_replica_status."""

    @mock.patch.dict("os.environ", _make_env(0, 0))
    def test_handle_replica_status(self):
        server = ManagerServer()
        request = manager_pb2.ReplicaStatusUpdate()
        request.replica_id = 1
        request.replica_status.total_workers = 4
        request.replica_status.reported_workers = 4
        request.timestamp.CopyFrom(create_current_timestamp())

        context = mock.MagicMock()
        response = server._handle_replica_status(request, context)

        self.assertTrue(response.acknowledged)
        self.assertIn(1, server._replica_registry)

    @mock.patch.dict("os.environ", _make_env(0, 0))
    def test_handle_replica_status_with_workers(self):
        server = ManagerServer()
        request = manager_pb2.ReplicaStatusUpdate()
        request.replica_id = 0
        request.replica_status.total_workers = 2
        request.replica_status.reported_workers = 2

        # Add worker status entries.
        entry1 = request.replica_status.worker_statuses.add()
        entry1.worker_identity.hostname = "w0"
        entry1.worker_identity.replica_id = 0
        entry1.worker_identity.worker_id = 0
        entry1.worker_status.training_step = 100
        entry1.worker_status.tensorcore_util = 0.5
        entry1.last_update.CopyFrom(create_current_timestamp())

        entry2 = request.replica_status.worker_statuses.add()
        entry2.worker_identity.hostname = "w1"
        entry2.worker_identity.replica_id = 0
        entry2.worker_identity.worker_id = 1
        entry2.worker_status.training_step = 100
        entry2.worker_status.tensorcore_util = 0.7
        entry2.last_update.CopyFrom(create_current_timestamp())

        request.timestamp.CopyFrom(create_current_timestamp())

        context = mock.MagicMock()
        response = server._handle_replica_status(request, context)

        self.assertTrue(response.acknowledged)
        replica_data = server._replica_registry[0]
        workers = replica_data["replica_status"]["worker_statuses"]
        self.assertEqual(len(workers), 2)


class GetReplicaStatusTest(absltest.TestCase):
    """Tests for ManagerServer.get_replica_status."""

    @mock.patch.dict("os.environ", _make_env(0, 0))
    def test_get_replica_status_empty(self):
        server = ManagerServer()
        status = server.get_replica_status()
        self.assertEqual(status.reported_workers, 0)

    @mock.patch.dict("os.environ", _make_env(0, 0))
    def test_get_replica_status_with_workers(self):
        server = ManagerServer()
        # Populate registry directly.
        identity = WorkerIdentity(hostname="w0", replica_id=0, worker_id=0)
        server._status_registry["w0"] = WorkerStatusRecord(
            worker_identity=identity,
            training_step=50,
            last_update=time.time(),
            timestamp=create_current_timestamp(),
        )
        status = server.get_replica_status()
        self.assertEqual(status.reported_workers, 1)
        self.assertEqual(len(status.worker_statuses), 1)

    @mock.patch.dict("os.environ", _make_env(0, 1))
    def test_get_replica_status_not_replica_manager(self):
        server = ManagerServer()
        with self.assertRaises(ValueError):
            server.get_replica_status()


class GetGlobalStatusTest(absltest.TestCase):
    """Tests for ManagerServer.get_global_status."""

    @mock.patch.dict("os.environ", _make_env(0, 0))
    def test_get_global_status_empty(self):
        server = ManagerServer()
        status = server.get_global_status()
        self.assertEqual(status["total_replicas"], 0)
        self.assertEqual(status["total_workers"], 0)
        self.assertEqual(status["total_reported_workers"], 0)

    @mock.patch.dict("os.environ", _make_env(0, 0))
    def test_get_global_status_with_replicas(self):
        server = ManagerServer()
        server._replica_registry[0] = {
            "replica_status": {"total_workers": 4, "reported_workers": 3},
        }
        server._replica_registry[1] = {
            "replica_status": {"total_workers": 4, "reported_workers": 4},
        }
        status = server.get_global_status()
        self.assertEqual(status["total_replicas"], 2)
        self.assertEqual(status["total_workers"], 8)
        self.assertEqual(status["total_reported_workers"], 7)

    @mock.patch.dict("os.environ", _make_env(0, 1))
    def test_get_global_status_not_global_manager(self):
        server = ManagerServer()
        with self.assertRaises(ValueError):
            server.get_global_status()


class GetDetailedGlobalStatusTest(absltest.TestCase):
    """Tests for ManagerServer.get_detailed_global_status."""

    @mock.patch.dict("os.environ", _make_env(0, 0))
    def test_get_detailed_global_status_empty(self):
        server = ManagerServer()
        status = server.get_detailed_global_status()
        self.assertEqual(status["total_replicas"], 0)
        self.assertEqual(status["replicas"], {})

    @mock.patch.dict("os.environ", _make_env(0, 0))
    def test_get_detailed_global_status_with_data(self):
        server = ManagerServer()
        server._replica_registry[0] = {
            "replica_status": {
                "total_workers": 2,
                "reported_workers": 2,
                "worker_statuses": [{"hostname": "w0"}, {"hostname": "w1"}],
            },
            "last_update": time.time(),
        }
        status = server.get_detailed_global_status()
        self.assertEqual(status["total_replicas"], 1)
        self.assertIn(0, status["replicas"])
        self.assertEqual(len(status["replicas"][0]["workers"]), 2)

    @mock.patch.dict("os.environ", _make_env(1, 0))
    def test_get_detailed_global_status_not_global_manager(self):
        server = ManagerServer()
        with self.assertRaises(ValueError):
            server.get_detailed_global_status()


class ValidateRoleTest(absltest.TestCase):
    """Tests for ManagerServer._validate_role."""

    @mock.patch.dict("os.environ", _make_env(0, 0))
    def test_validate_global_manager_role_passes(self):
        server = ManagerServer()
        # Should not raise.
        server._validate_role("global_manager", "test")

    @mock.patch.dict("os.environ", _make_env(0, 1))
    def test_validate_global_manager_role_fails(self):
        server = ManagerServer()
        with self.assertRaises(Exception):
            server._validate_role("global_manager", "test")

    @mock.patch.dict("os.environ", _make_env(0, 0))
    def test_validate_replica_manager_role_passes(self):
        server = ManagerServer()
        server._validate_role("replica_manager", "test")

    @mock.patch.dict("os.environ", _make_env(0, 1))
    def test_validate_replica_manager_role_fails(self):
        server = ManagerServer()
        with self.assertRaises(Exception):
            server._validate_role("replica_manager", "test")


class RestartTrainingTest(absltest.TestCase):
    """Tests for ManagerServer.RestartTraining."""

    @mock.patch.dict("os.environ", _make_env(0, 0))
    def test_restart_training_no_controller(self):
        server = ManagerServer(process_controller=None)
        request = manager_pb2.RestartRequest()
        request.worker_identity.hostname = "worker-0"
        request.worker_identity.replica_id = 0
        request.worker_identity.worker_id = 0
        request.reason = "test restart"
        request.timestamp.CopyFrom(create_current_timestamp())

        context = mock.MagicMock()
        response = server.RestartTraining(request, context)
        self.assertFalse(response.acknowledged)

    @mock.patch.dict("os.environ", _make_env(0, 0))
    def test_restart_training_with_controller(self):
        controller = TrainerProcessController()
        server = ManagerServer(process_controller=controller)
        request = manager_pb2.RestartRequest()
        request.worker_identity.hostname = "worker-0"
        request.worker_identity.replica_id = 0
        request.worker_identity.worker_id = 0
        request.reason = "coordinated restart"
        request.timestamp.CopyFrom(create_current_timestamp())

        context = mock.MagicMock()
        response = server.RestartTraining(request, context)
        self.assertTrue(response.acknowledged)
        self.assertIn("initiated", response.message)

    @mock.patch.dict("os.environ", _make_env(0, 0))
    def test_restart_training_shutdown_request(self):
        controller = TrainerProcessController()
        server = ManagerServer(process_controller=controller)
        request = manager_pb2.RestartRequest()
        request.worker_identity.hostname = "worker-0"
        request.worker_identity.replica_id = 0
        request.worker_identity.worker_id = 0
        request.reason = "IMMEDIATE_SHUTDOWN: pod eviction"
        request.timestamp.CopyFrom(create_current_timestamp())

        context = mock.MagicMock()
        response = server.RestartTraining(request, context)
        self.assertTrue(response.acknowledged)
        self.assertIn("shutdown", response.message)


class CreateSuccessResponseTest(absltest.TestCase):
    """Tests for ManagerServer._create_success_response."""

    @mock.patch.dict("os.environ", _make_env(0, 0))
    def test_basic_response(self):
        server = ManagerServer()
        response = server._create_success_response(manager_pb2.StatusUpdateResponse)
        self.assertTrue(response.acknowledged)
        self.assertGreater(response.timestamp.seconds, 0)

    @mock.patch.dict("os.environ", _make_env(0, 0))
    def test_response_with_kwargs(self):
        server = ManagerServer()
        response = server._create_success_response(
            manager_pb2.RestartResponse, acknowledged=False, message="test msg"
        )
        self.assertFalse(response.acknowledged)
        self.assertEqual(response.message, "test msg")


class TerminateTrainingAsyncTest(absltest.TestCase):
    """Tests for ManagerServer._terminate_training_async."""

    @mock.patch.dict("os.environ", _make_env(0, 0))
    def test_terminate_success(self):
        controller = mock.MagicMock(spec=TrainerProcessController)
        controller.terminate_training.return_value = True
        server = ManagerServer(process_controller=controller)

        server._terminate_training_async("worker-0", "test reason", False)
        controller.terminate_training.assert_called_once_with("test reason")

    @mock.patch.dict("os.environ", _make_env(0, 0))
    def test_terminate_shutdown(self):
        controller = mock.MagicMock(spec=TrainerProcessController)
        controller.terminate_training.return_value = True
        server = ManagerServer(process_controller=controller)

        server._terminate_training_async("worker-0", "shutdown reason", True)
        controller.terminate_training.assert_called_once_with("shutdown reason")

    @mock.patch.dict("os.environ", _make_env(0, 0))
    def test_terminate_no_process(self):
        controller = mock.MagicMock(spec=TrainerProcessController)
        controller.terminate_training.return_value = False
        server = ManagerServer(process_controller=controller)

        # Should not raise even when termination returns False.
        server._terminate_training_async("worker-0", "test reason", False)

    @mock.patch.dict("os.environ", _make_env(0, 0))
    def test_terminate_exception(self):
        controller = mock.MagicMock(spec=TrainerProcessController)
        controller.terminate_training.side_effect = RuntimeError("fail")
        server = ManagerServer(process_controller=controller)

        # Should not raise — exception is caught and logged.
        server._terminate_training_async("worker-0", "test reason", False)


class StopServerTest(absltest.TestCase):
    """Tests for ManagerServer.stop_server."""

    @mock.patch.dict("os.environ", _make_env(0, 0))
    def test_stop_server_no_server(self):
        server = ManagerServer()
        # Should not raise even if server was never started.
        server.stop_server()

    @mock.patch.dict("os.environ", _make_env(0, 0))
    def test_stop_server_with_mock_server(self):
        server = ManagerServer()
        mock_grpc_server = mock.MagicMock()
        server.server = mock_grpc_server
        server.stop_server(grace_period=5)
        mock_grpc_server.stop.assert_called_once_with(5)


class ReportStatusServiceTest(absltest.TestCase):
    """Tests for ManagerServer.ReportStatus gRPC service method."""

    @mock.patch.dict("os.environ", _make_env(0, 0))
    def test_report_status_as_replica_manager(self):
        server = ManagerServer()
        request = manager_pb2.StatusUpdate()
        request.worker_identity.hostname = "model-job-0-1.model-job"
        request.worker_identity.replica_id = 0
        request.worker_identity.worker_id = 1
        request.worker_status.training_step = 100
        request.worker_status.tensorcore_util = 85.0
        request.timestamp.CopyFrom(create_current_timestamp())

        context = mock.MagicMock()
        response = server.ReportStatus(request, context)
        self.assertTrue(response.acknowledged)

    @mock.patch.dict("os.environ", _make_env(0, 1))
    def test_report_status_wrong_role(self):
        """Non-replica-manager should fail role validation."""
        server = ManagerServer()
        request = manager_pb2.StatusUpdate()
        request.worker_identity.hostname = "model-job-0-0.model-job"
        request.worker_identity.replica_id = 0
        request.worker_identity.worker_id = 0
        request.worker_status.training_step = 1
        request.timestamp.CopyFrom(create_current_timestamp())

        context = mock.MagicMock()
        with self.assertRaises(Exception):
            server.ReportStatus(request, context)

    @mock.patch.dict("os.environ", _make_env(0, 0))
    def test_report_status_negative_tc_util(self):
        """Test status report without tensorcore utilization."""
        server = ManagerServer()
        request = manager_pb2.StatusUpdate()
        request.worker_identity.hostname = "model-job-0-2.model-job"
        request.worker_identity.replica_id = 0
        request.worker_identity.worker_id = 2
        request.worker_status.training_step = 50
        request.worker_status.tensorcore_util = -1.0
        request.timestamp.CopyFrom(create_current_timestamp())

        context = mock.MagicMock()
        response = server.ReportStatus(request, context)
        self.assertTrue(response.acknowledged)


class ReportReplicaStatusServiceTest(absltest.TestCase):
    """Tests for ManagerServer.ReportReplicaStatus gRPC service method."""

    @mock.patch.dict(
        "os.environ",
        {
            "HOSTNAME": "model-job-0-0.model-job",
            "MEGASCALE_SLICE_ID": "0",
            "TPU_WORKER_ID": "0",
            "TPU_WORKER_HOSTNAMES": "model-job-0-0.model-job",
            "NUM_TPU_SLICES": "2",
        },
    )
    def test_report_replica_status_as_global_manager(self):
        server = ManagerServer()
        request = manager_pb2.ReplicaStatusUpdate()
        request.replica_id = 1
        request.replica_status.total_workers = 2
        request.replica_status.reported_workers = 2
        request.timestamp.CopyFrom(create_current_timestamp())

        # Add a worker status entry.
        entry = request.replica_status.worker_statuses.add()
        entry.worker_identity.hostname = "model-job-1-0.model-job"
        entry.worker_identity.replica_id = 1
        entry.worker_identity.worker_id = 0
        entry.worker_status.training_step = 10
        entry.worker_status.tensorcore_util = 90.0
        entry.last_update.seconds = int(time.time())
        entry.last_update.nanos = 0

        context = mock.MagicMock()
        response = server.ReportReplicaStatus(request, context)
        self.assertTrue(response.acknowledged)

    @mock.patch.dict("os.environ", _make_env(0, 1))
    def test_report_replica_status_wrong_role(self):
        server = ManagerServer()
        request = manager_pb2.ReplicaStatusUpdate()
        request.replica_id = 0
        request.timestamp.CopyFrom(create_current_timestamp())

        context = mock.MagicMock()
        with self.assertRaises(Exception):
            server.ReportReplicaStatus(request, context)


class RestartReplicaTrainingServiceTest(absltest.TestCase):
    """Tests for ManagerServer.RestartReplicaTraining gRPC service method."""

    @mock.patch("axlearn.ft.manager_server.ManagerClient")
    @mock.patch("axlearn.ft.manager_server.get_all_worker_hostnames")
    @mock.patch.dict("os.environ", _make_env(0, 0))
    def test_restart_replica_training_success(self, mock_hostnames, mock_client_cls):
        mock_hostnames.return_value = ["model-job-0-0.model-job", "model-job-0-1.model-job"]
        mock_client = mock.MagicMock()
        mock_client.__enter__ = mock.MagicMock(return_value=mock_client)
        mock_client.__exit__ = mock.MagicMock(return_value=False)
        mock_client.restart_worker.return_value = True
        mock_client_cls.return_value = mock_client

        server = ManagerServer()
        request = manager_pb2.RestartReplicaRequest()
        request.replica_id = 0
        request.reason = "test restart"

        context = mock.MagicMock()
        response = server.RestartReplicaTraining(request, context)
        self.assertTrue(response.acknowledged)

    @mock.patch.dict("os.environ", _make_env(0, 0))
    def test_restart_replica_training_wrong_replica_id(self):
        server = ManagerServer()
        request = manager_pb2.RestartReplicaRequest()
        request.replica_id = 999
        request.reason = "mismatch"

        context = mock.MagicMock()
        with self.assertRaises(Exception):
            server.RestartReplicaTraining(request, context)

    @mock.patch.dict("os.environ", _make_env(0, 1))
    def test_restart_replica_training_wrong_role(self):
        server = ManagerServer()
        request = manager_pb2.RestartReplicaRequest()
        request.replica_id = 0
        request.reason = "test"

        context = mock.MagicMock()
        with self.assertRaises(Exception):
            server.RestartReplicaTraining(request, context)


class RestartTrainingServiceTest(absltest.TestCase):
    """Tests for ManagerServer.RestartTraining gRPC service method."""

    @mock.patch.dict("os.environ", _make_env(0, 0))
    def test_restart_training_with_controller(self):
        controller = mock.MagicMock(spec=TrainerProcessController)
        server = ManagerServer(process_controller=controller)

        request = manager_pb2.RestartRequest()
        request.worker_identity.hostname = "model-job-0-0.model-job"
        request.worker_identity.replica_id = 0
        request.worker_identity.worker_id = 0
        request.reason = "test restart"

        context = mock.MagicMock()
        response = server.RestartTraining(request, context)
        self.assertTrue(response.acknowledged)
        self.assertIn("restart", response.message)

    @mock.patch.dict("os.environ", _make_env(0, 0))
    def test_restart_training_shutdown_request(self):
        controller = mock.MagicMock(spec=TrainerProcessController)
        server = ManagerServer(process_controller=controller)

        request = manager_pb2.RestartRequest()
        request.worker_identity.hostname = "model-job-0-0.model-job"
        request.worker_identity.replica_id = 0
        request.worker_identity.worker_id = 0
        request.reason = "IMMEDIATE_SHUTDOWN: pod shutdown"

        context = mock.MagicMock()
        response = server.RestartTraining(request, context)
        self.assertTrue(response.acknowledged)
        self.assertIn("shutdown", response.message)

    @mock.patch.dict("os.environ", _make_env(0, 0))
    def test_restart_training_no_controller(self):
        server = ManagerServer()

        request = manager_pb2.RestartRequest()
        request.worker_identity.hostname = "model-job-0-0.model-job"
        request.worker_identity.replica_id = 0
        request.worker_identity.worker_id = 0
        request.reason = "test"

        context = mock.MagicMock()
        response = server.RestartTraining(request, context)
        self.assertFalse(response.acknowledged)


class ReportPodShutdownServiceTest(absltest.TestCase):
    """Tests for ManagerServer.ReportPodShutdown gRPC service method."""

    @mock.patch("axlearn.ft.manager_server.ManagerClient")
    @mock.patch("axlearn.ft.manager_server.get_num_replicas")
    @mock.patch("axlearn.ft.manager_server.get_replica_head_hostname")
    @mock.patch.dict(
        "os.environ",
        {
            "HOSTNAME": "model-job-0-0.model-job",
            "MEGASCALE_SLICE_ID": "0",
            "TPU_WORKER_ID": "0",
            "TPU_WORKER_HOSTNAMES": "model-job-0-0.model-job",
            "NUM_TPU_SLICES": "2",
        },
    )
    def test_report_pod_shutdown_success(
        self, mock_head_hostname, mock_num_replicas, mock_client_cls
    ):
        mock_num_replicas.return_value = 2
        mock_head_hostname.side_effect = lambda rid: f"model-job-{rid}-0.model-job"
        mock_client = mock.MagicMock()
        mock_client.__enter__ = mock.MagicMock(return_value=mock_client)
        mock_client.__exit__ = mock.MagicMock(return_value=False)
        mock_client_cls.return_value = mock_client

        server = ManagerServer()
        request = manager_pb2.PodShutdownRequest()
        request.worker_identity.hostname = "model-job-1-0.model-job"
        request.worker_identity.replica_id = 1
        request.worker_identity.worker_id = 0
        request.reason = "spot preemption"

        context = mock.MagicMock()
        response = server.ReportPodShutdown(request, context)
        self.assertTrue(response.acknowledged)

    @mock.patch.dict("os.environ", _make_env(0, 1))
    def test_report_pod_shutdown_wrong_role(self):
        server = ManagerServer()
        request = manager_pb2.PodShutdownRequest()
        request.worker_identity.hostname = "model-job-0-0.model-job"
        request.worker_identity.replica_id = 0
        request.worker_identity.worker_id = 0
        request.reason = "test"

        context = mock.MagicMock()
        with self.assertRaises(Exception):
            server.ReportPodShutdown(request, context)


class ForwardRestartToWorkersTest(absltest.TestCase):
    """Tests for ManagerServer._forward_restart_to_workers."""

    @mock.patch("axlearn.ft.manager_server.ManagerClient")
    @mock.patch("axlearn.ft.manager_server.get_all_worker_hostnames")
    @mock.patch("axlearn.ft.manager_server.extract_worker_id_from_hostname")
    @mock.patch.dict("os.environ", _make_env(0, 0))
    def test_forward_restart_success(self, mock_extract, mock_hostnames, mock_client_cls):
        mock_hostnames.return_value = ["model-job-0-0.model-job", "model-job-0-1.model-job"]
        mock_extract.side_effect = [0, 1]
        mock_client = mock.MagicMock()
        mock_client.__enter__ = mock.MagicMock(return_value=mock_client)
        mock_client.__exit__ = mock.MagicMock(return_value=False)
        mock_client.restart_worker.return_value = True
        mock_client_cls.return_value = mock_client

        server = ManagerServer()
        results = server._forward_restart_to_workers("test restart")
        self.assertEqual(len(results), 2)
        self.assertTrue(all(results.values()))

    @mock.patch.dict("os.environ", _make_env(0, 1))
    def test_forward_restart_not_replica_manager(self):
        server = ManagerServer()
        results = server._forward_restart_to_workers("test")
        self.assertEqual(results, {})


class StartServerTest(absltest.TestCase):
    """Tests for ManagerServer.start_server."""

    @mock.patch("axlearn.ft.manager_server.grpc.server")
    @mock.patch("axlearn.ft.manager_server.manager_pb2_grpc.add_ManagerServiceServicer_to_server")
    @mock.patch.dict("os.environ", _make_env(0, 0))
    def test_start_server(self, mock_add_servicer, mock_grpc_server):
        mock_server = mock.MagicMock()
        mock_grpc_server.return_value = mock_server

        server = ManagerServer()
        result = server.start_server()
        self.assertEqual(result, mock_server)
        mock_server.start.assert_called_once()
        mock_add_servicer.assert_called_once()


class CreateErrorResponseTest(absltest.TestCase):
    """Tests for ManagerServer._create_error_response."""

    @mock.patch.dict("os.environ", _make_env(0, 0))
    def test_create_error_response(self):
        server = ManagerServer()
        context = mock.MagicMock()
        server._create_error_response(context, grpc.StatusCode.NOT_FOUND, "not found")
        context.set_code.assert_called_once_with(grpc.StatusCode.NOT_FOUND)
        context.set_details.assert_called_once_with("not found")


if __name__ == "__main__":
    absltest.main()
