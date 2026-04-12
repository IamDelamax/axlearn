# Copyright © 2023 Apple Inc.

"""Tests for utils.py."""

# pylint: disable=protected-access

import os
import signal
import subprocess
import threading
from unittest import mock

from absl.testing import absltest, parameterized
from google.protobuf import timestamp_pb2

from axlearn.ft import manager_pb2
from axlearn.ft.utils import (
    DEFAULT_CLIENT_TIMEOUT,
    DEFAULT_MANAGER_PORT,
    TrainerProcessController,
    WorkerIdentity,
    WorkerStatusRecord,
    create_current_timestamp,
    create_worker_identity_proto,
    extract_worker_id_from_hostname,
    get_all_worker_hostnames,
    get_global_manager_hostname,
    get_job_name,
    get_num_replicas,
    get_replica_head_hostname,
    get_replica_id,
    get_replica_manager_hostname,
    get_worker_id,
    get_worker_identity,
    retry,
    worker_identity_to_proto,
    worker_status_record_to_proto,
)


class WorkerIdentityTest(parameterized.TestCase):
    """Tests for WorkerIdentity dataclass."""

    @parameterized.parameters(
        dict(replica_id=0, worker_id=0, is_replica_manager=True, is_global_manager=True),
        dict(replica_id=0, worker_id=1, is_replica_manager=False, is_global_manager=False),
        dict(replica_id=1, worker_id=0, is_replica_manager=True, is_global_manager=False),
        dict(replica_id=1, worker_id=1, is_replica_manager=False, is_global_manager=False),
    )
    def test_worker_identity_roles(
        self, replica_id, worker_id, is_replica_manager, is_global_manager
    ):
        identity = WorkerIdentity(hostname="test-host", replica_id=replica_id, worker_id=worker_id)
        self.assertEqual(identity.is_replica_manager, is_replica_manager)
        self.assertEqual(identity.is_global_manager, is_global_manager)

    def test_worker_identity_fields(self):
        identity = WorkerIdentity(hostname="myhost", replica_id=2, worker_id=3)
        self.assertEqual(identity.hostname, "myhost")
        self.assertEqual(identity.replica_id, 2)
        self.assertEqual(identity.worker_id, 3)


class WorkerStatusRecordTest(absltest.TestCase):
    """Tests for WorkerStatusRecord dataclass."""

    def test_default_tensorcore_util(self):
        identity = WorkerIdentity(hostname="h", replica_id=0, worker_id=0)
        record = WorkerStatusRecord(
            worker_identity=identity,
            training_step=100,
            last_update=1000.5,
            timestamp=None,
        )
        self.assertEqual(record.tensorcore_util, -1.0)

    def test_custom_tensorcore_util(self):
        identity = WorkerIdentity(hostname="h", replica_id=0, worker_id=0)
        record = WorkerStatusRecord(
            worker_identity=identity,
            training_step=200,
            last_update=2000.0,
            timestamp=None,
            tensorcore_util=0.85,
        )
        self.assertAlmostEqual(record.tensorcore_util, 0.85)


class TrainerProcessControllerTest(absltest.TestCase):
    """Tests for TrainerProcessController."""

    def test_initial_state(self):
        controller = TrainerProcessController()
        self.assertIsNone(controller.current_process)
        self.assertFalse(controller.termination_requested)
        self.assertEqual(controller.termination_reason, "")

    def test_set_process(self):
        controller = TrainerProcessController()
        mock_process = mock.MagicMock(spec=subprocess.Popen)
        controller.set_process(mock_process)
        self.assertIs(controller.current_process, mock_process)
        self.assertFalse(controller.termination_requested)

    def test_set_process_resets_termination_state(self):
        controller = TrainerProcessController()
        controller.termination_requested = True
        controller.termination_reason = "old reason"

        mock_process = mock.MagicMock(spec=subprocess.Popen)
        controller.set_process(mock_process)
        self.assertFalse(controller.termination_requested)
        self.assertEqual(controller.termination_reason, "")

    def test_clear_process(self):
        controller = TrainerProcessController()
        mock_process = mock.MagicMock(spec=subprocess.Popen)
        controller.set_process(mock_process)
        controller.clear_process()
        self.assertIsNone(controller.current_process)

    def test_check_termination_not_requested(self):
        controller = TrainerProcessController()
        requested, reason = controller.check_termination_requested()
        self.assertFalse(requested)
        self.assertEqual(reason, "")

    def test_check_termination_requested(self):
        controller = TrainerProcessController()
        controller.termination_requested = True
        controller.termination_reason = "Test restart"
        requested, reason = controller.check_termination_requested()
        self.assertTrue(requested)
        self.assertEqual(reason, "Test restart")
        # Should be reset after checking.
        requested2, reason2 = controller.check_termination_requested()
        self.assertFalse(requested2)
        self.assertEqual(reason2, "")

    def test_terminate_training_no_process(self):
        controller = TrainerProcessController()
        result = controller.terminate_training("test reason")
        self.assertFalse(result)

    def test_terminate_training_process_already_dead(self):
        controller = TrainerProcessController()
        mock_process = mock.MagicMock(spec=subprocess.Popen)
        mock_process.pid = 12345
        controller.set_process(mock_process)

        with mock.patch("os.getpgid", side_effect=ProcessLookupError):
            with mock.patch.object(controller, "_cleanup_tpu_lock_files"):
                result = controller.terminate_training("test reason")
                self.assertTrue(result)
                self.assertTrue(controller.termination_requested)

    def test_terminate_training_kill_process_group(self):
        controller = TrainerProcessController()
        mock_process = mock.MagicMock(spec=subprocess.Popen)
        mock_process.pid = 100
        mock_process.returncode = -9
        controller.set_process(mock_process)

        with mock.patch("os.getpgid", return_value=100):
            with mock.patch("os.killpg") as mock_killpg:
                with mock.patch.object(controller, "_cleanup_tpu_lock_files"):
                    result = controller.terminate_training("test reason")
                    self.assertTrue(result)
                    mock_killpg.assert_called_once_with(100, signal.SIGKILL)

    def test_terminate_training_different_pgid(self):
        controller = TrainerProcessController()
        mock_process = mock.MagicMock(spec=subprocess.Popen)
        mock_process.pid = 100
        mock_process.returncode = -9
        controller.set_process(mock_process)

        # pgid != pid means trainer doesn't have its own process group.
        with mock.patch("os.getpgid", return_value=999):
            with mock.patch.object(controller, "_cleanup_tpu_lock_files"):
                result = controller.terminate_training("test reason")
                self.assertTrue(result)
                mock_process.kill.assert_called_once()

    def test_terminate_training_timeout(self):
        controller = TrainerProcessController()
        mock_process = mock.MagicMock(spec=subprocess.Popen)
        mock_process.pid = 100
        mock_process.wait.side_effect = subprocess.TimeoutExpired(cmd="test", timeout=10)
        controller.set_process(mock_process)

        with mock.patch("os.getpgid", return_value=999):
            result = controller.terminate_training("test reason")
            self.assertFalse(result)

    def test_cleanup_tpu_lock_files(self):
        controller = TrainerProcessController()
        mock_path = mock.MagicMock()
        mock_path.glob.return_value = []
        with mock.patch("pathlib.Path", return_value=mock_path):
            controller._cleanup_tpu_lock_files()

    def test_thread_safety(self):
        """Test that TrainerProcessController is thread-safe."""
        controller = TrainerProcessController()
        results = []

        def set_and_check():
            mock_process = mock.MagicMock(spec=subprocess.Popen)
            controller.set_process(mock_process)
            requested, _ = controller.check_termination_requested()
            results.append(requested)

        threads = [threading.Thread(target=set_and_check) for _ in range(10)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        self.assertEqual(len(results), 10)


class RetryDecoratorTest(parameterized.TestCase):
    """Tests for the retry decorator."""

    def test_success_no_retry(self):
        call_count = 0

        @retry(max_attempts=3)
        def succeed():
            nonlocal call_count
            call_count += 1
            return "ok"

        result = succeed()
        self.assertEqual(result, "ok")
        self.assertEqual(call_count, 1)

    def test_retry_then_succeed(self):
        call_count = 0

        @retry(max_attempts=3, retry_interval=0.0)
        def fail_then_succeed():
            nonlocal call_count
            call_count += 1
            if call_count < 3:
                raise RuntimeError("fail")
            return "ok"

        result = fail_then_succeed()
        self.assertEqual(result, "ok")
        self.assertEqual(call_count, 3)

    def test_retry_exhausted(self):
        call_count = 0

        @retry(max_attempts=2, retry_interval=0.0)
        def always_fail():
            nonlocal call_count
            call_count += 1
            raise ValueError("always fails")

        with self.assertRaises(ValueError):
            always_fail()
        self.assertEqual(call_count, 2)

    def test_retry_invalid_max_attempts(self):
        with self.assertRaises(ValueError):

            @retry(max_attempts=0)
            def func():
                pass

    def test_retry_single_attempt(self):
        @retry(max_attempts=1, retry_interval=0.0)
        def fail():
            raise RuntimeError("fail")

        with self.assertRaises(RuntimeError):
            fail()


class EnvironmentVariableTests(parameterized.TestCase):
    """Tests for environment variable helper functions."""

    def test_get_all_worker_hostnames_default(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            hostnames = get_all_worker_hostnames()
            self.assertEqual(hostnames, ["localhost"])

    def test_get_all_worker_hostnames_single(self):
        with mock.patch.dict(os.environ, {"TPU_WORKER_HOSTNAMES": "host1.job"}):
            hostnames = get_all_worker_hostnames()
            self.assertEqual(hostnames, ["host1.job"])

    def test_get_all_worker_hostnames_multiple(self):
        with mock.patch.dict(
            os.environ, {"TPU_WORKER_HOSTNAMES": "host-0.job,host-1.job,host-2.job"}
        ):
            hostnames = get_all_worker_hostnames()
            self.assertEqual(hostnames, ["host-0.job", "host-1.job", "host-2.job"])

    def test_get_all_worker_hostnames_with_whitespace(self):
        with mock.patch.dict(os.environ, {"TPU_WORKER_HOSTNAMES": " host-0.job , host-1.job "}):
            hostnames = get_all_worker_hostnames()
            self.assertEqual(hostnames, ["host-0.job", "host-1.job"])

    def test_get_replica_id_default(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(get_replica_id(), 0)

    @parameterized.parameters(
        dict(value="0", expected=0),
        dict(value="1", expected=1),
        dict(value="5", expected=5),
    )
    def test_get_replica_id_valid(self, value, expected):
        with mock.patch.dict(os.environ, {"MEGASCALE_SLICE_ID": value}):
            self.assertEqual(get_replica_id(), expected)

    def test_get_replica_id_invalid(self):
        with mock.patch.dict(os.environ, {"MEGASCALE_SLICE_ID": "abc"}):
            with self.assertRaises(ValueError):
                get_replica_id()

    def test_get_worker_id_not_set(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(ValueError):
                get_worker_id()

    @parameterized.parameters(
        dict(value="0", expected=0),
        dict(value="3", expected=3),
    )
    def test_get_worker_id_valid(self, value, expected):
        with mock.patch.dict(os.environ, {"TPU_WORKER_ID": value}):
            self.assertEqual(get_worker_id(), expected)

    def test_get_worker_id_invalid(self):
        with mock.patch.dict(os.environ, {"TPU_WORKER_ID": "xyz"}):
            with self.assertRaises(ValueError):
                get_worker_id()

    def test_get_num_replicas_default(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(get_num_replicas(), 1)

    @parameterized.parameters(
        dict(value="1", expected=1),
        dict(value="4", expected=4),
        dict(value="16", expected=16),
    )
    def test_get_num_replicas_valid(self, value, expected):
        with mock.patch.dict(os.environ, {"NUM_TPU_SLICES": value}):
            self.assertEqual(get_num_replicas(), expected)

    def test_get_num_replicas_invalid_string(self):
        with mock.patch.dict(os.environ, {"NUM_TPU_SLICES": "abc"}):
            with self.assertRaises(ValueError):
                get_num_replicas()

    def test_get_num_replicas_zero(self):
        with mock.patch.dict(os.environ, {"NUM_TPU_SLICES": "0"}):
            with self.assertRaises(ValueError):
                get_num_replicas()

    def test_get_num_replicas_negative(self):
        with mock.patch.dict(os.environ, {"NUM_TPU_SLICES": "-1"}):
            with self.assertRaises(ValueError):
                get_num_replicas()


class WorkerIdentityFunctionsTest(parameterized.TestCase):
    """Tests for worker identity helper functions."""

    def test_get_worker_identity(self):
        env = {
            "HOSTNAME": "mymodel-job-2-3.mymodel-job",
            "MEGASCALE_SLICE_ID": "2",
            "TPU_WORKER_ID": "3",
        }
        with mock.patch.dict(os.environ, env, clear=True):
            identity = get_worker_identity()
            self.assertEqual(identity.hostname, "mymodel-job-2-3.mymodel-job")
            self.assertEqual(identity.replica_id, 2)
            self.assertEqual(identity.worker_id, 3)

    def test_get_worker_identity_defaults(self):
        with mock.patch.dict(os.environ, {"TPU_WORKER_ID": "0"}, clear=True):
            identity = get_worker_identity()
            self.assertEqual(identity.hostname, "unknown")
            self.assertEqual(identity.replica_id, 0)
            self.assertEqual(identity.worker_id, 0)

    def test_create_worker_identity_proto(self):
        env = {
            "HOSTNAME": "test-host",
            "MEGASCALE_SLICE_ID": "1",
            "TPU_WORKER_ID": "2",
        }
        with mock.patch.dict(os.environ, env, clear=True):
            proto = create_worker_identity_proto()
            self.assertEqual(proto.hostname, "test-host")
            self.assertEqual(proto.replica_id, 1)
            self.assertEqual(proto.worker_id, 2)

    def test_worker_identity_to_proto(self):
        identity = WorkerIdentity(hostname="test-host", replica_id=3, worker_id=5)
        proto = worker_identity_to_proto(identity)
        self.assertEqual(proto.hostname, "test-host")
        self.assertEqual(proto.replica_id, 3)
        self.assertEqual(proto.worker_id, 5)
        self.assertIsInstance(proto, manager_pb2.WorkerIdentity)


class HostnameParsingTest(parameterized.TestCase):
    """Tests for hostname parsing functions."""

    @parameterized.parameters(
        dict(hostname="mymodel-job-0-1.mymodel-job", expected_id=1),
        dict(hostname="mymodel-job-0-0.mymodel-job", expected_id=0),
        dict(hostname="train-job-2-15.train-job", expected_id=15),
        dict(hostname="a-b-c-job-0-42.a-b-c-job", expected_id=42),
    )
    def test_extract_worker_id_valid(self, hostname, expected_id):
        self.assertEqual(extract_worker_id_from_hostname(hostname), expected_id)

    @parameterized.parameters(
        "invalid-hostname",
        "no-job-pattern",
        "",
    )
    def test_extract_worker_id_invalid(self, hostname):
        with self.assertRaises(ValueError):
            extract_worker_id_from_hostname(hostname)

    def test_get_job_name_standard(self):
        env = {"TPU_WORKER_HOSTNAMES": "mymodel-job-0-0.mymodel-job"}
        with mock.patch.dict(os.environ, env):
            self.assertEqual(get_job_name(), "mymodel-job")

    def test_get_job_name_fallback(self):
        env = {"TPU_WORKER_HOSTNAMES": "host.simplename"}
        with mock.patch.dict(os.environ, env):
            self.assertEqual(get_job_name(), "simplename")

    def test_get_job_name_unknown(self):
        env = {"TPU_WORKER_HOSTNAMES": "nodotshere"}
        with mock.patch.dict(os.environ, env):
            self.assertEqual(get_job_name(), "unknown")

    def test_get_job_name_empty(self):
        with mock.patch.dict(os.environ, {"TPU_WORKER_HOSTNAMES": ""}):
            self.assertEqual(get_job_name(), "unknown")


class ReplicaHostnameTest(parameterized.TestCase):
    """Tests for replica hostname functions."""

    def _setup_env(self):
        return {
            "TPU_WORKER_HOSTNAMES": "mymodel-job-0-0.mymodel-job",
            "TPU_WORKER_ID": "0",
            "MEGASCALE_SLICE_ID": "0",
            "HOSTNAME": "mymodel-job-0-0.mymodel-job",
        }

    def test_get_replica_head_hostname(self):
        with mock.patch.dict(os.environ, self._setup_env()):
            hostname = get_replica_head_hostname(2)
            self.assertEqual(hostname, "mymodel-job-job-2-0.mymodel-job")

    def test_get_global_manager_hostname(self):
        with mock.patch.dict(os.environ, self._setup_env()):
            hostname = get_global_manager_hostname()
            self.assertEqual(hostname, "mymodel-job-job-0-0.mymodel-job")

    def test_get_replica_manager_hostname(self):
        env = self._setup_env()
        env["MEGASCALE_SLICE_ID"] = "3"
        with mock.patch.dict(os.environ, env):
            hostname = get_replica_manager_hostname()
            self.assertEqual(hostname, "mymodel-job-job-3-0.mymodel-job")


class TimestampTest(absltest.TestCase):
    """Tests for timestamp functions."""

    def test_create_current_timestamp(self):
        ts = create_current_timestamp()
        self.assertIsInstance(ts, timestamp_pb2.Timestamp)
        self.assertGreater(ts.seconds, 0)


class WorkerStatusRecordToProtoTest(absltest.TestCase):
    """Tests for worker_status_record_to_proto."""

    def test_basic_conversion(self):
        identity = WorkerIdentity(hostname="host1", replica_id=1, worker_id=2)
        record = WorkerStatusRecord(
            worker_identity=identity,
            training_step=500,
            last_update=1700000000.5,
            timestamp=create_current_timestamp(),
            tensorcore_util=0.75,
        )
        proto = worker_status_record_to_proto(record)
        self.assertIsInstance(proto, manager_pb2.WorkerStatusEntry)
        self.assertEqual(proto.worker_identity.hostname, "host1")
        self.assertEqual(proto.worker_identity.replica_id, 1)
        self.assertEqual(proto.worker_identity.worker_id, 2)
        self.assertEqual(proto.worker_status.training_step, 500)
        self.assertAlmostEqual(proto.worker_status.tensorcore_util, 0.75, places=2)
        self.assertEqual(proto.last_update.seconds, 1700000000)

    def test_negative_tensorcore_util(self):
        identity = WorkerIdentity(hostname="h", replica_id=0, worker_id=0)
        record = WorkerStatusRecord(
            worker_identity=identity,
            training_step=0,
            last_update=1000.0,
            timestamp=None,
        )
        proto = worker_status_record_to_proto(record)
        self.assertAlmostEqual(proto.worker_status.tensorcore_util, -1.0, places=2)


class ConstantsTest(absltest.TestCase):
    """Tests for module constants."""

    def test_default_port(self):
        self.assertEqual(DEFAULT_MANAGER_PORT, 8901)

    def test_default_client_timeout(self):
        self.assertEqual(DEFAULT_CLIENT_TIMEOUT, 10.0)


if __name__ == "__main__":
    absltest.main()
