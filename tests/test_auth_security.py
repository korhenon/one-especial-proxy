"""Credential permissions and cross-store/process refresh tests; no real secrets/network."""

import contextlib
import dataclasses
import io
import json
import multiprocessing
import os
import queue
import stat
import sys
import tempfile
import threading
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import init_config as init_config_module
from one_especial_proxy import auth as auth_module
from one_especial_proxy.auth import Credential, CredentialStore, SIWC_STATE_FILE


WAIT_TIMEOUT = 10


def _expired_credential(**overrides):
    values = dict(
        type="siwc", account_id="test-account", email="test@example.invalid",
        access_token="old-at", refresh_token="old-rt", client_id="issued-client",
        expired="2020-01-01T00:00:00Z",
    )
    values.update(overrides)
    return Credential(**values)


def _rotated_response():
    return {"access_token": "new-at", "refresh_token": "new-rt", "expires_in": 3600}


def _refresh_process(auth_dir, connection, release_save, hold_save, observe_lock):
    """Spawn-safe worker. All OAuth traffic is replaced with an in-process fake."""
    real_write = auth_module._atomic_write_json
    real_flock = auth_module.fcntl.flock

    def post(_url, data):
        connection.send(("refresh", data["refresh_token"]))
        return _rotated_response()

    def write(path, data):
        if hold_save:
            connection.send(("saving",))
            if not release_save.wait(WAIT_TIMEOUT):
                raise TimeoutError("parent did not release persistence")
        real_write(path, data)

    def flock(fd, operation):
        if observe_lock and operation == auth_module.fcntl.LOCK_EX:
            try:
                real_flock(fd, operation | auth_module.fcntl.LOCK_NB)
            except BlockingIOError:
                connection.send(("contended", True))
                real_flock(fd, operation)
            else:
                connection.send(("contended", False))
        else:
            real_flock(fd, operation)

    try:
        with mock.patch.object(auth_module, "_post_form", side_effect=post), \
             mock.patch.object(auth_module, "_atomic_write_json", side_effect=write), \
             mock.patch.object(auth_module.fcntl, "flock", side_effect=flock):
            token, cred = CredentialStore(auth_dir).get_valid_access_token()
            connection.send(("result", token, cred.refresh_token))
    except BaseException as exc:
        connection.send(("error", repr(exc)))
        raise
    finally:
        connection.close()


class TestCredentialFileSecurity(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="cgg-auth-security-")
        self.addCleanup(self.tmp.cleanup)
        self.auth_dir = os.path.join(self.tmp.name, "auth")
        self.store = CredentialStore(self.auth_dir)

    def test_private_from_creation_even_with_permissive_umask(self):
        os.chmod(self.auth_dir, 0o777)
        real_mkstemp = auth_module.tempfile.mkstemp
        real_dump = json.dump
        creations = []
        writes = []

        def mkstemp(*args, **kwargs):
            fd, path = real_mkstemp(*args, **kwargs)
            self.assertEqual(stat.S_IMODE(os.fstat(fd).st_mode), 0o600)
            creations.append(path)
            return fd, path

        def dump(data, fh, **kwargs):
            self.assertEqual(stat.S_IMODE(os.fstat(fh.fileno()).st_mode), 0o600)
            self.assertEqual(stat.S_IMODE(os.stat(self.auth_dir).st_mode), 0o700)
            writes.append(data)
            return real_dump(data, fh, **kwargs)

        old_umask = os.umask(0)
        try:
            self.store = CredentialStore(self.auth_dir)
            fresh_dir = os.path.join(self.tmp.name, "new-auth")
            CredentialStore(fresh_dir)
            self.assertEqual(stat.S_IMODE(os.stat(fresh_dir).st_mode), 0o700)
            with mock.patch.object(auth_module.tempfile, "mkstemp", side_effect=mkstemp), \
                 mock.patch.object(auth_module.json, "dump", side_effect=dump):
                path = self.store.save(_expired_credential())
                self.store.save_siwc_state({"client_id": "issued-client"})
        finally:
            os.umask(old_umask)

        self.assertEqual(len(creations), 2)
        self.assertEqual(len(writes), 2)
        for filename in os.listdir(self.auth_dir):
            self.assertEqual(stat.S_IMODE(os.stat(os.path.join(self.auth_dir, filename)).st_mode), 0o600)
        self.assertEqual(self.store.list_files(), [path])
        self.assertFalse(any(name.endswith(".tmp") for name in os.listdir(self.auth_dir)))
        os.chmod(path, 0o644)
        self.store.save(_expired_credential())
        self.assertEqual(stat.S_IMODE(os.stat(path).st_mode), 0o600)

    def test_predictable_temporary_symlinks_are_not_followed(self):
        victim = os.path.join(self.tmp.name, "unrelated-file")
        with open(victim, "w", encoding="utf-8") as fh:
            fh.write("unchanged")
        cred = _expired_credential()
        paths = [os.path.join(self.auth_dir, self.store.filename_for(cred)),
                 os.path.join(self.auth_dir, SIWC_STATE_FILE)]
        for path in paths:
            os.symlink(victim, path + ".tmp")
        self.store.save(cred)
        self.store.save_siwc_state({"client_id": "issued-client"})
        with open(victim, encoding="utf-8") as fh:
            self.assertEqual(fh.read(), "unchanged")
        self.assertTrue(all(os.path.islink(path + ".tmp") for path in paths))

    def test_failed_write_keeps_previous_tokens_and_removes_temporary(self):
        path = self.store.save(_expired_credential())

        def fail_dump(_data, fh, **_kwargs):
            fh.write("partial secret")
            raise OSError("simulated write failure")

        with mock.patch.object(auth_module.json, "dump", side_effect=fail_dump):
            with self.assertRaisesRegex(OSError, "simulated write failure"):
                self.store.save(_expired_credential(access_token="replacement"))
        self.assertEqual(self.store.load(path).access_token, "old-at")
        self.assertFalse(any(name.endswith(".tmp") for name in os.listdir(self.auth_dir)))
        # The transaction lock must also be released on failure.
        fd = os.open(self.store._credential_lock_path(_expired_credential()), os.O_RDWR)
        try:
            auth_module.fcntl.flock(fd, auth_module.fcntl.LOCK_EX | auth_module.fcntl.LOCK_NB)
        finally:
            os.close(fd)

    @unittest.skipUnless(hasattr(os, "O_NOFOLLOW"), "requires no-follow opens")
    def test_lock_file_symlink_is_rejected(self):
        victim = os.path.join(self.tmp.name, "unrelated-file")
        with open(victim, "w", encoding="utf-8") as fh:
            fh.write("unchanged")
        os.chmod(victim, 0o644)
        os.symlink(victim, self.store._credential_lock_path(_expired_credential()))
        with self.assertRaises(OSError):
            self.store.save(_expired_credential())
        self.assertEqual(stat.S_IMODE(os.stat(victim).st_mode), 0o644)
        with open(victim, encoding="utf-8") as fh:
            self.assertEqual(fh.read(), "unchanged")

    def test_lock_scope_is_stable_account_and_flow_not_filename(self):
        old = _expired_credential()
        renamed = dataclasses.replace(old, email="changed@example.invalid", plan_type="plus")
        self.assertNotEqual(self.store.filename_for(old), self.store.filename_for(renamed))
        self.assertEqual(self.store._credential_lock_path(old), self.store._credential_lock_path(renamed))
        self.assertNotEqual(self.store._credential_lock_path(old),
                            self.store._credential_lock_path(dataclasses.replace(old, account_id="other")))
        self.assertNotEqual(self.store._credential_lock_path(old),
                            self.store._credential_lock_path(dataclasses.replace(old, type="codex")))


class TestCredentialConcurrency(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="cgg-auth-concurrency-")
        self.addCleanup(self.tmp.cleanup)
        self.auth_dir = os.path.join(self.tmp.name, "auth")
        self.store = CredentialStore(self.auth_dir)
        self.other_store = CredentialStore(os.path.join(self.auth_dir, "."))

    def _run_contended_calls(self, first_call, second_call, while_blocked=None):
        """Block the first writer and observe actual lock contention, without sleeps."""
        saving = threading.Event()
        release = threading.Event()
        contention = queue.Queue()
        results = queue.Queue()
        real_write = auth_module._atomic_write_json
        real_flock = auth_module.fcntl.flock

        def write(path, data):
            saving.set()
            if not release.wait(WAIT_TIMEOUT):
                raise TimeoutError("test did not release persistence")
            real_write(path, data)

        def flock(fd, operation):
            if threading.current_thread().name == "contender" and operation == auth_module.fcntl.LOCK_EX:
                try:
                    real_flock(fd, operation | auth_module.fcntl.LOCK_NB)
                except BlockingIOError:
                    contention.put(True)
                    real_flock(fd, operation)
                else:
                    contention.put(False)
            else:
                real_flock(fd, operation)

        def run(label, call):
            try:
                results.put((label, "ok", call()))
            except BaseException as exc:
                results.put((label, "error", repr(exc)))

        threads = []
        with mock.patch.object(auth_module, "_atomic_write_json", side_effect=write), \
             mock.patch.object(auth_module.fcntl, "flock", side_effect=flock):
            try:
                first = threading.Thread(target=run, args=("first", first_call), name="holder", daemon=True)
                first.start()
                threads.append(first)
                self.assertTrue(saving.wait(WAIT_TIMEOUT), "first transaction never reached persistence")
                second = threading.Thread(target=run, args=("second", second_call), name="contender", daemon=True)
                second.start()
                threads.append(second)
                self.assertTrue(contention.get(timeout=WAIT_TIMEOUT), "second transaction did not contend")
                if while_blocked:
                    while_blocked()
            finally:
                release.set()
                for thread in threads:
                    thread.join(WAIT_TIMEOUT)
                    self.assertFalse(thread.is_alive(), "credential transaction deadlocked")
        outputs = {}
        for _ in threads:
            label, status, value = results.get(timeout=WAIT_TIMEOUT)
            self.assertEqual(status, "ok", value)
            outputs[label] = value
        return outputs

    def test_independent_stores_reload_rotated_tokens_after_persistence(self):
        path = self.store.save(_expired_credential())
        with mock.patch.object(auth_module, "_post_form", return_value=_rotated_response()) as post:
            def while_blocked():
                self.assertEqual(post.call_count, 1)
                self.assertEqual(self.store.load(path).refresh_token, "old-rt")

            outputs = self._run_contended_calls(
                self.store.get_valid_access_token, self.other_store.get_valid_access_token, while_blocked
            )
        self.assertEqual(post.call_count, 1)
        for token, cred in outputs.values():
            self.assertEqual((token, cred.refresh_token), ("new-at", "new-rt"))
        self.assertEqual(self.store.load(path).refresh_token, "new-rt")

    def test_public_save_uses_the_same_lock_as_refresh_transaction(self):
        self.store.save(_expired_credential())
        logged_in = _expired_credential(
            access_token="login-at", refresh_token="login-rt", expired="2999-01-01T00:00:00Z"
        )
        with mock.patch.object(auth_module, "_post_form", return_value=_rotated_response()) as post:
            outputs = self._run_contended_calls(
                self.store.get_valid_access_token, lambda: self.other_store.save(logged_in)
            )
        post.assert_called_once()
        self.assertEqual(outputs["first"][0], "new-at")
        self.assertEqual(self.store.load(outputs["second"]).refresh_token, "login-rt")

    def test_codex_refresh_preserves_optional_refresh_token_behavior(self):
        path = self.store.save(_expired_credential(type="codex"))
        response = {"access_token": "new-at", "expires_in": 3600}
        with mock.patch.object(auth_module, "_post_form", return_value=response) as post:
            token, cred = self.store.get_valid_access_token()
        self.assertEqual(post.call_args.args[0], auth_module.TOKEN_URL)
        self.assertEqual(post.call_args.args[1]["refresh_token"], "old-rt")
        self.assertEqual((token, cred.refresh_token), ("new-at", "old-rt"))
        self.assertEqual(self.store.load(path).refresh_token, "old-rt")

    def test_independent_stores_initialize_one_stable_siwc_identity(self):
        outputs = self._run_contended_calls(self.store.get_siwc_state, self.other_store.get_siwc_state)
        self.assertEqual(outputs["first"], outputs["second"])
        self.assertTrue(outputs["first"]["ext_agent_host_id"].startswith("urn:uuid:"))
        self.assertEqual(self.store.list_files(), [])

    def test_independent_processes_hold_lock_through_rotated_token_save(self):
        path = self.store.save(_expired_credential())
        ctx = multiprocessing.get_context("spawn")
        release = ctx.Event()
        first_rx, first_tx = ctx.Pipe(duplex=False)
        second_rx, second_tx = ctx.Pipe(duplex=False)
        first = ctx.Process(target=_refresh_process,
                            args=(self.auth_dir, first_tx, release, True, False))
        second = ctx.Process(target=_refresh_process,
                             args=(self.auth_dir, second_tx, release, False, True))
        started = []

        def receive(connection):
            self.assertTrue(connection.poll(WAIT_TIMEOUT), "credential worker did not respond")
            return connection.recv()

        try:
            first.start()
            started.append(first)
            first_tx.close()
            self.assertEqual(receive(first_rx), ("refresh", "old-rt"))
            self.assertEqual(receive(first_rx), ("saving",))
            second.start()
            started.append(second)
            second_tx.close()
            self.assertEqual(receive(second_rx), ("contended", True))
            self.assertEqual(self.store.load(path).refresh_token, "old-rt")
            release.set()
            self.assertEqual(receive(first_rx), ("result", "new-at", "new-rt"))
            # Any second refresh would arrive as a "refresh" message, not a result.
            self.assertEqual(receive(second_rx), ("result", "new-at", "new-rt"))
        finally:
            release.set()
            for process in started:
                process.join(WAIT_TIMEOUT)
                if process.is_alive():
                    process.terminate()
                    process.join(WAIT_TIMEOUT)
            for connection in (first_rx, first_tx, second_rx, second_tx):
                connection.close()
        self.assertTrue(all(process.exitcode == 0 for process in started))
        self.assertEqual(self.store.load(path).refresh_token, "new-rt")

    def test_changed_active_account_is_retried_under_its_own_lock(self):
        old = _expired_credential()
        other = _expired_credential(account_id="other", refresh_token="other-rt")
        scopes = []
        real_lock = auth_module._file_lock

        @contextlib.contextmanager
        def record_lock(path):
            scopes.append(path)
            with real_lock(path):
                yield

        with mock.patch.object(self.store, "get_active", side_effect=[old, other, other, other]), \
             mock.patch.object(auth_module, "_file_lock", side_effect=record_lock), \
             mock.patch.object(auth_module, "_post_form", return_value=_rotated_response()) as post:
            token, cred = self.store.get_valid_access_token()
        self.assertEqual(scopes, [self.store._credential_lock_path(old), self.store._credential_lock_path(other)])
        self.assertEqual(post.call_args.args[1]["refresh_token"], "other-rt")
        self.assertEqual((token, cred.account_id), ("new-at", "other"))

    def test_missing_refresh_token_is_checked_after_locked_reload(self):
        old = _expired_credential(refresh_token="")
        renewed = dataclasses.replace(old, access_token="renewed", expired="2999-01-01T00:00:00Z")
        with mock.patch.object(self.store, "get_active", side_effect=[old, renewed]), \
             mock.patch.object(auth_module, "_post_form") as post:
            token, cred = self.store.get_valid_access_token()
        self.assertEqual((token, cred), ("renewed", renewed))
        post.assert_not_called()


class TestInitConfigSecurity(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="cgg-init-security-")
        self.addCleanup(self.tmp.cleanup)
        self.config = os.path.join(self.tmp.name, "config.json")
        example = os.path.join(self.tmp.name, "config.example.json")
        with open(example, "w", encoding="utf-8") as fh:
            json.dump({"host": "127.0.0.1", "api_keys": []}, fh)
        patcher = mock.patch.multiple(init_config_module, HERE=self.tmp.name, CFG=self.config, EXAMPLE=example)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _run_init(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            init_config_module.main()
        return output.getvalue()

    def test_config_is_private_before_key_write_and_key_is_not_printed(self):
        real_mkstemp = tempfile.mkstemp
        real_dump = json.dump
        created = []

        def mkstemp(*args, **kwargs):
            fd, path = real_mkstemp(*args, **kwargs)
            self.assertEqual(stat.S_IMODE(os.fstat(fd).st_mode), 0o600)
            created.append(path)
            return fd, path

        def dump(data, fh, **kwargs):
            self.assertEqual(stat.S_IMODE(os.fstat(fh.fileno()).st_mode), 0o600)
            return real_dump(data, fh, **kwargs)

        old_umask = os.umask(0)
        try:
            with mock.patch.object(init_config_module.tempfile, "mkstemp", side_effect=mkstemp), \
                 mock.patch.object(init_config_module.json, "dump", side_effect=dump), \
                 mock.patch.object(init_config_module.secrets, "token_urlsafe", return_value="test-secret"):
                output = self._run_init()
        finally:
            os.umask(old_umask)
        self.assertEqual(len(created), 1)
        self.assertNotIn("test-secret", output)
        self.assertEqual(stat.S_IMODE(os.stat(self.config).st_mode), 0o600)
        with open(self.config, encoding="utf-8") as fh:
            self.assertEqual(json.load(fh)["api_keys"], ["test-secret"])
        self.assertFalse(any(name.endswith(".tmp") for name in os.listdir(self.tmp.name)))

    def test_existing_config_is_unchanged(self):
        with open(self.config, "w", encoding="utf-8") as fh:
            fh.write("existing config")
        with mock.patch.object(init_config_module.secrets, "token_urlsafe") as generate:
            self._run_init()
        generate.assert_not_called()
        with open(self.config, encoding="utf-8") as fh:
            self.assertEqual(fh.read(), "existing config")

    def test_initializer_losing_publication_race_does_not_overwrite_winner(self):
        real_link = os.link

        def competing_link(source, destination):
            with open(destination, "x", encoding="utf-8") as fh:
                fh.write("winning config")
            real_link(source, destination)

        with mock.patch.object(init_config_module.os, "link", side_effect=competing_link):
            output = self._run_init()
        self.assertIn("не перезаписываю", output)
        with open(self.config, encoding="utf-8") as fh:
            self.assertEqual(fh.read(), "winning config")
        self.assertFalse(any(name.endswith(".tmp") for name in os.listdir(self.tmp.name)))

    def test_dangling_config_symlink_is_not_followed(self):
        target = os.path.join(self.tmp.name, "missing-target")
        os.symlink(target, self.config)
        self._run_init()
        self.assertTrue(os.path.islink(self.config))
        self.assertFalse(os.path.exists(target))
        self.assertFalse(any(name.endswith(".tmp") for name in os.listdir(self.tmp.name)))

    def test_failed_initialization_does_not_publish_partial_config(self):
        def fail_dump(_data, fh, **_kwargs):
            fh.write("partial secret")
            raise OSError("simulated write failure")

        with mock.patch.object(init_config_module.json, "dump", side_effect=fail_dump):
            with self.assertRaisesRegex(OSError, "simulated write failure"):
                self._run_init()
        self.assertFalse(os.path.lexists(self.config))
        self.assertFalse(any(name.endswith(".tmp") for name in os.listdir(self.tmp.name)))


if __name__ == "__main__":
    unittest.main()
