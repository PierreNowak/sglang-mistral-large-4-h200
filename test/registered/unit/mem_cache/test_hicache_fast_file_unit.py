"""Unit tests for the HiCache ``fast_file`` storage backend.

Pure CPU tests: they exercise HiCacheFastFile and its LRUFileEvictor through
the public storage interface on a temp directory.
    uv run pytest test/registered/unit/mem_cache/test_hicache_fast_file_unit.py -v
"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

import os
import shutil
import tempfile
import threading
import time
import unittest
from unittest import mock

import torch

from sglang.srt.environ import envs
from sglang.srt.mem_cache.hicache_storage import (
    HiCacheFile,
    HiCacheStorageConfig,
    PoolName,
    PoolTransfer,
)
from sglang.srt.mem_cache.memory_pool_host import LogicalHostPool
from sglang.srt.mem_cache.pool_host.dsa import DSAIndexerPoolHost
from sglang.srt.mem_cache.pool_host.mha import MHATokenToKVPoolHost
from sglang.srt.mem_cache.pool_host.mla import MLATokenToKVPoolHost
from sglang.srt.mem_cache.storage.fast_file.fast_file_store import HiCacheFastFile
from sglang.srt.mem_cache.storage.fast_file.lru_file_evictor import (
    LRUFileEvictor,
)
from sglang.test.test_utils import CustomTestCase

STORE_LOGGER = "sglang.srt.mem_cache.storage.fast_file.fast_file_store"


def _t(n_bytes: int, fill: int = 0) -> torch.Tensor:
    return torch.full((n_bytes,), fill, dtype=torch.uint8)


class _FakePageFirstPool:
    """Page-first host pool stand-in: kv_buffer[k_or_v, token, byte]."""

    def __init__(self, *, size: int = 8, page_size: int = 2):
        self.layout = "page_first"
        self.page_size = page_size
        self.size = size
        self.dtype = torch.uint8
        self.size_per_token = 4
        self.kv_buffer = torch.zeros((2, size, self.size_per_token), dtype=torch.uint8)

    def get_page_buffer_meta(self, indices):
        ptrs = []
        sizes = []
        base = self.kv_buffer.data_ptr()
        value_offset = self.size * self.size_per_token
        page_bytes = self.page_size * self.size_per_token
        for index in indices[:: self.page_size].tolist():
            key_ptr = base + index * self.size_per_token
            ptrs.extend((key_ptr, key_ptr + value_offset))
            sizes.extend((page_bytes, page_bytes))
        return ptrs, sizes

    def get_data_page(self, index, flat=True):
        page = self.kv_buffer[:, index : index + self.page_size]
        return page.flatten() if flat else page

    def get_dummy_flat_data_page(self):
        return torch.zeros(
            (2, self.page_size, self.size_per_token), dtype=torch.uint8
        ).flatten()

    def set_from_flat_data_page(self, index, data_page):
        self.kv_buffer[:, index : index + self.page_size] = data_page.reshape(
            2, self.page_size, self.size_per_token
        )


class _FakeMLAPool(_FakePageFirstPool, MLATokenToKVPoolHost):
    """Lightweight CPU stand-in that satisfies isinstance(..., MLATokenToKVPoolHost)."""


class _FakeDSAIndexerPool(_FakePageFirstPool, DSAIndexerPoolHost):
    """Lightweight CPU stand-in that satisfies isinstance(..., DSAIndexerPoolHost)."""


class _FakeMHAPool(_FakePageFirstPool, MHATokenToKVPoolHost):
    """Lightweight CPU stand-in that satisfies isinstance(..., MHATokenToKVPoolHost)."""


def _make_config(
    *,
    tp_rank=0,
    tp_size=1,
    pp_rank=0,
    pp_size=1,
    attn_cp_rank=0,
    attn_cp_size=1,
    is_mla=False,
    model="testmodel",
    extra_config=None,
    enable_storage_metrics=False,
) -> HiCacheStorageConfig:
    return HiCacheStorageConfig(
        tp_rank=tp_rank,
        tp_size=tp_size,
        pp_rank=pp_rank,
        pp_size=pp_size,
        attn_cp_rank=attn_cp_rank,
        attn_cp_size=attn_cp_size,
        is_mla_model=is_mla,
        enable_storage_metrics=enable_storage_metrics,
        is_page_first_layout=True,
        model_name=model,
        extra_config=extra_config,
    )


class _BackendBuilder:
    """Build HiCacheFastFile backends in fresh temp dirs and close them later.

    Background eviction is off by default (``evict_high_watermark=1.0``) so
    accounting assertions are deterministic; tests opt in explicitly.
    """

    def __init__(self, base_tmp: str):
        self.base_tmp = base_tmp
        self.backends = []

    def __call__(
        self,
        *,
        max_size=None,
        min_free=None,
        evict_high_watermark=1.0,
        evict_low_watermark=None,
        preevict_interval_ms=100_000,
        evict_batch_size=None,
        read_workers=None,
        metadata_ttl=None,
        enable_metadata_cache=None,
        stale_temp_age_s=None,
        tp_rank=0,
        tp_size=1,
        is_mla=False,
        model="testmodel",
        subdir=None,
        enable_storage_metrics=False,
    ) -> HiCacheFastFile:
        directory = os.path.join(
            self.base_tmp, subdir or f"r{tp_rank}_t{tp_size}_{time.time_ns()}"
        )
        cfg = _make_config(
            tp_rank=tp_rank,
            tp_size=tp_size,
            is_mla=is_mla,
            model=model,
            enable_storage_metrics=enable_storage_metrics,
            extra_config={
                "max_size": max_size,
                "min_free_space": min_free,
                "evict_high_watermark": evict_high_watermark,
                "evict_low_watermark": evict_low_watermark,
                "preevict_interval_ms": preevict_interval_ms,
                "evict_batch_size": evict_batch_size,
                "read_workers": read_workers,
                "metadata_ttl": metadata_ttl,
                "enable_metadata_cache": enable_metadata_cache,
                "stale_temp_age_s": stale_temp_age_s,
            },
        )
        backend = HiCacheFastFile(cfg, file_path=directory)
        self.backends.append(backend)
        return backend

    def close_all(self):
        for backend in self.backends:
            backend.close()


class FastFileTestBase(CustomTestCase):
    def setUp(self):
        self.tmpdir = tempfile.mkdtemp(prefix="hicache_fast_file_unit_")
        self.make_backend = _BackendBuilder(self.tmpdir)
        # Keep the developer's shell from leaking file-backend settings in.
        self._env_overrides = [
            envs.SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR.override(None),
            envs.SGLANG_HICACHE_FILE_BACKEND_MAX_SIZE.override("0"),
            envs.SGLANG_HICACHE_FILE_BACKEND_MIN_FREE_SPACE.override("0"),
        ]
        for cm in self._env_overrides:
            cm.__enter__()

    def tearDown(self):
        self.make_backend.close_all()
        for cm in reversed(self._env_overrides):
            cm.__exit__(None, None, None)
        shutil.rmtree(self.tmpdir, ignore_errors=True)


class TestNamespaces(FastFileTestBase):
    def test_storage_root_follows_the_file_backend(self):
        """fast_file resolves its root exactly like ``file``: the storage-dir
        env var first, then the shared ``file_storage_path`` extra-config key."""
        env_root = os.path.join(self.tmpdir, "from-env")
        cfg_root = os.path.join(self.tmpdir, "from-config")
        with envs.SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR.override(env_root):
            from_env = HiCacheFastFile(
                _make_config(extra_config={"file_storage_path": cfg_root})
            )
        from_cfg = HiCacheFastFile(
            _make_config(extra_config={"file_storage_path": cfg_root})
        )
        self.make_backend.backends.extend((from_env, from_cfg))
        self.assertEqual(from_env.storage_root, env_root)
        self.assertEqual(from_cfg.storage_root, cfg_root)
        self.assertTrue(os.path.isdir(from_cfg.file_path))

    def test_host_pool_layouts_use_distinct_namespaces(self):
        """The same page hash is different bytes under another layout, page
        size or dtype, so those must never share files."""
        root = os.path.join(self.tmpdir, "layouts")
        page_first = HiCacheFastFile(
            _make_config(), _FakePageFirstPool(page_size=2), file_path=root
        )
        layer_first_pool = _FakePageFirstPool(page_size=2)
        layer_first_pool.layout = "layer_first"
        layer_first = HiCacheFastFile(_make_config(), layer_first_pool, file_path=root)
        other_page_size = HiCacheFastFile(
            _make_config(), _FakePageFirstPool(page_size=4), file_path=root
        )
        self.make_backend.backends.extend((page_first, layer_first, other_page_size))
        namespaces = {
            page_first.file_path,
            layer_first.file_path,
            other_page_size.file_path,
        }
        self.assertEqual(len(namespaces), 3)

    def test_mla_ranks_share_a_namespace_and_other_ranks_do_not(self):
        owner = self.make_backend(is_mla=True, tp_rank=0, tp_size=2, subdir="mla")
        peer = self.make_backend(is_mla=True, tp_rank=1, tp_size=2, subdir="mla")
        self.assertEqual(owner.file_path, peer.file_path)
        self.assertTrue(owner.set("shared", _t(50, fill=9)))
        self.assertTrue(torch.equal(peer.get("shared", _t(50)), _t(50, fill=9)))

        rank0 = self.make_backend(tp_rank=0, tp_size=4, subdir="sharded")
        rank3 = self.make_backend(tp_rank=3, tp_size=4, subdir="sharded")
        self.assertNotEqual(rank0.file_path, rank3.file_path)
        self.assertTrue(os.path.isdir(rank3.file_path))

    def test_clear_removes_only_the_current_namespace(self):
        """Model names that are suffixes of each other ("foo" / "bar_foo")
        share a key suffix; clear must be scoped by namespace, not suffix."""
        root = os.path.join(self.tmpdir, "shared-root")
        b = HiCacheFastFile(
            _make_config(
                model="foo",
                extra_config={
                    "max_size": "300",
                    "evict_high_watermark": 1.0,
                    "metadata_ttl": -1.0,
                    "enable_metadata_cache": True,
                },
            ),
            file_path=root,
        )
        other = HiCacheFastFile(_make_config(model="bar_foo"), file_path=root)
        self.make_backend.backends.extend((b, other))
        self.assertTrue(b.set("owned", _t(100)))
        self.assertTrue(other.set("other", _t(100, fill=7)))
        owned_temp = os.path.join(
            b.file_path, f"partial{b.config_suffix}.bin.tmp.1.2.partial"
        )
        other_temp = os.path.join(
            other.file_path, f"partial{other.config_suffix}.bin.tmp.1.2.partial"
        )
        unrelated = os.path.join(root, "notes.txt")
        for path in (owned_temp, other_temp, unrelated):
            with open(path, "wb") as file:
                file.write(b"data")

        self.assertTrue(b.clear())

        self.assertFalse(os.path.exists(b._page_path(b._get_suffixed_key("owned"))))
        self.assertFalse(os.path.exists(owned_temp))
        self.assertTrue(
            os.path.exists(other._page_path(other._get_suffixed_key("other")))
        )
        self.assertTrue(os.path.exists(other_temp))
        self.assertTrue(os.path.exists(unrelated))
        self.assertTrue(torch.equal(other.get("other", _t(100)), _t(100, fill=7)))
        self.assertEqual(b._evictor.snapshot()["entries"], 0)
        self.assertEqual(b._evictor.snapshot()["total_bytes"], 0)
        self.assertFalse(b.metadata_cache.contains(b._get_suffixed_key("owned")))

    def test_clear_reports_partial_failure(self):
        b = self.make_backend(max_size="300")
        with mock.patch.object(b._evictor, "clear_storage", return_value=False):
            self.assertFalse(b.clear())

    def test_startup_removes_only_stale_temp_files_for_this_namespace(self):
        directory = os.path.join(self.tmpdir, "crash-recovery")
        config = _make_config(extra_config={"stale_temp_age_s": 10})
        namespace = os.path.join(
            directory, HiCacheFastFile._namespace_name(config, None)
        )
        os.makedirs(namespace)
        suffix = "_testmodel_0_1"
        stale_path = os.path.join(namespace, f"stale{suffix}.bin.tmp.1.2.old")
        fresh_path = os.path.join(namespace, f"fresh{suffix}.bin.tmp.1.2.new")
        other_namespace = os.path.join(directory, "namespace-other")
        os.makedirs(other_namespace)
        other_path = os.path.join(
            other_namespace, "other_othermodel_0_1.bin.tmp.1.2.old"
        )
        for path in (stale_path, fresh_path, other_path):
            with open(path, "wb") as file:
                file.write(b"x" * 32)
        old_time = time.time() - 100
        os.utime(stale_path, (old_time, old_time))
        os.utime(other_path, (old_time, old_time))

        backend = HiCacheFastFile(config, file_path=directory)
        self.make_backend.backends.append(backend)

        self.assertFalse(os.path.exists(stale_path))
        self.assertTrue(os.path.exists(fresh_path))
        self.assertTrue(os.path.exists(other_path))


class TestFormatCompatibility(FastFileTestBase):
    def test_pages_are_interchangeable_with_the_reference_backend(self):
        fast = self.make_backend()
        reference = HiCacheFile(_make_config(), file_path=fast.file_path)
        self.assertEqual(fast.config_suffix, reference.config_suffix)

        first = _t(128, fill=3)
        second = _t(128, fill=7)
        self.assertTrue(reference.set("from-reference", first))
        self.assertTrue(torch.equal(fast.get("from-reference", _t(128)), first))
        self.assertTrue(fast.set("from-fast", second))
        self.assertTrue(torch.equal(reference.get("from-fast", _t(128)), second))

    def test_direct_read_accepts_pages_written_by_the_staged_path(self):
        """The iovec order of a direct transfer must equal the flat page order,
        otherwise staged writers and direct readers disagree on the bytes."""
        b = self.make_backend()
        page = torch.arange(16, dtype=torch.uint8)
        self.assertTrue(b.set("legacy", page))

        pool = _FakePageFirstPool()
        b.register_mem_pool_host(pool)
        self.assertEqual(b.batch_get_v1(["legacy"], torch.tensor([6, 7])), [True])
        self.assertTrue(torch.equal(pool.kv_buffer[:, 6:8].flatten(), page))


class TestDirectIO(FastFileTestBase):
    def _no_staging(self, pool):
        return (
            mock.patch.object(
                pool, "get_data_page", side_effect=AssertionError("staging copy used")
            ),
            mock.patch.object(
                pool,
                "get_dummy_flat_data_page",
                side_effect=AssertionError("staging allocation used"),
            ),
        )

    def test_v1_reads_and_writes_the_registered_pool_in_place(self):
        b = self.make_backend(read_workers=2)
        pool = _FakePageFirstPool()
        b.register_mem_pool_host(pool)
        self.assertTrue(b._pool_direct_io[PoolName.KV])

        indices = torch.tensor([0, 1, 4, 5])
        pool.kv_buffer[:, 0:2] = torch.arange(16, dtype=torch.uint8).reshape(2, 2, 4)
        pool.kv_buffer[:, 4:6] = torch.arange(16, 32, dtype=torch.uint8).reshape(
            2, 2, 4
        )
        expected_first = pool.kv_buffer[:, 0:2].clone()
        expected_second = pool.kv_buffer[:, 4:6].clone()
        no_page, no_dummy = self._no_staging(pool)
        with no_page, no_dummy:
            self.assertEqual(b.batch_set_v1(["a", "b"], indices), [True, True])
            with open(b._page_path(b._get_suffixed_key("a")), "rb") as file:
                self.assertEqual(
                    file.read(), expected_first.flatten().numpy().tobytes()
                )
            pool.kv_buffer.zero_()
            self.assertEqual(b.batch_get_v1(["a", "b"], indices), [True, True])
        self.assertTrue(torch.equal(pool.kv_buffer[:, 0:2], expected_first))
        self.assertTrue(torch.equal(pool.kv_buffer[:, 4:6], expected_second))

    def test_missing_vectored_io_falls_back_to_staging(self):
        b = self.make_backend()
        b._vector_io_supported = False
        pool = _FakePageFirstPool()
        b.register_mem_pool_host(pool)
        self.assertFalse(b._pool_direct_io[PoolName.KV])

        indices = torch.tensor([0, 1])
        pool.kv_buffer[:, 0:2].fill_(9)
        self.assertEqual(b.batch_set_v1(["page"], indices), [True])
        pool.kv_buffer.zero_()
        self.assertEqual(b.batch_get_v1(["page"], indices), [True])
        self.assertTrue(torch.all(pool.kv_buffer[:, 0:2] == 9))

    def test_v2_uses_direct_io_for_a_registered_sidecar_pool(self):
        b = self.make_backend(read_workers=2)
        pool = _FakePageFirstPool()
        b.register_mem_host_pool_v2(pool, PoolName.DRAFT)
        indices = torch.tensor([2, 3])
        pool.kv_buffer[:, 2:4] = torch.arange(16, dtype=torch.uint8).reshape(2, 2, 4)
        expected = pool.kv_buffer[:, 2:4].clone()
        transfer = PoolTransfer(
            name=PoolName.DRAFT, host_indices=indices, keys=["page"]
        )
        no_page, no_dummy = self._no_staging(pool)
        with no_page, no_dummy:
            self.assertEqual(b.batch_set_v2([transfer]), {PoolName.DRAFT: [True]})
            pool.kv_buffer[:, 2:4].zero_()
            self.assertEqual(b.batch_get_v2([transfer]), {PoolName.DRAFT: [True]})
        self.assertTrue(torch.equal(pool.kv_buffer[:, 2:4], expected))

    def test_non_page_first_pool_uses_the_staged_path(self):
        b = self.make_backend()
        pool = _FakePageFirstPool()
        pool.layout = "layer_first"
        with mock.patch.object(
            pool, "get_page_buffer_meta", side_effect=AssertionError("direct path used")
        ):
            b.register_mem_pool_host(pool)
            indices = torch.tensor([0, 1])
            pool.kv_buffer[:, 0:2].fill_(7)
            self.assertEqual(b.batch_set_v1(["a"], indices), [True])
            pool.kv_buffer.zero_()
            self.assertEqual(b.batch_get_v1(["a"], indices), [True])
        self.assertTrue(torch.all(pool.kv_buffer[:, 0:2] == 7))

    def test_logical_anchor_pool_round_trips_empty_marker_pages(self):
        """A logical (buffer-less) KV anchor stores zero-byte pages whose
        presence gates the sidecars; no special casing may break that."""
        b = self.make_backend(read_workers=2)
        b.register_mem_pool_host(
            LogicalHostPool(size=4, page_size=2, layout="page_first")
        )
        self.assertFalse(b._pool_direct_io[PoolName.KV])

        keys = ["a", "b"]
        indices = torch.arange(4)
        self.assertEqual(b.batch_set_v1(keys, indices), [True, True])
        for key in keys:
            self.assertEqual(os.path.getsize(b._page_path(b._get_suffixed_key(key))), 0)
        self.assertEqual(b.batch_get_v1(keys, indices), [True, True])
        os.remove(b._page_path(b._get_suffixed_key("b")))
        self.assertEqual(b.batch_get_v1(keys, indices), [True, False])

    def test_invalid_page_buffer_metadata_fails_the_batch_without_raising(self):
        """Storage I/O runs on controller threads that never catch; a bad pool
        must produce a failed batch, not an exception."""
        b = self.make_backend()
        pool = _FakePageFirstPool()
        b.register_mem_pool_host(pool)
        indices = torch.tensor([0, 1, 2, 3])
        with mock.patch.object(
            pool, "get_page_buffer_meta", return_value=([1, 2, 3], [8, 8, 8])
        ):
            self.assertEqual(b.batch_set_v1(["a", "b"], indices), [False, False])
            self.assertEqual(b.batch_get_v1(["a", "b"], indices), [False, False])
        self.assertEqual(
            b.batch_get_v1(["a", "b"], torch.tensor([0, 1])), [False, False]
        )

    def test_rank_sharded_sidecars_register_and_use_rank_keys_under_replicated_kv(self):
        self.assertTrue(HiCacheFile.rank_keyed_mha_drafts)
        self.assertTrue(HiCacheFastFile.rank_keyed_mha_drafts)

        cases = [
            (True, 2, PoolName.MAMBA, _FakePageFirstPool, True),
            (True, 2, PoolName.DRAFT, _FakeMHAPool, True),
            (True, 2, PoolName.DRAFT_SWA, _FakeMHAPool, True),
            (True, 2, PoolName.DRAFT, _FakeMLAPool, False),
            (True, 2, PoolName.INDEXER, _FakeDSAIndexerPool, False),
            (True, 1, PoolName.MAMBA, _FakePageFirstPool, True),
            (False, 2, PoolName.MAMBA, _FakePageFirstPool, True),
        ]
        for is_mla, tp_size, pool_name, pool_cls, expect_tp_suffix in cases:
            with self.subTest(
                is_mla=is_mla,
                tp_size=tp_size,
                pool=pool_name,
                pool_cls=pool_cls.__name__,
            ):
                b = self.make_backend(is_mla=is_mla, tp_rank=0, tp_size=tp_size)
                b.register_mem_host_pool_v2(pool_cls(), pool_name)
                self.assertIn(pool_name, b.registered_pools)
                expected_suffix = (
                    b.tp_config_suffix if expect_tp_suffix else b.config_suffix
                )
                self.assertEqual(
                    b._get_component_key("page", pool_name),
                    f"page.{pool_name}{expected_suffix}",
                )

    def test_bounded_eviction_with_side_pools_warns_but_registers(self):
        b = self.make_backend(max_size="1Mi")
        with self.assertLogs(STORE_LOGGER, level="WARNING") as logs:
            b.register_mem_host_pool_v2(_FakePageFirstPool(), PoolName.SWA)
            b.register_mem_host_pool_v2(_FakePageFirstPool(), PoolName.DRAFT)
        self.assertEqual(
            sum("independently" in line for line in logs.output), 1, logs.output
        )
        self.assertIn(PoolName.SWA, b.registered_pools)


class TestParallelReads(FastFileTestBase):
    def test_batch_get_runs_concurrently_and_preserves_order(self):
        serial = self.make_backend()
        self.assertIsNone(serial._read_executor)

        b = self.make_backend(read_workers=4)
        self.assertIsNotNone(b._read_executor)
        keys = [f"k{i}" for i in range(8)]
        values = [_t(4096, fill=i) for i in range(len(keys))]
        self.assertTrue(b.batch_set(keys, values))

        thread_ids = set()
        thread_ids_lock = threading.Lock()
        original_get = b.get

        def tracked_get(key, target_location, target_sizes=None):
            with thread_ids_lock:
                thread_ids.add(threading.get_ident())
            time.sleep(0.01)
            return original_get(key, target_location, target_sizes)

        with mock.patch.object(b, "get", side_effect=tracked_get):
            results = b.batch_get(keys, [_t(4096) for _ in keys])

        self.assertGreaterEqual(len(thread_ids), 2)
        for result, expected in zip(results, values):
            self.assertTrue(torch.equal(result, expected))

    def test_parallel_map_drains_workers_before_propagating_an_error(self):
        """A worker still writing into a caller-owned buffer after the batch
        returned would corrupt host memory; every task must finish first."""
        b = self.make_backend(read_workers=2)
        slow_started = threading.Event()
        release_slow = threading.Event()
        bad_raised = threading.Event()
        slow_finished = threading.Event()
        batch_done = threading.Event()
        errors = []

        def read(key):
            if key == "bad":
                self.assertTrue(slow_started.wait(timeout=5))
                bad_raised.set()
                raise RuntimeError("injected read failure")
            slow_started.set()
            self.assertTrue(release_slow.wait(timeout=5))
            slow_finished.set()
            return True

        def run_batch():
            try:
                b._parallel_map(read, ["bad", "slow"])
            except Exception as exc:
                errors.append(exc)
            finally:
                batch_done.set()

        caller = threading.Thread(target=run_batch)
        caller.start()
        try:
            self.assertTrue(bad_raised.wait(timeout=5))
            self.assertFalse(batch_done.wait(timeout=0.1))
            self.assertFalse(slow_finished.is_set())
        finally:
            release_slow.set()
        caller.join(timeout=5)

        self.assertFalse(caller.is_alive())
        self.assertTrue(slow_finished.is_set())
        self.assertEqual(len(errors), 1)
        self.assertIsInstance(errors[0], RuntimeError)

    def test_invalid_config_is_rejected_before_any_thread_starts(self):
        cases = [
            ({"read_workers": 0}, "read_workers"),
            ({"max_size": "100", "stale_temp_age_s": -1}, "stale_temp_age_s"),
            (
                {
                    "max_size": "100",
                    "evict_high_watermark": 0.5,
                    "evict_low_watermark": 0.9,
                },
                "evict_low_watermark",
            ),
        ]
        for extra, message in cases:
            with self.subTest(extra=extra):
                with mock.patch("threading.Thread.start") as start:
                    with self.assertRaisesRegex(ValueError, message):
                        HiCacheFastFile(
                            _make_config(extra_config=extra),
                            file_path=os.path.join(self.tmpdir, "invalid"),
                        )
                start.assert_not_called()


class TestCapEviction(FastFileTestBase):
    def test_external_delete_drops_stale_accounting_on_read(self):
        b = self.make_backend(max_size="200")
        self.assertTrue(b.set("a", _t(100)))
        os.remove(b._page_path(b._get_suffixed_key("a")))

        self.assertIsNone(b.get("a", _t(100)))

        snapshot = b._evictor.snapshot()
        self.assertEqual(snapshot["entries"], 0)
        self.assertEqual(snapshot["total_bytes"], 0)

    def test_wrong_sized_page_is_a_miss_and_is_removed(self):
        for target_bytes in (200, 50):
            with self.subTest(target_bytes=target_bytes):
                b = self.make_backend(max_size="200")
                self.assertTrue(b.set("a", _t(100)))

                self.assertIsNone(b.get("a", _t(target_bytes)))

                self.assertEqual(b._evictor.snapshot()["entries"], 0)
                self.assertFalse(os.path.exists(b._page_path(b._get_suffixed_key("a"))))

    def test_set_replaces_a_wrong_sized_existing_page(self):
        b = self.make_backend(max_size="200")
        self.assertTrue(b.set("a", _t(100, fill=1)))
        with open(b._page_path(b._get_suffixed_key("a")), "wb") as file:
            file.write(b"x" * 50)

        self.assertTrue(b.set("a", _t(100, fill=2)))

        self.assertTrue(torch.all(b.get("a", _t(100)) == 2))
        snapshot = b._evictor.snapshot()
        self.assertEqual(snapshot["entries"], 1)
        self.assertEqual(snapshot["total_bytes"], 100)

    def test_transient_read_error_keeps_the_page(self):
        b = self.make_backend(max_size="200")
        self.assertTrue(b.set("a", _t(100, fill=4)))

        with mock.patch.object(b, "_readv_exact", side_effect=OSError("injected")):
            self.assertIsNone(b.get("a", _t(100)))

        self.assertTrue(os.path.exists(b._page_path(b._get_suffixed_key("a"))))
        self.assertEqual(b._evictor.snapshot()["entries"], 1)
        self.assertTrue(torch.all(b.get("a", _t(100)) == 4))

    def test_pending_reservation_blocks_eviction_and_competing_admission(self):
        b = self.make_backend(max_size="100")
        pending = b._get_suffixed_key("A")
        with b._evictor._lock:
            b._evictor._lru[pending] = 60
            b._evictor._pending_writes.add(pending)
            b._evictor._total_bytes = 60

        self.assertFalse(b.set("B", _t(60)))
        self.assertIn(pending, b._evictor._lru)
        self.assertIn(pending, b._evictor._pending_writes)
        self.assertEqual(b._evictor.snapshot()["total_bytes"], 60)

    def test_same_key_writes_are_serialized_and_deduplicated(self):
        b = self.make_backend(max_size="1000")
        first_in_write = threading.Event()
        release_first = threading.Event()
        original_writev = b._writev_exact
        call_count = 0
        call_count_lock = threading.Lock()
        outcomes = {}

        def blocked_write(fd, buffers):
            nonlocal call_count
            with call_count_lock:
                call_count += 1
                call = call_count
            if call == 1:
                first_in_write.set()
                self.assertTrue(release_first.wait(timeout=5))
            else:
                raise OSError("second physical write should not run")
            return original_writev(fd, buffers)

        with mock.patch.object(b, "_writev_exact", side_effect=blocked_write):
            first = threading.Thread(
                target=lambda: outcomes.setdefault(
                    "first", b.set("same", _t(100, fill=1))
                )
            )
            second = threading.Thread(
                target=lambda: outcomes.setdefault(
                    "second", b.set("same", _t(100, fill=2))
                )
            )
            first.start()
            self.assertTrue(first_in_write.wait(timeout=5))
            second.start()
            time.sleep(0.1)
            release_first.set()
            first.join(timeout=5)
            second.join(timeout=5)

        self.assertFalse(first.is_alive() or second.is_alive())
        self.assertTrue(outcomes["first"] and outcomes["second"])
        self.assertEqual(call_count, 1)
        self.assertTrue(torch.all(b.get("same", _t(100)) == 1))
        snapshot = b._evictor.snapshot()
        self.assertEqual(snapshot["entries"], 1)
        self.assertEqual(snapshot["pending_writes"], 0)
        self.assertFalse(any(".tmp." in name for name in os.listdir(b.file_path)))

    def test_missing_read_does_not_discard_a_pending_write(self):
        b = self.make_backend(max_size="200")
        write_started = threading.Event()
        release_write = threading.Event()
        original_writev = b._writev_exact
        outcomes = {}

        def blocked_write(fd, buffers):
            write_started.set()
            self.assertTrue(release_write.wait(timeout=5))
            return original_writev(fd, buffers)

        with mock.patch.object(b, "_writev_exact", side_effect=blocked_write):
            writer = threading.Thread(
                target=lambda: outcomes.setdefault("write", b.set("a", _t(100)))
            )
            writer.start()
            self.assertTrue(write_started.wait(timeout=5))
            try:
                self.assertIsNone(b.get("a", _t(100)))
                snapshot = b._evictor.snapshot()
                self.assertEqual(snapshot["entries"], 1)
                self.assertEqual(snapshot["total_bytes"], 100)
                self.assertEqual(snapshot["pending_writes"], 1)
            finally:
                release_write.set()
            writer.join(timeout=5)

        self.assertTrue(outcomes["write"])
        self.assertIsNotNone(b.get("a", _t(100)))
        self.assertEqual(b._evictor.snapshot()["pending_writes"], 0)


class TestMinFreeSpace(FastFileTestBase):
    def test_missing_filesystem_statistics_fail_closed(self):
        with mock.patch.object(LRUFileEvictor, "_fs_stats", return_value=None):
            with self.assertRaisesRegex(OSError, "cannot enforce min_free_space"):
                self.make_backend(min_free="100")

        b = self.make_backend(min_free="100")
        with mock.patch.object(b._evictor, "_fs_stats", return_value=None):
            self.assertFalse(b.set("nope", _t(100)))
        self.assertFalse(b.exists("nope"))


class TestMLAOwnerGating(FastFileTestBase):
    def test_only_rank_zero_evicts_and_creates_files_for_replicated_kv(self):
        owner = self.make_backend(max_size="200", is_mla=True, tp_rank=0, tp_size=2)
        self.assertTrue(owner._evictor.is_storage_owner)
        self.assertTrue(owner._evictor.enabled)

        peer = self.make_backend(max_size="200", is_mla=True, tp_rank=1, tp_size=2)
        self.assertFalse(peer._evictor.is_storage_owner)
        self.assertFalse(peer._evictor.enabled)
        self.assertFalse(peer.set("a", _t(50)))
        self.assertFalse(peer.exists("a"))
        with open(peer._page_path(peer._get_suffixed_key("a")), "wb") as f:
            f.write(b"x" * 50)
        self.assertTrue(peer.set("a", _t(50)), "an existing page is still accepted")
        self.assertEqual(peer._evictor.snapshot()["entries"], 0)

        # Legacy direct LRUFileEvictor callers without rank_suffixes keep old
        # rank-0-only ownership behavior.
        legacy_dir = os.path.join(self.tmpdir, "legacy-evictor")
        os.makedirs(legacy_dir)
        legacy_peer = LRUFileEvictor(
            legacy_dir,
            "_testmodel",
            tp_rank=1,
            is_mla_model=True,
            extra_config={"max_size": "200", "evict_high_watermark": 1.0},
        )
        try:
            self.assertFalse(legacy_peer.is_storage_owner)
            self.assertFalse(legacy_peer.enabled)
            self.assertFalse(legacy_peer.reserve("a_testmodel", 50, key="a"))
        finally:
            legacy_peer.close()

        sharded = self.make_backend(max_size="200", tp_rank=3, tp_size=4)
        self.assertTrue(sharded._evictor.enabled)


class TestMLARankShardedSidecars(FastFileTestBase):
    def _register_mla_with_sidecars(
        self, backend: HiCacheFile, *, layout: str = "page_first", size: int = 8
    ):
        kv_pool = _FakeMLAPool(size=size, page_size=2)
        indexer_pool = _FakeDSAIndexerPool(size=size, page_size=2)
        draft_pool = _FakeMHAPool(size=size, page_size=2)
        for pool in (kv_pool, indexer_pool, draft_pool):
            pool.layout = layout
        backend.register_mem_pool_host(kv_pool)
        backend.register_mem_host_pool_v2(kv_pool, PoolName.KV)
        backend.register_mem_host_pool_v2(indexer_pool, PoolName.INDEXER)
        backend.register_mem_host_pool_v2(draft_pool, PoolName.DRAFT)
        return kv_pool, indexer_pool, draft_pool

    def test_should_backup_elects_all_ranks_for_mha_draft_only(self):
        from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
            HybridCacheController,
        )

        cfg = _make_config(is_mla=True, tp_rank=1, tp_size=4)
        backend = self.make_backend(is_mla=True, tp_rank=1, tp_size=4, subdir="backup")
        kv_pool, indexer_pool, draft_pool = self._register_mla_with_sidecars(backend)
        draft_swa_pool = _FakeMHAPool(size=8, page_size=2)
        backend.register_mem_host_pool_v2(draft_swa_pool, PoolName.DRAFT_SWA)

        class _Entry:
            def __init__(self, host_pool):
                self.host_pool = host_pool

        class _PoolGroup:
            def __init__(self, entry_map):
                self.entry_map = entry_map

        cc = HybridCacheController.__new__(HybridCacheController)
        cc.storage_config = cfg
        cc.storage_backend_type = "fast_file"
        cc.storage_backend = backend
        cc.mem_pool_host = _PoolGroup(
            {
                PoolName.KV: _Entry(kv_pool),
                PoolName.INDEXER: _Entry(indexer_pool),
                PoolName.DRAFT: _Entry(draft_pool),
                PoolName.DRAFT_SWA: _Entry(draft_swa_pool),
            }
        )
        self.assertTrue(cc.backup_skip)
        self.assertFalse(cc.should_backup(PoolTransfer(name=PoolName.KV)))
        self.assertFalse(cc.should_backup(PoolTransfer(name=PoolName.INDEXER)))
        self.assertTrue(cc.should_backup(PoolTransfer(name=PoolName.DRAFT)))
        self.assertTrue(cc.should_backup(PoolTransfer(name=PoolName.DRAFT_SWA)))
        self.assertTrue(cc.should_backup(PoolTransfer(name=PoolName.MAMBA)))

        # MLA draft pool remains TP0-only.
        cc.mem_pool_host.entry_map[PoolName.DRAFT] = _Entry(_FakeMLAPool())
        self.assertFalse(cc.should_backup(PoolTransfer(name=PoolName.DRAFT)))

    def test_shared_kv_indexer_and_distinct_mha_draft_direct_and_staged(self):
        for layout, expect_direct in (("page_first", True), ("layer_first", False)):
            with self.subTest(layout=layout):
                subdir = f"mla_sidecars_{layout}"
                r0 = self.make_backend(
                    is_mla=True, tp_rank=0, tp_size=4, read_workers=2, subdir=subdir
                )
                r1 = self.make_backend(
                    is_mla=True, tp_rank=1, tp_size=4, read_workers=2, subdir=subdir
                )
                self.assertEqual(r0.file_path, r1.file_path)

                kv0, idx0, dr0 = self._register_mla_with_sidecars(r0, layout=layout)
                kv1, idx1, dr1 = self._register_mla_with_sidecars(r1, layout=layout)
                for backend in (r0, r1):
                    for pool_name in (PoolName.KV, PoolName.INDEXER, PoolName.DRAFT):
                        self.assertEqual(
                            backend._pool_direct_io[pool_name], expect_direct
                        )

                indices = torch.tensor([0, 1, 2, 3])
                kv0.kv_buffer[:, 0:4] = torch.arange(32, dtype=torch.uint8).reshape(
                    2, 4, 4
                )
                idx0.kv_buffer[:, 0:4] = (
                    torch.arange(32, dtype=torch.uint8).reshape(2, 4, 4) + 50
                )
                dr0.kv_buffer[:, 0:4] = (
                    torch.arange(32, dtype=torch.uint8).reshape(2, 4, 4) + 100
                )
                dr1.kv_buffer[:, 0:4] = (
                    torch.arange(32, dtype=torch.uint8).reshape(2, 4, 4) + 180
                )
                exp_kv = kv0.kv_buffer[:, 0:4].clone()
                exp_idx = idx0.kv_buffer[:, 0:4].clone()
                exp_dr0 = dr0.kv_buffer[:, 0:4].clone()
                exp_dr1 = dr1.kv_buffer[:, 0:4].clone()

                keys = ["p0", "p1"]
                r0_transfers = [
                    PoolTransfer(name=PoolName.KV, host_indices=indices, keys=keys),
                    PoolTransfer(
                        name=PoolName.INDEXER, host_indices=indices, keys=keys
                    ),
                    PoolTransfer(name=PoolName.DRAFT, host_indices=indices, keys=keys),
                ]
                r1_draft_only = [
                    PoolTransfer(name=PoolName.DRAFT, host_indices=indices, keys=keys),
                ]
                self.assertEqual(
                    r0.batch_set_v2(r0_transfers),
                    {
                        PoolName.KV: [True, True],
                        PoolName.INDEXER: [True, True],
                        PoolName.DRAFT: [True, True],
                    },
                )
                self.assertEqual(
                    r1.batch_set_v2(r1_draft_only),
                    {PoolName.DRAFT: [True, True]},
                )

                # Verify shared vs per-rank filenames on disk.
                for key in keys:
                    self.assertTrue(
                        os.path.exists(r0._page_path(f"{key}{r0.config_suffix}"))
                    )
                    self.assertTrue(
                        os.path.exists(
                            r0._page_path(f"{key}.indexer{r0.config_suffix}")
                        )
                    )
                    self.assertTrue(
                        os.path.exists(
                            r0._page_path(f"{key}.draft{r0.tp_config_suffix}")
                        )
                    )
                    self.assertTrue(
                        os.path.exists(
                            r1._page_path(f"{key}.draft{r1.tp_config_suffix}")
                        )
                    )

                # Both ranks read back shared KV + INDEXER and distinct DRAFT.
                for pool in (kv0, idx0, dr0, kv1, idx1, dr1):
                    pool.kv_buffer.zero_()

                r1_transfers = [
                    PoolTransfer(name=PoolName.KV, host_indices=indices, keys=keys),
                    PoolTransfer(
                        name=PoolName.INDEXER, host_indices=indices, keys=keys
                    ),
                    PoolTransfer(name=PoolName.DRAFT, host_indices=indices, keys=keys),
                ]
                if expect_direct:
                    with (
                        mock.patch.object(
                            dr1,
                            "get_dummy_flat_data_page",
                            side_effect=AssertionError("staging allocation used"),
                        ),
                        mock.patch.object(
                            kv1,
                            "get_dummy_flat_data_page",
                            side_effect=AssertionError("staging allocation used"),
                        ),
                    ):
                        self.assertEqual(
                            r1.batch_get_v2(r1_transfers),
                            {
                                PoolName.KV: [True, True],
                                PoolName.INDEXER: [True, True],
                                PoolName.DRAFT: [True, True],
                            },
                        )
                else:
                    self.assertEqual(
                        r1.batch_get_v2(r1_transfers),
                        {
                            PoolName.KV: [True, True],
                            PoolName.INDEXER: [True, True],
                            PoolName.DRAFT: [True, True],
                        },
                    )
                self.assertEqual(
                    r0.batch_get_v2(r0_transfers),
                    {
                        PoolName.KV: [True, True],
                        PoolName.INDEXER: [True, True],
                        PoolName.DRAFT: [True, True],
                    },
                )

                self.assertTrue(torch.equal(kv0.kv_buffer[:, 0:4], exp_kv))
                self.assertTrue(torch.equal(kv1.kv_buffer[:, 0:4], exp_kv))
                self.assertTrue(torch.equal(idx0.kv_buffer[:, 0:4], exp_idx))
                self.assertTrue(torch.equal(idx1.kv_buffer[:, 0:4], exp_idx))
                self.assertTrue(torch.equal(dr0.kv_buffer[:, 0:4], exp_dr0))
                self.assertTrue(torch.equal(dr1.kv_buffer[:, 0:4], exp_dr1))

    def test_reference_hicache_file_rank_sharded_mha_draft(self):
        storage_dir = os.path.join(self.tmpdir, "ref-file-mla-draft")
        r0 = HiCacheFile(
            _make_config(is_mla=True, tp_rank=0, tp_size=2), file_path=storage_dir
        )
        r1 = HiCacheFile(
            _make_config(is_mla=True, tp_rank=1, tp_size=2), file_path=storage_dir
        )
        kv0, idx0, dr0 = self._register_mla_with_sidecars(r0)
        kv1, idx1, dr1 = self._register_mla_with_sidecars(r1)
        indices = torch.tensor([0, 1])
        kv0.kv_buffer[:, 0:2].fill_(11)
        idx0.kv_buffer[:, 0:2].fill_(22)
        dr0.kv_buffer[:, 0:2].fill_(33)
        dr1.kv_buffer[:, 0:2].fill_(44)

        self.assertEqual(
            r0.batch_set_v2(
                [
                    PoolTransfer(name=PoolName.KV, host_indices=indices, keys=["p0"]),
                    PoolTransfer(
                        name=PoolName.INDEXER, host_indices=indices, keys=["p0"]
                    ),
                    PoolTransfer(
                        name=PoolName.DRAFT, host_indices=indices, keys=["p0"]
                    ),
                ]
            ),
            {PoolName.KV: [True], PoolName.INDEXER: [True], PoolName.DRAFT: [True]},
        )
        self.assertEqual(
            r1.batch_set_v2(
                [PoolTransfer(name=PoolName.DRAFT, host_indices=indices, keys=["p0"])]
            ),
            {PoolName.DRAFT: [True]},
        )

        for pool in (kv0, idx0, dr0, kv1, idx1, dr1):
            pool.kv_buffer.zero_()
        for backend in (r0, r1):
            self.assertEqual(
                backend.batch_get_v2(
                    [
                        PoolTransfer(
                            name=PoolName.KV, host_indices=indices, keys=["p0"]
                        ),
                        PoolTransfer(
                            name=PoolName.INDEXER, host_indices=indices, keys=["p0"]
                        ),
                        PoolTransfer(
                            name=PoolName.DRAFT, host_indices=indices, keys=["p0"]
                        ),
                    ]
                ),
                {PoolName.KV: [True], PoolName.INDEXER: [True], PoolName.DRAFT: [True]},
            )
        self.assertTrue(torch.all(kv1.kv_buffer[:, 0:2] == 11))
        self.assertTrue(torch.all(idx1.kv_buffer[:, 0:2] == 22))
        self.assertTrue(torch.all(dr0.kv_buffer[:, 0:2] == 33))
        self.assertTrue(torch.all(dr1.kv_buffer[:, 0:2] == 44))

    def test_batch_exists_v2_detects_missing_rank1_draft_independently(self):
        subdir = "mla_exists_v2"
        r0 = self.make_backend(is_mla=True, tp_rank=0, tp_size=2, subdir=subdir)
        r1 = self.make_backend(is_mla=True, tp_rank=1, tp_size=2, subdir=subdir)
        kv0, idx0, dr0 = self._register_mla_with_sidecars(r0)
        _, _, dr1 = self._register_mla_with_sidecars(r1)

        indices = torch.tensor([0, 1, 2, 3])
        kv0.kv_buffer[:, 0:4].fill_(1)
        idx0.kv_buffer[:, 0:4].fill_(2)
        dr0.kv_buffer[:, 0:4].fill_(3)
        dr1.kv_buffer[:, 0:4].fill_(4)

        keys = ["k0", "k1"]
        self.assertEqual(
            r0.batch_set_v2(
                [
                    PoolTransfer(name=PoolName.KV, host_indices=indices, keys=keys),
                    PoolTransfer(
                        name=PoolName.INDEXER, host_indices=indices, keys=keys
                    ),
                    PoolTransfer(name=PoolName.DRAFT, host_indices=indices, keys=keys),
                ]
            ),
            {
                PoolName.KV: [True, True],
                PoolName.INDEXER: [True, True],
                PoolName.DRAFT: [True, True],
            },
        )

        probe_transfers = [
            PoolTransfer(name=PoolName.INDEXER),
            PoolTransfer(name=PoolName.DRAFT),
        ]
        res0 = r0.batch_exists_v2(keys, probe_transfers)
        self.assertEqual(res0.kv_hit_pages, 2)
        self.assertEqual(res0.extra_pool_hit_pages[PoolName.DRAFT], 2)

        # Rank 1 has no DRAFT pages yet, even though KV & INDEXER are present.
        res1_empty = r1.batch_exists_v2(keys, probe_transfers)
        self.assertEqual(res1_empty.kv_hit_pages, 0)
        self.assertEqual(res1_empty.extra_pool_hit_pages[PoolName.KV], 2)
        self.assertEqual(res1_empty.extra_pool_hit_pages[PoolName.INDEXER], 2)
        self.assertNotIn(PoolName.DRAFT, res1_empty.extra_pool_hit_pages)

        # Rank 1 writes only k0's DRAFT shard.
        self.assertEqual(
            r1.batch_set_v2(
                [
                    PoolTransfer(
                        name=PoolName.DRAFT,
                        host_indices=torch.tensor([0, 1]),
                        keys=["k0"],
                    )
                ]
            ),
            {PoolName.DRAFT: [True]},
        )
        res1_partial = r1.batch_exists_v2(keys, probe_transfers)
        self.assertEqual(res1_partial.kv_hit_pages, 1)
        self.assertEqual(res1_partial.extra_pool_hit_pages[PoolName.DRAFT], 1)

        # Rank 1 writes k1's DRAFT shard -> full hit on both ranks.
        self.assertEqual(
            r1.batch_set_v2(
                [
                    PoolTransfer(
                        name=PoolName.DRAFT,
                        host_indices=torch.tensor([2, 3]),
                        keys=["k1"],
                    )
                ]
            ),
            {PoolName.DRAFT: [True]},
        )
        res1_full = r1.batch_exists_v2(keys, probe_transfers)
        self.assertEqual(res1_full.kv_hit_pages, 2)
        self.assertEqual(res1_full.extra_pool_hit_pages[PoolName.DRAFT], 2)

    def _write_full_tuple(self, backends, pools_by_rank, key: str, slot: int = 0):
        indices = torch.tensor([slot, slot + 1])
        r0 = backends[0]
        kv0, idx0, dr0 = pools_by_rank[0]
        kv0.kv_buffer[:, slot : slot + 2].fill_(10 + slot)
        idx0.kv_buffer[:, slot : slot + 2].fill_(20 + slot)
        dr0.kv_buffer[:, slot : slot + 2].fill_(30 + slot)
        self.assertEqual(
            r0.batch_set_v2(
                [
                    PoolTransfer(name=PoolName.KV, host_indices=indices, keys=[key]),
                    PoolTransfer(
                        name=PoolName.INDEXER, host_indices=indices, keys=[key]
                    ),
                    PoolTransfer(name=PoolName.DRAFT, host_indices=indices, keys=[key]),
                ]
            ),
            {PoolName.KV: [True], PoolName.INDEXER: [True], PoolName.DRAFT: [True]},
        )
        for rank in range(1, len(backends)):
            _, _, dr = pools_by_rank[rank]
            dr.kv_buffer[:, slot : slot + 2].fill_(40 + rank)
            self.assertEqual(
                backends[rank].batch_set_v2(
                    [
                        PoolTransfer(
                            name=PoolName.DRAFT, host_indices=indices, keys=[key]
                        )
                    ]
                ),
                {PoolName.DRAFT: [True]},
            )

    def _tuple_paths(self, backends, key: str) -> list[str]:
        r0 = backends[0]
        paths = [
            r0._page_path(r0._get_component_key(key)),
            r0._page_path(r0._get_component_key(key, PoolName.INDEXER)),
        ]
        for backend in backends:
            paths.append(
                backend._page_path(backend._get_component_key(key, PoolName.DRAFT))
            )
        return paths

    def test_rank0_coordinated_tuple_eviction_max_size_and_touch_recency(self):
        tp_size = 8
        subdir = "mla_tuple_max_size"
        # Each page is 16B: full 10-file tuple = 16 (KV) + 16 (IDX) + 8*16 (DRAFT) = 160B.
        # Cap = 320B holds exactly 2 complete 10-file page tuples.
        backends = [
            self.make_backend(
                max_size="320",
                min_free="1",
                is_mla=True,
                tp_rank=rank,
                tp_size=tp_size,
                enable_metadata_cache=True,
                metadata_ttl=-1.0,
                subdir=subdir,
            )
            for rank in range(tp_size)
        ]
        pools_by_rank = [self._register_mla_with_sidecars(b) for b in backends]
        r0 = backends[0]

        # Single-owner invariant: only Rank 0 has eviction enabled.
        self.assertTrue(r0._evictor.is_storage_owner)
        self.assertTrue(r0._evictor.enabled)
        for rank in range(1, tp_size):
            self.assertFalse(backends[rank]._evictor.is_storage_owner)
            self.assertFalse(backends[rank]._evictor.enabled)

        # Write two complete 10-file tuples (p0, p1) -> 20 files, 320B exact cluster footprint.
        self._write_full_tuple(backends, pools_by_rank, "p0", slot=0)
        self._write_full_tuple(backends, pools_by_rank, "p1", slot=2)
        self.assertEqual(len(os.listdir(r0.file_path)), 20)
        self.assertEqual(r0._evictor.snapshot()["total_bytes"], 320)
        for rank in range(1, tp_size):
            self.assertEqual(backends[rank]._evictor.snapshot()["entries"], 0)
            self.assertEqual(backends[rank]._evictor.snapshot()["total_bytes"], 0)

        # Non-writer MLA ranks never refuse .draft writes even at 0 free space,
        # while still refusing unowned shared KV writes.
        with mock.patch.object(
            backends[1]._evictor, "_fs_stats", return_value=(1000, 0)
        ):
            self.assertFalse(backends[1].set("unowned_kv", _t(16)))
            self.assertTrue(
                backends[1]._evictor.reserve(
                    backends[1]._get_component_key("probe", PoolName.DRAFT),
                    16,
                    key="probe.draft",
                )
            )

        # Touching p0's KV alone must refresh the entire p0 tuple so p1 is oldest.
        self.assertIsNotNone(r0.get("p0", _t(16)))

        # Writing p2 triggers Rank 0 eviction of p1 -> ALL 10 files of p1 unlinked
        # atomically, leaving ALL 10 files of p0 and p2 intact (zero torn tuples).
        self._write_full_tuple(backends, pools_by_rank, "p2", slot=4)
        self.assertEqual(r0._evictor.snapshot()["total_bytes"], 320)
        self.assertEqual(len(os.listdir(r0.file_path)), 20)
        for path in self._tuple_paths(backends, "p1"):
            self.assertFalse(os.path.exists(path), f"orphaned victim file {path}")
        for surviving in ("p0", "p2"):
            for path in self._tuple_paths(backends, surviving):
                self.assertTrue(os.path.exists(path), f"missing surviving file {path}")

        probe = [
            PoolTransfer(name=PoolName.INDEXER),
            PoolTransfer(name=PoolName.DRAFT),
        ]
        for backend in backends:
            res = backend.batch_exists_v2(["p0", "p2"], probe)
            self.assertEqual(res.kv_hit_pages, 2)
            self.assertEqual(res.extra_pool_hit_pages[PoolName.DRAFT], 2)

    def test_rank0_coordinated_tuple_eviction_min_free_space(self):
        tp_size = 8
        subdir = "mla_tuple_min_free"
        # Full 10-file tuple = 160B. Set min_free=200B with no max_size cap.
        backends = [
            self.make_backend(
                min_free="200",
                is_mla=True,
                tp_rank=rank,
                tp_size=tp_size,
                subdir=subdir,
            )
            for rank in range(tp_size)
        ]
        pools_by_rank = [self._register_mla_with_sidecars(b) for b in backends]
        r0 = backends[0]

        self._write_full_tuple(backends, pools_by_rank, "p0", slot=0)
        self._write_full_tuple(backends, pools_by_rank, "p1", slot=2)
        self.assertEqual(len(os.listdir(r0.file_path)), 20)

        # Simulate a filesystem with 520B capacity (320B usable above min_free=200B,
        # exact room for 2 full 10-file tuples): with p0 + p1 occupying 320B
        # (free=200B), writing p2 must evict ALL 10 files of p0 (reclaiming 160B)
        # so p1 + p2 (320B) fit at min_free=200B, while Ranks 1..7 never probe
        # _fs_stats or refuse their .draft writes.
        def dynamic_fs_stats():
            used = sum(
                os.path.getsize(os.path.join(r0.file_path, name))
                for name in os.listdir(r0.file_path)
                if name.endswith(".bin")
            )
            return (520, max(0, 520 - used))

        with (
            mock.patch.object(r0._evictor, "_fs_stats", side_effect=dynamic_fs_stats),
            mock.patch.object(
                backends[1]._evictor,
                "_fs_stats",
                side_effect=AssertionError("non-owner rank must not probe statvfs"),
            ),
        ):
            self._write_full_tuple(backends, pools_by_rank, "p2", slot=4)

        for path in self._tuple_paths(backends, "p0"):
            self.assertFalse(os.path.exists(path), f"orphaned victim file {path}")
        for surviving in ("p1", "p2"):
            for path in self._tuple_paths(backends, surviving):
                self.assertTrue(os.path.exists(path), f"missing surviving file {path}")
        self.assertEqual(len(os.listdir(r0.file_path)), 20)

    def test_startup_scan_and_clear_storage_across_ranks(self):
        tp_size = 4
        subdir = "mla_scan_clear"
        # 1 KV + 1 IDX + 4 DRAFT = 6 files * 16B = 96B per full tuple.
        backends = [
            self.make_backend(
                is_mla=True,
                tp_rank=rank,
                tp_size=tp_size,
                subdir=subdir,
            )
            for rank in range(tp_size)
        ]
        pools_by_rank = [self._register_mla_with_sidecars(b) for b in backends]
        r0 = backends[0]

        self._write_full_tuple(backends, pools_by_rank, "p0", slot=0)
        # Ensure distinct mtime ordering so p0 is strictly older than p1 on scan.
        old_page_time = time.time() - 60
        for path in self._tuple_paths(backends, "p0"):
            os.utime(path, (old_page_time, old_page_time))
        self._write_full_tuple(backends, pools_by_rank, "p1", slot=2)

        stale_shared = os.path.join(
            r0.file_path, f"stale{r0.config_suffix}.bin.tmp.1.2.a"
        )
        stale_r0 = os.path.join(
            r0.file_path, f"stale.draft{r0.tp_config_suffix}.bin.tmp.1.2.b"
        )
        stale_r2 = os.path.join(
            r0.file_path, f"stale.draft{backends[2].tp_config_suffix}.bin.tmp.1.2.c"
        )
        old_tmp = time.time() - 7200
        for path in (stale_shared, stale_r0, stale_r2):
            with open(path, "wb") as f:
                f.write(b"tmp")
            os.utime(path, (old_tmp, old_tmp))

        # Restarted Rank 1 skips eviction and startup temp scan.
        r1_restarted = self.make_backend(
            max_size="256",
            min_free="1",
            stale_temp_age_s=10,
            is_mla=True,
            tp_rank=1,
            tp_size=tp_size,
            enable_metadata_cache=True,
            metadata_ttl=-1.0,
            subdir=subdir,
        )
        self._register_mla_with_sidecars(r1_restarted)
        self.assertFalse(r1_restarted._evictor.enabled)
        self.assertEqual(r1_restarted._evictor.snapshot()["entries"], 0)
        self.assertTrue(os.path.exists(stale_r2))

        # Restarted Rank 0 scans shared + ALL rank suffixes (192B exact) and
        # removes ALL stale temp files (shared + every rank).
        r0_restarted = self.make_backend(
            max_size="256",
            min_free="1",
            stale_temp_age_s=10,
            is_mla=True,
            tp_rank=0,
            tp_size=tp_size,
            enable_metadata_cache=True,
            metadata_ttl=-1.0,
            subdir=subdir,
        )
        self._register_mla_with_sidecars(r0_restarted)
        self.assertEqual(r0_restarted._evictor.snapshot()["total_bytes"], 192)
        for path in (stale_shared, stale_r0, stale_r2):
            self.assertFalse(os.path.exists(path))
        self.assertTrue(
            r0_restarted.metadata_cache.contains(r0_restarted._get_component_key("p0"))
        )
        self.assertTrue(
            r0_restarted.metadata_cache.contains(
                r0_restarted._get_component_key("p0", PoolName.DRAFT)
            )
        )
        self.assertFalse(
            r0_restarted.metadata_cache.contains(
                backends[2]._get_component_key("p0", PoolName.DRAFT)
            )
        )

        # Restarted Rank 0 with cap=96B evicts ALL 6 files of oldest tuple p0
        # during startup, leaving p1's 6 files intact.
        r0_tight = self.make_backend(
            max_size="96",
            is_mla=True,
            tp_rank=0,
            tp_size=tp_size,
            subdir=subdir,
        )
        self.assertEqual(r0_tight._evictor.snapshot()["total_bytes"], 96)
        for path in self._tuple_paths(backends, "p0"):
            self.assertFalse(os.path.exists(path))
        for path in self._tuple_paths(backends, "p1"):
            self.assertTrue(os.path.exists(path))

        # clear() on Rank 1 removes only Rank 1's draft file; Rank 0's clear()
        # removes shared KV/INDEXER and all remaining rank-sharded draft files.
        self.assertTrue(r1_restarted.clear())
        self.assertFalse(
            os.path.exists(
                backends[1]._page_path(
                    backends[1]._get_component_key("p1", PoolName.DRAFT)
                )
            )
        )
        self.assertTrue(
            os.path.exists(r0_tight._page_path(r0_tight._get_component_key("p1")))
        )
        self.assertTrue(
            os.path.exists(
                backends[2]._page_path(
                    backends[2]._get_component_key("p1", PoolName.DRAFT)
                )
            )
        )

        self.assertTrue(r0_tight.clear())
        self.assertEqual(r0_tight._evictor.snapshot()["entries"], 0)
        self.assertEqual(r0_tight._evictor.snapshot()["total_bytes"], 0)
        self.assertEqual(os.listdir(r0_tight.file_path), [])


class TestMetadataCacheIntegration(FastFileTestBase):
    def test_external_delete_does_not_turn_a_rewrite_into_a_noop(self):
        b = self.make_backend(metadata_ttl=-1.0, enable_metadata_cache=True)
        self.assertTrue(b.set("k1", _t(50, fill=1)))
        os.remove(b._page_path(b._get_suffixed_key("k1")))

        self.assertTrue(b.set("k1", _t(50, fill=2)))

        self.assertTrue(torch.all(b.get("k1", _t(50)) == 2))

    def test_metadata_is_published_before_the_write_becomes_evictable(self):
        b = self.make_backend(
            max_size="200", metadata_ttl=-1.0, enable_metadata_cache=True
        )
        original_commit = b._evictor.commit

        def assert_metadata_then_commit(suffixed_key):
            self.assertTrue(b.metadata_cache.contains(suffixed_key))
            original_commit(suffixed_key)

        with mock.patch.object(
            b._evictor, "commit", side_effect=assert_metadata_then_commit
        ):
            self.assertTrue(b.set("k1", _t(50)))


if __name__ == "__main__":
    unittest.main(verbosity=2)
