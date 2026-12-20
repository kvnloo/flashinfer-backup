# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""PCIe workspace tuning with CPU stand-ins for IPC and kernel timing."""

import gc
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import Mock, patch

ROOT = str(Path(__file__).resolve().parents[3])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import pytest
import torch
import torch.distributed as dist

from flashinfer import autotune, autotune_v2, autotuner
from flashinfer.autotune_cache import autotune_v2_reload
from flashinfer.autotuner import AutoTuner
from flashinfer.comm import pcie_ipc_ar as ar
from flashinfer.comm import pcie_ipc_tuning as tuning
from tests.autotuner.distributed_utils import run_rank_workers

pytestmark = pytest.mark.cpu_only
Runner = tuning.PcieIpcAllReduceRunner
OP, NAME = tuning.PCIE_IPC_CUSTOM_OP, Runner.__name__
WIN, OTHER, TABLE = (1, 8, 256), (0, 32, 64), tuning.TABLE_TACTIC
CONFIG, SHAPE = tuning.tactic_to_config(WIN), (1, 4096)
SPEC, PLAN = (4, "rootcplx", 128, 4096), tuning.pcie_ipc_tuning_config((1,))
INPUT = torch.empty(SHAPE, dtype=torch.bfloat16)
covers = tuning.cache_covers_workspace
WORKER_DIR = os.getenv("FI_IPC_TEST_DIR")
TUNE_GROUP = "flashinfer.autotuner.autotuner._tune_process_group"


def fields(world=4, size=4096, memop=False, hops=0, batch=1, dtype=INPUT.dtype):
    extras = tuning.cache_key_extras(world, *SPEC[1:3], size, dtype, memop, hops)
    return OP, NAME, ((batch, 4096),), extras


KEY, POLICY = str(fields()), AutoTuner._profiling_policy(PLAN)


def write_json(path, obj):
    path.write_text(json.dumps(obj))


def read_tactic(path, key=KEY):
    return autotuner._json_to_tactic(json.loads(path.read_text())[key][1])


def no_resolve(ws):
    return patch.object(ws, "_resolve_tuned", side_effect=AssertionError)


def scoped_v2(*, persist=True, root=None):
    return autotune_v2(
        "replay", persistent_cache=persist, cache_root=root, cache_scope="context"
    )


def attach(root=None, scope="process"):
    with autotune_v2("replay", cache_root=root, cache_scope=scope):
        return AutoTuner.get()._active_managed_store


def fresh(managed=False):
    AutoTuner._instance = AutoTuner()
    if managed:
        attach()
    return AutoTuner.get()


def build(cache=None, *, group=None, size=4096, **kwargs):
    group = group or dist.group.WORLD or object()
    ws = ar.PcieIpcAllReduceWorkspace(group, size, tune_cache=cache, **kwargs)
    ws.device = torch.device("cpu")
    return ws


def tune(ws, **kw):
    assert ws.tune([4096], tune_group=ws.group, **kw) == {(4096, 1): CONFIG}


@pytest.mark.filterwarnings("error::UserWarning")
@pytest.mark.filterwarnings("error::RuntimeWarning")
class TestCache:
    @pytest.fixture(autouse=True)
    def init(self, monkeypatch, tmp_path, request):
        mp, self.root = monkeypatch, tmp_path
        mp.setenv("FLASHINFER_AUTOTUNE_CACHE_DIR", str(tmp_path / "store"))
        mp.setenv("FLASHINFER_AUTOTUNE_DIR", str(tmp_path / "v1"))
        mp.setenv("FLASHINFER_AUTOTUNER_LOAD_FROM_FILE", "0")
        mp.delenv("FLASHINFER_TACTICS_BLOCKLIST", raising=False)
        for mod in ("flashinfer.autotuner", "flashinfer.autotuner.autotuner"):
            mp.setattr(f"{mod}._collect_metadata", lambda: {"gpu": "cpu"})
        mp.setattr(AutoTuner, "_instance", None)
        mp.setattr(TUNE_GROUP, None)
        self.t, self.path = fresh(), Path(tuning.default_cache_path(4))
        self.file = tmp_path / "custom.json"
        self.module = Mock(memop_supported=Mock(return_value=False))
        topo = Mock(profile="rootcplx", reason="test", slow_hops=0)
        mp.setattr(ar, "resolve_pcie_ipc_profile", Mock(return_value=topo))
        mp.setattr(ar, "get_pcie_ipc_comm_module", lambda: self.module)
        mp.setattr(ar, "create_shared_buffer", Mock(return_value=[4096] * 4))
        mp.setattr(ar, "free_shared_buffer", Mock())
        mp.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
        mp.setattr(torch.cuda, "current_device", lambda: 0)
        mp.setattr(torch.cuda, "synchronize", Mock())
        mp.setattr(Runner, "get_valid_tactics", lambda *a: [TABLE, WIN, OTHER])
        self.profile = Mock(side_effect=lambda r, i, t, *a, **k: 1 if t == WIN else 3)
        mp.setattr(AutoTuner, "_profile_single_kernel", self.profile)
        if WORKER_DIR and request.node.originalname == "test_gloo":
            return

        def gather(out, value, group):
            peer = dict(value, error=None)
            out[:] = [peer, value] + [peer] * (len(out) - 2)

        mp.setattr(dist, "all_gather_object", Mock(side_effect=gather))
        mp.setattr(
            dist,
            "get_world_size",
            lambda group: len(group) if isinstance(group, tuple) else 4,
        )
        mp.setattr(dist, "get_rank", Mock(return_value=0))
        mp.setattr(dist, "all_reduce", Mock())
        mp.setattr(dist, "barrier", Mock())
        mp.setattr(dist.distributed_c10d, "_get_object_coll_device", lambda g: "cpu")

    def replay(self, ws):
        assert ws._tuned_configs_loaded and covers(*SPEC)
        assert ws.tuned_launch_config(INPUT) == CONFIG

    @pytest.mark.parametrize("mode", ["default", "custom", "off", "memory", "masked"])
    def test_existing_file(self, mode):
        path = self.file if mode == "custom" else self.path
        path.parent.mkdir(exist_ok=True)
        write_json(path, {KEY: [NAME, OTHER]})
        original = path.read_bytes(), path.stat().st_mtime_ns
        arg = {"default": str(path), "custom": path, "masked": None}.get(mode, False)
        managed = mode != "memory"
        t = fresh(managed)
        mask = autotune_v2("replay", persistent_cache=False)
        with mask if mode == "masked" else autotune(False):
            if mode == "masked":
                assert not t.disk_cache_enabled and not t.has_managed_store
            ws = build(arg)
            assert ws._tune_cache == (None if arg is False else str(path))
            assert not ws._tuned_configs_loaded and not t._file_configs
            cold = ws._cache_digest()
            tune(ws, cache=None if arg is False else path)
            assert cold != ws._cache_digest()
            self.replay(build(arg))
        assert (path.read_bytes(), path.stat().st_mtime_ns) == original
        if mode == "masked":
            assert t.has_managed_store and not t.get_served_configs(OP)
            assert not (self.root / "store").exists()
        elif fresh(managed).has_managed_store:
            self.replay(build(arg))
        else:
            assert not build(False)._tuned_configs_loaded
            tune(build(False), warmup=1, repeat=1)

    @pytest.mark.parametrize("managed", [True, False])
    @pytest.mark.parametrize("bad", [True, 0, 123, b"x.json"])
    def test_invalid_cache(self, managed, bad):
        fresh(managed)
        with pytest.raises(ValueError, match="validating arguments.*tune_cache"):
            build(bad)
        with pytest.raises(ValueError, match="starting a tuning run.*cache"):
            tune(build(), cache=bad)

    @pytest.mark.parametrize("arg", ["init", "tune", "warmup", "repeat"])
    def test_collective_errors(self, arg, monkeypatch):
        dist.get_rank.return_value = 1
        ws = None if arg == "init" else build()
        gather = dist.all_gather_object
        gather.reset_mock()
        bad = {"warmup": {"warmup": "10"}, "repeat": {"repeat": None}}
        if arg not in bad:
            self.file.write_text("{")
            monkeypatch.setenv("FLASHINFER_TACTICS_BLOCKLIST", str(self.file))
            AutoTuner._instance = None
        why = arg if arg in bad else "JSONDecodeError"
        stage = "starting a tuning run" if ws else "validating arguments"
        with pytest.raises(ValueError, match=f"failed while {stage}.*1: .*{why}"):
            tune(ws or build(), **bad.get(arg, {}))
        gather.assert_called_once()
        local = gather.call_args.args[1]
        assert local["cache" if ws else "tune_cache"] is None
        assert not local["managed_store"]

    @pytest.mark.parametrize("counts", [{"warmup": -1}, {"repeat": 0}])
    def test_range(self, counts):
        with pytest.raises(ValueError, match="nonnegative.*positive"):
            tune(build(), **counts)

    @pytest.mark.parametrize("custom", [False, True])
    @pytest.mark.parametrize("disk", [False, True])
    def test_legacy(self, custom, disk):
        arg = self.file if custom else None
        path = arg or self.path
        for rank in (1, 0):
            fresh()
            dist.get_rank.return_value = rank
            with scoped_v2(persist=disk):
                ws = build(arg)
            tune(ws)
            assert path.exists() == (rank == 0)
        assert json.loads(path.read_text())[KEY][:2] == [NAME, list(WIN)]
        digest = ws._cache_digest()
        fresh()
        new = build(arg)
        assert new._tune_cache_exists and new._cache_digest() == digest
        self.replay(new)

    def test_cache_override(self):
        tune(build(), cache=False)
        assert not self.path.exists()
        tune(build(False), cache=self.file)
        assert self.file.exists()

    @pytest.mark.parametrize("mode", ["off", "attached", "nested"])
    def test_outer(self, mode):
        t, nested, path = self.t, mode == "nested", self.file
        write_json(path, {KEY: [NAME, OTHER]} if nested else {})
        original = path.read_bytes(), path.stat().st_mtime_ns
        ws = build(False if mode == "off" else path)
        assert ws._tune_cache_exists == (mode != "off")
        store = attach() if mode == "attached" else None
        if nested:
            t.clear_cache()
        else:
            tune(ws)
        t.load_configs = Mock(side_effect=AssertionError)
        ctx = autotune_v2() if store else autotune(True)
        with ctx, pytest.warns(RuntimeWarning, match="no matching"):
            assert autotuner.get_autotune_process_group() is None
            if nested:
                tune(ws, cache=False)
                assert t.get_served_configs(OP)[KEY] == (NAME, WIN)
            else:
                self.replay(ws)
        assert (path.read_bytes(), path.stat().st_mtime_ns) == original
        assert not self.path.exists() and (not store or store._entry_path(KEY).exists())

    @pytest.mark.parametrize("mode", ["legacy", "managed", "outer"])
    def test_short_runs(self, mode):
        managed = mode != "legacy"
        fresh(managed)
        ws = build()
        if mode == "outer":
            autotuner.set_autotune_process_group(ws.group)
        ctx = autotune_v2() if mode == "outer" else autotune(False)
        with ctx, pytest.warns(RuntimeWarning, match="not persisting"):
            tune(ws, warmup=2, repeat=5)
        self.replay(build())
        assert not list(self.root.rglob("*.json"))
        fresh(managed)
        assert not covers(*SPEC)

    @pytest.mark.parametrize("loaded", [False, True])
    def test_legacy_retry(self, loaded):
        outer = self.root / "outer.json"
        if loaded:
            write_json(self.file, {KEY: [NAME, OTHER, ["old"]]})
        ws = build(self.file, tune_batches=(1,))
        with autotune(True, cache=str(outer)), patch(TUNE_GROUP, ws.group):
            with pytest.warns(RuntimeWarning, match="not persisting"):
                tune(ws, warmup=1, repeat=1)
            assert not self.t._dirty
            self.t.publish_namespaced_records("other", {"v": 1})
        self.replay(build(False))
        ws.tune([2048], tune_group=ws.group)
        self.t.save_configs(str(self.path))
        for path in (outer, self.file, self.path):
            if loaded:
                assert read_tactic(path) == OTHER
            else:
                assert KEY not in json.loads(path.read_text())
        self.profile.reset_mock()
        tune(ws)
        assert self.profile.called and read_tactic(self.file) == WIN
        assert not self.t._provisional_winners

    def test_retry(self):
        store = attach()
        store.publish(KEY, NAME, list(OTHER))
        path = store._entry_path(KEY)
        old, ws = path.read_bytes(), build()
        with pytest.warns(RuntimeWarning, match="not persisting"):
            tune(ws, repeat=1)
        assert path.read_bytes() == old
        self.replay(build())
        with autotune(False, skip_ops={OP}):
            ws.tune([4096], tune_group=ws.group)
        assert path.read_bytes() == old
        dist.all_gather_object.reset_mock()
        tune(ws)
        gathered = [c.args[1] for c in dist.all_gather_object.call_args_list]
        assert [v["digest"] for v in gathered if "digest" in v] == [ws._cache_digest()]
        assert store.lookup(KEY).tactic == list(WIN)
        assert json.loads(path.read_text())["tactic"] == list(WIN)

    def test_provisional(self):
        t, path, ws = self.t, attach()._entry_path(KEY), build()
        counts = t.warmup, t.repeat

        def fail(*a):
            assert t._v2_local.provisional is not None
            raise RuntimeError

        with patch.object(t, "choose_one", fail), pytest.raises(RuntimeError):
            tune(ws, repeat=1)
        assert t._v2_local.provisional is None and (t.warmup, t.repeat) == counts
        assert autotuner.get_autotune_process_group() is None
        with t._suppress_managed_publish(), ThreadPoolExecutor(1) as pool:
            tune(ws)
            ((key, win),) = t._winner_cache().items()
            publish = t._cache_profile_result
            pool.submit(publish, key, win[1], PLAN, win[0], {}).result()
            assert t._winner_cache()[key] is not win
        assert t._profiling_cache_policies[t._winner_cache_identity(), key] == POLICY
        tune(ws)
        assert path.exists()

    @pytest.mark.parametrize("memop,hops", [(False, 0), (True, 1)])
    def test_digest(self, memop, hops):
        self.module.memop_supported.return_value = memop
        digests = []
        for rank, order in enumerate(((1, 4), (4, 1))):
            dist.get_rank.return_value = rank
            store = attach(self.root / str(rank))
            digest = build(ce_slow_hops=hops)._cache_digest
            cold = digest()
            store.publish(str(("gemm", "Gemm", (), ())), "Gemm", 1)
            self.t.publish_protocol_record(OP, "other", [1], persist=True)
            heads = [(2, 4096, memop, hops), (4, 40960, memop, hops)]
            for args in heads + [(4, 4096, not memop, 0), (4, 4096, True, 10)]:
                store.publish(str(fields(*args)), NAME, list(WIN))
            assert not covers(*SPEC, memop, hops) and digest() == cold
            for b in order:
                key = fields(memop=memop, hops=hops, batch=b)
                store.publish(str(key), NAME, list(WIN), key_fields=key)
            assert covers(*SPEC, memop, hops) and digest() != cold
            digests.append(digest())
        assert digests[0] == digests[1]
        store.publish(str(key), NAME, list(OTHER), key_fields=key)
        assert digest() != digests[0]

    def test_missing_winner(self):
        path = attach()._entry_path(KEY)
        self.t.choose_one = Mock(return_value=(None, TABLE))
        missing = pytest.raises(ValueError, match="no managed winner")
        with pytest.warns(UserWarning, match="running seed"), missing:
            tune(build())
        assert not path.exists()

    def test_durability(self):
        t = self.t
        write_json(self.file, {KEY: [NAME, OTHER, POLICY]})
        assert t.load_configs(str(self.file))
        dist.get_rank.return_value = 1
        path, ws = attach()._entry_path(KEY), build()
        write = "flashinfer.autotune_cache._atomic_write_json"
        failure = pytest.raises(ValueError, match="1: .*managed")
        with patch(write, side_effect=OSError), failure:
            tune(ws)
        assert not path.exists() and t.get_served_configs(OP)[KEY] == (NAME, WIN)
        assert t._file_configs[KEY] == (NAME, OTHER)
        tune(ws)
        saved = json.loads(path.read_text())
        assert saved["tactic"] == list(WIN)
        path.unlink()
        t._managed_decoded.clear()
        tune(ws)
        assert json.loads(path.read_text()) == saved
        t.clear_cache()
        self.replay(build())

    def test_live(self):
        t, other = self.t, self.root / "second"
        token = t.get_served_cache_token(OP)
        pytest.raises(FileNotFoundError, t.load_configs, str(self.path))
        assert token != t.get_served_cache_token(OP)
        attach().publish(KEY, NAME, list(WIN))
        launch = build().tuned_launch_config
        assert launch(INPUT) == CONFIG
        with patch.object(torch.cuda, "is_current_stream_capturing", lambda: True):
            assert launch(INPUT) == CONFIG
        with ThreadPoolExecutor(1) as pool:
            token = t.get_served_cache_token(OP)
            pool.submit(attach, None, "context").result()
            assert token == t.get_served_cache_token(OP)
            pool.submit(attach).result()
            assert token != t.get_served_cache_token(OP)
        token = t.get_served_cache_token(OP)
        frames = set()
        for _ in range(2):
            with scoped_v2(root=other):
                frames.add(t.get_served_cache_token(OP)[-1])
                t._active_managed_store.publish(KEY, NAME, list(OTHER))
                assert launch(INPUT) == tuning.tactic_to_config(OTHER)
            assert t.get_served_cache_token(OP) == token and launch(INPUT) == CONFIG
        assert token[-1] == 0 and len(frames) == 2 and min(frames) > 0
        store = attach(other)
        assert launch(INPUT) == tuning.tactic_to_config(OTHER)
        store.publish(KEY, NAME, list(WIN))
        autotune_v2_reload()
        assert launch(INPUT) == CONFIG

    def test_rejected_legacy_snapshot(self):
        t, a, b = self.t, (0, 1, 2, 3), (0, 1, 2, 4)
        tune(build(False, group=b))
        write_json(self.file, {KEY: [NAME, OTHER]})
        assert t.load_configs(str(self.file))
        with build(False, group=a) as ws:
            args = OP, [ws._runner], (SHAPE,), PLAN, [INPUT]
            t._discard_profile_cache(*args, record_group_rejection=True)
            assert not t.search_cache(*args)[0]
            assert not t.get_served_configs(OP, group=a)
            assert t.get_served_configs(OP, group=b)[KEY] == (NAME, WIN)
            attach()
            assert t.get_served_configs(OP, group=a)[KEY] == (NAME, OTHER)

    @pytest.mark.parametrize("managed", [False, True])
    def test_group_rejection(self, managed):
        t, a, b, key = self.t, (0, 1), (0, 2), str(fields(2))
        write_json(self.file, {key: [NAME, OTHER, ["old"]]})
        if managed:
            store = attach()
        else:
            assert t.load_configs(str(self.file), group=b)
            assert t.load_configs(str(self.file), group=a)
        with build(False, group=a) as ws:
            args = OP, [ws._runner], (SHAPE,), PLAN, [INPUT]
            t._discard_profile_cache(*args, record_group_rejection=True)
            if managed:
                store.publish(key, NAME, list(OTHER))
            else:
                assert t.load_configs(str(self.file), group=a)
                assert key not in t._group_file_configs[a]
            assert not t.get_served_configs(OP, group=a)
            assert t.get_served_configs(OP, group=b)[key] == (NAME, OTHER)
            with build(False, group=b) as other:
                assert other.tuned_launch_config(INPUT) == tuning.tactic_to_config(
                    OTHER
                )
                tune(other)
            if not managed:
                assert t.load_configs(str(self.file), group=a)
            assert not t.search_cache(*args)[0]
            assert not t.get_served_configs(OP, group=a)
            assert t.get_served_configs(OP, group=b)[key] == (NAME, WIN)

    def test_group_export(self):
        t, a, b = self.t, (0, 1), (0, 2)
        key, extra = str(fields(2)), str(fields(2, dtype=torch.float16))
        write_json(self.file, {key: [NAME, WIN], extra: [NAME, WIN]})
        assert t.load_configs(str(self.file), group=a)
        write_json(self.file, {key: [NAME, OTHER, POLICY]})
        assert t.load_configs(str(self.file), group=b)
        assert not t.profiling_cache
        t.save_configs(str(self.path))
        assert read_tactic(self.path, key) == OTHER
        assert read_tactic(self.path, extra) == WIN
        scoped = self.root / "a.json"
        t.save_configs(str(scoped), group=a)
        assert read_tactic(scoped, key) == WIN
        # A second writer replaced a record exported by this process.
        write_json(self.path, {key: [NAME, TABLE]})
        t.save_configs(str(self.path))
        assert read_tactic(self.path, key) == TABLE

    @pytest.mark.parametrize("saved", [False, True])
    def test_omitted_winner(self, saved):
        t, a, b = self.t, (0, 1), (0, 2)
        outer = self.root / "outer.json"
        with autotune(True, cache=str(outer)), patch(TUNE_GROUP, a):
            tune(build(False, group=a))
            if saved:
                t.save_configs(str(self.file), group=a)
            other = build(False, group=b, tune_batches=(1,))
            other.tune([2048], tune_group=b)
            t.save_configs(str(self.path), group=b)
            assert t._dirty == (not saved)
        assert outer.exists() == (not saved)
        if not saved:
            assert read_tactic(outer, str(fields(2))) == WIN

    def test_late_blocklist(self):
        t, group = self.t, (0, 1, 2, 3)
        write_json(self.file, {KEY: [NAME, OTHER]})
        assert t.load_configs(str(self.file))
        listing = self.root / "blocklist.json"
        write_json(listing, {"invalid_tactics": {f"{OP}::{NAME}": [OTHER]}})
        assert t._blocklist.load(str(listing))
        runner = build(False, group=group)._runner
        assert not t.search_cache(OP, [runner], (SHAPE,), PLAN, [INPUT])[0]
        assert KEY not in t._file_configs and KEY in t._blocklisted_file_keys
        t.save_configs(str(self.file), group=group)
        assert KEY not in json.loads(self.file.read_text())

    def test_precedence(self):
        t = self.t
        attach().publish(KEY, NAME, list(OTHER))
        ws = build()
        digest = ws._cache_digest()
        t._file_configs[KEY] = (NAME, TABLE)
        assert t.get_served_configs(OP)[KEY][1] == TABLE
        assert ws._cache_digest() != digest
        with scoped_v2():
            assert ws._cache_digest() == digest
        ident = t._winner_cache_identity()
        t._excluded_file_keys[ident] = {KEY}
        assert ws._cache_digest() == digest
        t._rejected_file_keys[ident] = {KEY}
        assert not t.get_served_configs(OP)
        t._rejected_file_keys.clear()
        tune(ws)
        t._excluded_file_keys.clear()
        assert t.get_served_configs(OP)[KEY][1] == WIN
        t._blocklist.is_blocked = lambda op, r, v: v == WIN
        assert t.get_served_configs(OP)[KEY][1] == TABLE
        with scoped_v2():
            assert not t.get_served_configs(OP)

    @pytest.mark.parametrize(
        "mode", ["eager", "lazy", "wrong", "invalid", "replace", "retire", "misplaced"]
    )
    def test_records(self, mode):
        store, ws = attach(), build()
        cold = ws._cache_digest()
        assert ws._tune_cache == str(self.path) and not ws._tune_cache_exists
        assert not ws._tuned_configs_loaded and not covers(*SPEC)
        tune(ws)
        assert not self.path.parent.exists() and covers(*SPEC)
        (path,) = store.entries_dir.glob("*.json")
        data = json.loads(path.read_text())
        assert data["key"] == KEY and data["tactic"] == list(WIN)
        digest = ws._cache_digest()
        wrong, foreign = fields(size=40960), str(("gemm", NAME, (), ()))
        if mode == "wrong":
            store.publish(KEY, NAME, list(WIN), key_fields=wrong)
        if mode in ("lazy", "misplaced", "invalid"):
            del data["key_fields"]
            if mode == "invalid":
                data["key_fields"] = {"__tuple__": None}
            write_json(path, data)
        if mode == "misplaced":
            moved = path.rename(store._entry_path(str(wrong)))
            t = fresh(True)
            assert not t.get_served_configs(OP)
            moved.rename(path)
            t.clear_cache()
            assert t.get_served_configs(OP)[KEY] == (NAME, WIN)
            t._active_managed_store.discard(KEY)
            assert not t.get_served_configs(OP)
            return
        hit = mode != "retire"
        readers = []
        if mode in ("replace", "retire"):
            store.publish(KEY, NAME, list(OTHER))
            store.publish(foreign, NAME, list(OTHER))
            readers.append(fresh(True))
            if hit:
                store.publish(KEY, NAME, list(WIN))
            else:
                store.discard(KEY)
        for rank, t in enumerate([*readers, fresh(True)]):
            AutoTuner._instance = t
            dist.get_rank.return_value = rank
            hits = t._active_managed_store._hits
            if mode != "eager":
                assert not hits and not t._managed_decoded
            assert t.get_served_configs(OP) == ({KEY: (NAME, WIN)} if hit else {})
            assert (KEY in hits) == hit and foreign not in hits
            assert not covers(*SPEC[:3], 40960) and covers(*SPEC) == hit
            ws = build()
            expected = digest if hit else cold
            assert ws._cache_digest() == expected
            lookup = t.search_cache(OP, [ws._runner], (SHAPE,), PLAN, INPUT)
            assert lookup[0] == hit and lookup[2] == (WIN if hit else TABLE)
            assert ws._cache_digest() == expected
            if hit:
                self.replay(ws)
                t.clear_cache()
                assert covers(*SPEC) and ws._cache_digest() == digest

    def test_diagnostics(self):
        ws = build(False)
        with pytest.warns(UserWarning, match="in-memory") as caught:
            ws._warn_if_untuned()
            ws._warn_stale_tuned_entry(OTHER)
        assert all("None" not in str(w.message) for w in caught)
        dist.all_reduce.side_effect = lambda bounds, **kw: bounds[0].add_(1)
        with pytest.warns(RuntimeWarning, match="in-memory") as caught:
            ws.tuned_launch_config(INPUT)
        assert "None" not in str(caught[0].message)

    @pytest.mark.parametrize(
        "size,case",
        [(2, c) for c in ("legacy", "memory", "managed", "failures")]
        + [
            (3, c)
            for c in (
                "overlap",
                "partial",
                "empty",
                "populated",
                "sequential",
                "unscoped",
            )
        ],
    )
    def test_gloo(self, monkeypatch, request, size, case):
        """Run debug collectives with the real backend and a cold CUDA runtime."""
        if not dist.is_available() or not dist.is_gloo_available():
            pytest.skip("requires Gloo")
        if not WORKER_DIR:
            monkeypatch.delenv("PYTHONPATH", raising=False)
            script = """
import sys
import pytest, torch
assert not torch.cuda.is_initialized()
assert pytest.main(["-q", sys.argv[1], "-k", sys.argv[2]]) == 0
assert not torch.cuda.is_initialized()
"""
            selected = request.node.name
            if case in ("legacy", "overlap"):
                selected += " or eager or lazy"
            cmd = [sys.executable, "-c", script, __file__, selected]
            monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
            monkeypatch.setenv("TORCH_DISTRIBUTED_DEBUG", "DETAIL")
            monkeypatch.setenv("FI_IPC_TEST_DIR", str(self.root))
            run_rank_workers(self.root, [cmd] * size, timeout=60, cwd=ROOT)
            return
        root, rank = Path(WORKER_DIR), int(os.environ["RANK"])
        assert size == int(os.environ["WORLD_SIZE"])
        url = (root / f"sync{size}").as_uri()
        dist.init_process_group("gloo", init_method=url, rank=rank, world_size=size)
        try:
            if case == "overlap":
                self.overlap(rank)
            elif case == "partial":
                self.partial_overlap(root, rank)
            elif case == "failures":
                self.allocation_failures(rank)
                self.partial_write(root, rank)
            elif size == 3:
                self.sequential(root, rank, case)
            elif case == "legacy":
                self.transitions(root, rank)
                self.winners(root, rank)
                self.restart(rank)
                self.capture()
                self.save_errors(root, rank)
            else:
                monkeypatch.setenv("FLASHINFER_AUTOTUNE_DIR", str(root / f"v1-{rank}"))
                path = Path(tuning.default_cache_path(size))
                for default in (None, ""):
                    fresh()
                    with scoped_v2(persist=case == "managed"):
                        ws = build(default)
                    with ws:
                        assert ws._tune_cache == str(path) and not path.exists()
                        tune(ws, cache=default)
                        assert path.exists() == (rank == 0)
                        if not rank:
                            assert read_tactic(path, str(fields(size))) == WIN
                            path.unlink()
            dist.barrier()
        finally:
            gc.collect()
            dist.destroy_process_group()

    def sequential(self, root, rank, case):
        a, b, same = (dist.new_group([0, peer]) for peer in (1, 2, 1))
        memory = case in ("sequential", "unscoped")
        path = root / "other.json"
        if not memory and not rank:
            records = {} if case == "empty" else {str(fields(2)): [NAME, WIN]}
            write_json(path, records)
        if rank != 2:
            ws = build(False if memory else root / "first.json", group=a)
            assert self.t.disk_cache_enabled and not self.t.has_managed_store
            if memory:
                tune(ws)
            else:
                with pytest.warns(UserWarning, match="running seed"):
                    ws.prepare([SHAPE])
            token = self.t.get_served_cache_token(OP, a)
        dist.barrier()
        if rank != 1:
            with build(False if memory else path, group=b) as other:
                assert other._tune_cache_exists == (not memory)
                if case == "populated":
                    assert other.prepare([SHAPE])[SHAPE] == CONFIG
                else:
                    assert not other._tuned_configs_loaded
                    with pytest.warns(UserWarning, match="seed"):
                        seed = other.prepare([SHAPE])[SHAPE]
                    assert seed == other.launch_config(INPUT)
                self.reduce(other)
                if memory:
                    self.profile.side_effect = [3, 3, 1]
                    other.tune([4096], tune_group=b)
                    assert other.tuned_launch_config(INPUT) == tuning.tactic_to_config(
                        OTHER
                    )
        dist.barrier()
        if rank != 2:
            with ws, no_resolve(ws):
                assert self.t.get_served_cache_token(OP, a) == token
                self.reduce(ws)
            with build(False, group=same) as again:
                assert again._tuned_configs_loaded == memory
                if memory:
                    assert again.prepare([SHAPE])[SHAPE] == CONFIG
                elif case == "populated":
                    with build(path, group=a):
                        assert self.t.get_served_cache_token(OP, a) != token
                        assert again.prepare([SHAPE])[SHAPE] == CONFIG
            if memory:
                # Export only after both groups have finished in-memory replay.
                # Only B's winner reaches disk, even on an unscoped save.
                if not rank:
                    group = None if case == "unscoped" else b
                    self.t.save_configs(str(path), group=group)
                    assert read_tactic(path, str(fields(2))) == OTHER
                dist.barrier(group=a)
                assert self.t.load_configs(str(path), group=a)
                dist.barrier(group=a)
                if not rank:
                    self.t.save_configs(str(path), group=a)
                    assert read_tactic(path, str(fields(2))) == WIN
                    self.t.profiling_cache.clear()
                with pytest.raises(ValueError, match="identical .*digest"):
                    build(False, group=a)

    def reduce(self, ws):
        # Run the public dispatch and replace only the CUDA launch with Gloo.
        def launch(inp, out, config, enable_pdl):
            dist.all_reduce(out.copy_(inp), group=ws.group)

        with patch.object(ws, "_launch", launch), patch.object(ar, "bind_stream"):
            result = ws.all_reduce(torch.full_like(INPUT, ws.rank + 1))
            assert torch.all(result == 3)

    def overlap(self, rank):
        a, b = (dist.new_group([0, peer]) for peer in (1, 2))
        for managed in (False, True):
            for size in (4096, 8192):
                fresh()
                if managed:
                    attach(self.root / str(size))
                if rank != 2:
                    ws = build(False, group=a)
                    with pytest.warns(UserWarning, match="running seed"):
                        seed = ws.prepare([SHAPE])
                    with pytest.raises(ValueError, match="tune_group"):
                        ws.tune([4096], tune_group=b)
                dist.barrier()
                if rank != 1:
                    with build(False, group=b, size=size, tune_batches=(1,)) as other:
                        tune(other)
                dist.barrier()
                if rank != 2:
                    with ws, no_resolve(ws):
                        assert ws.prepare([SHAPE]) == seed
                        dist.barrier(group=a)
                dist.barrier()

    def fallback(self, ws, shape=SHAPE, dtype=INPUT.dtype):
        assert not ws._tuned_configs_loaded
        inp = torch.empty(shape, dtype=dtype)
        with pytest.warns(RuntimeWarning, match="falling back to the seed"):
            assert ws.prepare([shape], dtype=dtype)[shape] == ws.launch_config(inp)
        with no_resolve(ws):
            assert ws.tuned_launch_config(inp) == ws.launch_config(inp)
        assert not ws._tuned_configs_loaded

    def partial_overlap(self, root, rank):
        a, b = (dist.new_group([0, peer]) for peer in (1, 2))
        attach(root / str(rank))
        if rank != 2:
            with build(group=a, tune_batches=(1,)) as ws:
                ws.tune([4096, 2048], tune_group=a)
        dist.barrier()
        if rank != 1:
            with pytest.warns(RuntimeWarning, match="managed stores differ"):
                ws = build(group=b, tune_batches=(1,))
            with ws:
                self.fallback(ws)
                with pytest.warns(RuntimeWarning, match="managed stores differ"):
                    tune(ws)
                assert ws.tuned_launch_config(INPUT) == CONFIG
                self.fallback(ws, (1, 2048))

    def partial_write(self, root, rank):
        key, directory = str(fields(2)), root / str(rank)
        fresh()
        store = attach(directory)
        fail = patch(
            "flashinfer.autotune_cache._atomic_write_json", side_effect=OSError
        )
        with (
            build() as ws,
            fail if rank else nullcontext(),
            pytest.raises(ValueError, match="1: .*managed cache write failed"),
        ):
            tune(ws)
        assert store._entry_path(key).exists() == (rank == 0)
        fresh()
        store = attach(directory)
        with pytest.warns(RuntimeWarning, match="managed stores differ"):
            ws = build()
        with ws:
            self.fallback(ws)
            tune(ws)
            assert ws._tuned_configs_loaded and store._entry_path(key).exists()
        fresh()
        attach(directory)
        with build() as ws:
            assert ws._tuned_configs_loaded and ws.tuned_launch_config(INPUT) == CONFIG

    def allocation_failures(self, rank):
        t, previous = self.t, dist.new_group([0, 1])
        counts = t.warmup, t.repeat
        with build(False) as ws, patch(TUNE_GROUP, previous):
            for stage in ("tuning batches", "tuning inputs", "tuned lookup"):
                name = "randint" if stage == "tuning inputs" else "empty"
                allocate = getattr(torch, name)
                remaining = 2 if stage == "tuned lookup" else 1

                def fail(*args, **kwargs):
                    nonlocal remaining
                    if args and args[-1] == SHAPE:
                        remaining -= 1
                        if not remaining:
                            raise MemoryError(stage)
                    return allocate(*args, **kwargs)

                fault = patch.object(torch, name, fail) if rank else nullcontext()
                with (
                    fault,
                    pytest.raises(
                        ValueError, match=f"preparing {stage}.*1: .*MemoryError"
                    ),
                ):
                    tune(ws, warmup=1, repeat=1)
                assert (t.warmup, t.repeat) == counts
                assert autotuner.get_autotune_process_group() is previous
                dist.barrier()
            tune(ws)

    def capture(self):
        a, b = (1, 2048), (2, 2048)
        timing = dist.new_group([0, 1])
        for shapes, retry in (
            ([SHAPE], False),
            ([a, SHAPE], False),
            ([a, b], False),
            ([a, b], True),
        ):
            t = fresh(managed=retry)
            with build(False, tune_batches=(1,)) as ws:
                # If only the second shape yields a winner, the first must
                # replay it instead of keeping its provisional seed.
                fail = patch.object(
                    AutoTuner,
                    "_profile_single_kernel",
                    side_effect=[float("inf")] * 3 + [3, 1, 3],
                )
                with (
                    patch(TUNE_GROUP, timing),
                    autotune(True),
                    fail if retry else nullcontext(),
                ):
                    assert ws.prepare(shapes) == dict.fromkeys(shapes, CONFIG)
                with (
                    patch.object(
                        torch.cuda, "is_current_stream_capturing", lambda: True
                    ),
                    patch.object(t, "_lock", object()),
                    patch.object(dist, "all_reduce", side_effect=AssertionError),
                    patch("builtins.open", side_effect=AssertionError),
                ):
                    for shape in shapes:
                        inp = torch.empty(shape, dtype=INPUT.dtype)
                        assert ws.tuned_launch_config(inp) == CONFIG

    def save_errors(self, root, rank):
        def check(ws, reason, retry, fault=None, **kwargs):
            match = f"saving the tuning cache.*0: .*{reason}"
            with (
                fault or nullcontext(),
                pytest.raises(ValueError, match=match) as caught,
            ):
                tune(ws, **kwargs)
            dist.barrier(group=ws.group)
            errors = [None, None]
            dist.all_gather_object(errors, str(caught.value), group=ws.group)
            assert errors[0] == errors[1]
            tune(ws, cache=retry)
            assert read_tactic(retry, str(fields(2))) == WIN

        invalid, valid = root / "invalid.json", root / "valid.json"
        if not rank:
            invalid.write_bytes(b"\xff")
            AutoTuner().save_configs(str(valid))
        dist.barrier()
        fresh()
        with build(False) as ws:
            check(ws, "UnicodeDecodeError", root / "override.json", cache=invalid)

        # A second writer changes the generation both ranks loaded.
        t = fresh()
        with build(valid) as ws:
            t.publish_namespaced_records("test", {"value": 1})
            dist.barrier()
            if not rank:
                writer = AutoTuner()
                assert writer.load_configs(str(valid))
                writer.publish_namespaced_records("test", {"value": 2})
                writer.save_configs(str(valid))
            dist.barrier()
            check(ws, "RuntimeError: .*changed", root / "retry.json")

        for mode in ("bare", "memory", "scoped"):
            t = fresh()
            ctx = scoped_v2(persist=mode == "scoped")
            with nullcontext() if mode == "bare" else ctx:
                ws = build(
                    root / "blocked" / "test.json" if mode == "bare" else invalid
                )
            with ws:
                for obj, name in ((os, "makedirs"), (t, "save_configs")):
                    fault = patch.object(obj, name, side_effect=PermissionError(name))
                    check(ws, name, root / mode / f"{name}.json", fault)
                if mode != "bare":
                    tune(ws, cache=False)
                    dist.barrier()
                    check(ws, "UnicodeDecodeError", root / mode / "retry.json")

    def transitions(self, root, rank):
        t, path = self.t, self.file

        def prepare():
            # A one-sided hot hit would pair the other rank's reduction with this barrier.
            assert ws.prepare([SHAPE])[SHAPE] == tuning.tactic_to_config((0, 16, 128))
            dist.barrier()

        with build(False) as ws:
            assert not ws._tuned_configs_loaded
            write_json(path, {str(fields(2)): [NAME, WIN]})
            assert t.load_configs(str(path))
            assert ws.prepare([SHAPE])[SHAPE] == CONFIG
            assert ws._tuned_configs_loaded
            t.clear_cache()
            with pytest.warns(UserWarning, match="running seed"):
                prepare()
            assert not ws._tuned_configs_loaded
            assert t.load_configs(str(path)) and ws.prepare([SHAPE])[SHAPE] == CONFIG
            t.clear_cache()
            prepare()
            write_json(path, {"_metadata": {"gpu": "stale"}} if rank else {})
            assert t.load_configs(str(path)) == (rank == 0)
            prepare()
            path.unlink()
            a, b = root / "A", root / "B"
            if not rank:
                path.write_text("{}")
            for store in (None, b if rank else a):
                if store:
                    attach(store)
                    prepare()
                with autotune(False, cache=str(path)):
                    pass
                prepare()
            with scoped_v2(root=a):
                prepare()
            prepare()
            attach(a)
            prepare()
        for setup_thread in (False, True):
            fresh()
            with ThreadPoolExecutor(1) as pool, ThreadPoolExecutor(1) as new:
                if setup_thread and rank:
                    pool.submit(attach, a).result()
                else:
                    attach(a)
                    if rank:
                        pool.submit(attach, b, "context").result()
                with build() as ws, pytest.warns(UserWarning, match="running seed"):
                    prepare()
                    with no_resolve(ws):
                        (new if setup_thread else pool).submit(prepare).result()

    def winners(self, root, rank):
        t, path = fresh(), root / "after.json"
        with autotune_v2("replay", persistent_cache=False):
            ws = build(path, tune_batches=(1,))
        with ws:
            tune(ws, cache=False)
            assert not path.exists()
            tune(ws)
            assert path.exists()
            # Both shapes map to batch 1, but the workspace caches each separately.
            a, b = (1, 2048), (2, 2048)
            attach(self.root / "buckets").publish(str(fields(2)), NAME, list(WIN))
            seed = ws.prepare([a])
            assert seed[a] != CONFIG
            if not rank:
                with autotune(True):
                    assert t.choose_one("other", [ws._runner], PLAN, [INPUT])[1] == WIN
                assert t.search_cache(OP, [ws._runner], (SHAPE,), PLAN, [INPUT])[0]
            with no_resolve(ws):
                assert ws.prepare([a]) == seed
                dist.barrier()
            with patch(TUNE_GROUP, ws.group), autotune(True):
                assert ws.prepare([b])[b] == CONFIG
            assert ws.prepare([a])[a] == CONFIG
            dist.barrier()

    def restart(self, rank):
        t, key = fresh(), str(fields(2))
        write_json(self.file, {} if rank else {key: [NAME, WIN, POLICY]})
        assert t.load_configs(str(self.file))
        store = attach()
        if rank:
            store.publish(
                key, NAME, list(WIN), key_fields=fields(2), profiling_policy=POLICY
            )
        with build() as ws:
            self.profile.reset_mock()
            tune(ws)
            assert self.profile.called
            digest = ws._cache_digest()
        t.clear_cache()
        with build() as ws:
            assert ws._tuned_configs_loaded and ws._cache_digest() == digest
            assert ws.prepare([SHAPE])[SHAPE] == CONFIG
            store.publish(key, NAME, list(OTHER if rank else WIN))
            t.clear_cache()
            with pytest.warns(RuntimeWarning, match="managed stores differ"):
                restarted = build()
            with restarted:
                self.fallback(restarted)
            tune(ws)
            assert ws._cache_digest() == digest
            fp16 = str(fields(2, dtype=torch.float16))
            write_json(self.file, {fp16: [NAME, OTHER if rank else WIN]})
            assert t.load_configs(str(self.file))
            with pytest.warns(RuntimeWarning, match="managed stores differ"):
                tune(ws)
            self.fallback(ws, dtype=torch.float16)
            # Corruption of a covered bucket is still fatal on every rank.
            served = ws._served_configs()
            if rank:
                served[key] = (NAME, OTHER)
            with (
                patch.object(ws, "_served_configs", return_value=served),
                pytest.raises(ValueError, match="covered buckets"),
            ):
                tune(ws)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, *sys.argv[1:]]))
