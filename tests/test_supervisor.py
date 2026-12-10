"""
Tests for utils/supervisor.py and run_app.py - running the API and workers as one.

The restart and on-demand rules run against fake processes and a fake clock. Real child
processes are used for what only a real one can show: that output reaches the log, that stop
kills children, and that they die when the launcher itself is killed.

    python tests/test_supervisor.py
"""

import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("POSTGRES_PASSWORD", "unused-in-tests")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import psutil

import run_app
from utils import supervisor as sup
from utils.supervisor import KillWithParent, Program, Supervisor, console_python


# --------------------------------------------------------------------------- #
# Fakes
# --------------------------------------------------------------------------- #
class FakeProcess:
    _next_pid = 1000

    def __init__(self):
        FakeProcess._next_pid += 1
        self.pid, self.returncode, self.terminated = FakeProcess._next_pid, None, False
        self._handle = 0

    def poll(self):
        return self.returncode

    def terminate(self):
        self.terminated, self.returncode = True, 1

    def kill(self):
        self.terminate()

    def wait(self, timeout=None):
        return self.returncode

    def die(self, code=1):
        self.returncode = code


class FakeLauncher:
    """Stands in for subprocess.Popen; remembers every process it started."""

    def __init__(self, fail_times=0):
        self.started, self.fail_times = [], fail_times

    def __call__(self, args, **kwargs):
        if self.fail_times:
            self.fail_times -= 1
            raise OSError("cannot start")
        process = FakeProcess()
        self.started.append((list(args), process))
        return process

    @property
    def last(self):
        return self.started[-1][1]


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


class NoJob:
    def adopt(self, process):
        return True


def make(programs, **kwargs):
    tmp = tempfile.TemporaryDirectory()
    clock, launcher = Clock(), FakeLauncher(kwargs.pop("fail_times", 0))
    supervisor = Supervisor(programs, tmp.name, clock=clock, popen=launcher, job=NoJob(), **kwargs)
    supervisor._tmp = tmp
    return supervisor, clock, launcher


def running(supervisor, name):
    return next(s for s in supervisor.status() if s["name"] == name)["running"]


# --------------------------------------------------------------------------- #
# Always-on programs
# --------------------------------------------------------------------------- #
def test_every_program_is_started_on_the_first_pass():
    supervisor, _, launcher = make([Program("api", ["a"]), Program("ingest", ["b"])])
    supervisor.poll()
    assert [args for args, _ in launcher.started] == [["a"], ["b"]]


def test_a_program_that_is_running_is_left_alone():
    supervisor, clock, launcher = make([Program("api", ["a"])])
    supervisor.poll()
    for _ in range(5):
        clock.advance(30)
        supervisor.poll()
    assert len(launcher.started) == 1


def test_a_program_that_dies_young_is_restarted_after_a_longer_wait_each_time():
    supervisor, clock, launcher = make([Program("api", ["a"])], restart_delay=2, max_delay=60)
    supervisor.poll()
    waits = []
    for _ in range(7):
        launcher.last.die()
        supervisor.poll()                                  # notices the exit and schedules the restart
        scheduled = supervisor.states[0].next_start - clock.now
        waits.append(scheduled)
        clock.advance(scheduled - 0.5)
        supervisor.poll()
        assert not running(supervisor, "api"), "restarted before its wait was over"
        clock.advance(0.5)
        supervisor.poll()
        assert running(supervisor, "api")
    assert waits == [2, 4, 8, 16, 32, 60, 60], waits


def test_a_program_that_ran_for_a_while_before_dying_restarts_quickly_again():
    supervisor, clock, launcher = make([Program("api", ["a"])], restart_delay=2, stable_after=60)
    supervisor.poll()
    for _ in range(3):                                     # build up a long wait
        launcher.last.die(); supervisor.poll()
        clock.advance(supervisor.states[0].next_start - clock.now); supervisor.poll()
    assert supervisor.states[0].delay == 8
    clock.advance(300)                                     # then it runs happily for five minutes
    launcher.last.die()
    supervisor.poll()
    assert supervisor.states[0].next_start - clock.now == 2


def test_a_program_that_cannot_be_started_is_retried_with_a_growing_wait():
    supervisor, clock, launcher = make([Program("api", ["a"])], fail_times=2, restart_delay=2)
    supervisor.poll()
    assert not running(supervisor, "api") and supervisor.states[0].next_start - clock.now == 2
    clock.advance(2); supervisor.poll()
    assert not running(supervisor, "api") and supervisor.states[0].next_start - clock.now == 4
    clock.advance(4); supervisor.poll()
    assert running(supervisor, "api")


def test_stop_all_terminates_every_child():
    supervisor, _, launcher = make([Program("api", ["a"]), Program("ingest", ["b"])])
    supervisor.poll()
    supervisor.stop_all()
    assert all(process.terminated for _, process in launcher.started)
    assert not any(s["running"] for s in supervisor.status())


def test_an_old_log_is_rolled_over_instead_of_growing_for_ever():
    supervisor, _, _ = make([Program("api", ["a"])])
    log = Path(supervisor.log_dir) / "api.log"
    log.write_bytes(b"x" * (sup.MAX_LOG_BYTES + 1))
    supervisor.poll()
    assert (Path(supervisor.log_dir) / "api.log.1").exists() and log.stat().st_size < 1000


# --------------------------------------------------------------------------- #
# On-demand programs
# --------------------------------------------------------------------------- #
class Work:
    def __init__(self, value=False):
        self.value, self.fail, self.calls = value, False, 0

    def __call__(self):
        self.calls += 1
        if self.fail:
            raise RuntimeError("database unavailable")
        return self.value


def on_demand(**kwargs):
    work = Work()
    supervisor, clock, launcher = make([Program("ocr", ["o"], on_demand=True)], wanted={"ocr": work},
                                       idle_seconds=600, check_every=5, **kwargs)
    return supervisor, clock, launcher, work


def test_an_on_demand_program_stays_off_while_there_is_no_work():
    supervisor, clock, launcher, work = on_demand()
    for _ in range(10):
        clock.advance(10); supervisor.poll()
    assert launcher.started == []


def test_an_on_demand_program_starts_when_work_arrives():
    supervisor, clock, launcher, work = on_demand()
    supervisor.poll()
    work.value = True
    clock.advance(5); supervisor.poll()
    assert len(launcher.started) == 1 and running(supervisor, "ocr")


def test_it_keeps_running_while_there_is_work_however_long_that_takes():
    supervisor, clock, launcher, work = on_demand()
    work.value = True
    supervisor.poll()
    for _ in range(100):
        clock.advance(30); supervisor.poll()               # fifty minutes of work
    assert len(launcher.started) == 1 and running(supervisor, "ocr")


def test_it_is_stopped_only_after_the_idle_time_has_passed():
    supervisor, clock, launcher, work = on_demand()
    work.value = True
    supervisor.poll()
    work.value = False
    clock.advance(5); supervisor.poll()                    # last seen with work at +0 .. +5 is the checked moment
    clock.advance(500); supervisor.poll()
    assert running(supervisor, "ocr"), "stopped before the idle time"
    clock.advance(200); supervisor.poll()
    assert not running(supervisor, "ocr") and launcher.last.terminated


def test_work_arriving_again_starts_it_again_straight_away():
    supervisor, clock, launcher, work = on_demand()
    work.value = True; supervisor.poll()
    work.value = False; clock.advance(5); supervisor.poll()
    clock.advance(700); supervisor.poll()
    assert not running(supervisor, "ocr")
    work.value = True
    clock.advance(5); supervisor.poll()
    assert len(launcher.started) == 2 and running(supervisor, "ocr")


def test_an_unreachable_database_changes_nothing():
    supervisor, clock, launcher, work = on_demand()
    work.value = True; supervisor.poll()
    work.fail = True
    for _ in range(300):
        clock.advance(10); supervisor.poll()               # fifty minutes of failing checks
    assert running(supervisor, "ocr"), "a database blip stopped a program that was working"

    other, clock2, launcher2, work2 = on_demand()
    work2.fail = True
    for _ in range(10):
        clock2.advance(10); other.poll()
    assert launcher2.started == [], "started a program on the strength of a failed check"


def test_the_work_check_is_made_every_few_seconds_not_on_every_pass():
    supervisor, clock, launcher, work = on_demand()
    for _ in range(50):
        clock.advance(0.1); supervisor.poll()              # five seconds in tenths
    assert work.calls <= 2, work.calls


def test_an_on_demand_program_that_crashes_while_there_is_work_is_restarted():
    supervisor, clock, launcher, work = on_demand()
    work.value = True; supervisor.poll()
    launcher.last.die()
    supervisor.poll()
    clock.advance(2); supervisor.poll()
    assert len(launcher.started) == 2 and running(supervisor, "ocr")


def test_an_on_demand_program_without_a_work_check_is_refused():
    try:
        Supervisor([Program("ocr", ["o"], on_demand=True)], tempfile.gettempdir(), job=NoJob())
    except ValueError:
        return
    raise AssertionError("expected ValueError")


# --------------------------------------------------------------------------- #
# Real processes
# --------------------------------------------------------------------------- #
def real_supervisor(programs, tmp, **kwargs):
    return Supervisor(programs, tmp, job=KillWithParent(), **kwargs)


def wait_for(condition, seconds=15):
    deadline = time.time() + seconds
    while time.time() < deadline:
        if condition():
            return True
        time.sleep(0.2)
    return False


def test_a_childs_output_and_errors_reach_its_log_file():
    with tempfile.TemporaryDirectory() as tmp:
        code = "import sys; print('hello from the child'); print('and an error', file=sys.stderr)"
        supervisor = real_supervisor([Program("talker", [sys.executable, "-c", code])], tmp)
        supervisor.poll()
        log = Path(tmp) / "talker.log"
        assert wait_for(lambda: log.exists() and "and an error" in log.read_text(errors="replace"))
        supervisor.stop_all()
        text = log.read_text(errors="replace")
        assert "hello from the child" in text and "starting talker" in text


def test_stop_ends_run_and_kills_the_children():
    with tempfile.TemporaryDirectory() as tmp:
        supervisor = real_supervisor([Program("sleeper", [sys.executable, "-c", "import time; time.sleep(600)"])], tmp)
        supervisor.poll()
        pid = supervisor.states[0].process.pid
        assert psutil.pid_exists(pid)
        supervisor.stop()
        supervisor.run(tick=0.05)                          # returns at once, and stops the children on the way out
        assert wait_for(lambda: not psutil.pid_exists(pid), 10)


def test_children_die_when_the_launcher_itself_is_killed():
    """The Task Scheduler ends a task abruptly; without the job object its children would live on."""
    with tempfile.TemporaryDirectory() as tmp:
        launcher_code = (
            "import sys, time; sys.path.insert(0, %r)\n"
            "from utils.supervisor import Program, Supervisor, KillWithParent\n"
            "s = Supervisor([Program('sleeper', [sys.executable, '-c', 'import time; time.sleep(600)'])], %r, job=KillWithParent())\n"
            "s.poll(); print(s.states[0].process.pid, flush=True); time.sleep(600)\n" % (str(ROOT), tmp))
        parent = subprocess.Popen([sys.executable, "-c", launcher_code], stdout=subprocess.PIPE, text=True)
        try:
            child_pid = int(parent.stdout.readline())
            assert psutil.pid_exists(child_pid)
            parent.kill()                                  # no chance to clean up
            parent.wait()
            assert wait_for(lambda: not psutil.pid_exists(child_pid), 10), "the child outlived the launcher"
        finally:
            if parent.poll() is None:
                parent.kill()


def test_pythonw_children_get_the_console_python():
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "python.exe").write_bytes(b"")
        assert console_python(str(Path(tmp) / "pythonw.exe")) == str(Path(tmp) / "python.exe")
        assert console_python(str(Path(tmp) / "python.exe")) == str(Path(tmp) / "python.exe")


# --------------------------------------------------------------------------- #
# run_app.py
# --------------------------------------------------------------------------- #
def names(programs):
    return [p.name for p in programs]


def test_run_app_starts_the_api_and_three_workers_with_ocr_on_demand_by_default():
    programs, wanted = run_app.build_programs("on-demand")
    assert names(programs) == ["api", "ingest", "match", "maintenance", "ocr"]
    assert [p.on_demand for p in programs] == [False, False, False, False, True]
    assert set(wanted) == {"ocr"}


def test_run_app_ocr_always_has_no_work_check_and_off_leaves_it_out():
    programs, wanted = run_app.build_programs("always")
    assert names(programs)[-1] == "ocr" and not programs[-1].on_demand and wanted == {}
    programs, wanted = run_app.build_programs("off")
    assert "ocr" not in names(programs) and wanted == {}


def test_run_app_runs_the_real_entry_points_with_the_right_arguments():
    programs, _ = run_app.build_programs("on-demand")
    by_name = {p.name: list(p.args)[1:] for p in programs}
    assert by_name["api"] == [str(ROOT / "run_api.py")]
    assert by_name["ocr"] == [str(ROOT / "run_worker.py"), "ocr"]
    assert all(Path(a).exists() for args in by_name.values() for a in args[:1])


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items())
             if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"  ok    {name}")
        except Exception as exc:  # noqa: BLE001 - report every failure, keep going
            failed += 1
            print(f"  FAIL  {name}: {type(exc).__name__}: {exc}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
