#!/usr/bin/python3
"""상태 안내 LLM 노드(12/09, 구조 변경 A). IPC 상태 안내 노드(amr_status_voice, backend ros_action)의 문장 만들기 요청을
ROS 2 액션(amr_llm_msgs/action/GenerateText)으로 받아 젯슨 Edge-LLM(Qwen3-1.7B INT4, --context-cache)으로 답한다.

jetson_situation.py와 같은 구조: 시스템 Python은 ROS만, 자식 프로세스(--worker)는 VLM 가상환경(설정 jetson.python)에서 모델만.
모델 올리기·생성 코드는 amr 저장소 tools/jetson/amr_status_llm/sv_llm_server.py(0.26.0)의 Model과 같다(그 파일에서 옮김).
- 우선순위 줄: 목표의 priority가 작을수록 먼저(IPC 기본 public 0 > control 1 > summary 2), 같으면 먼저 온 것.
- 취소: 줄에서 기다리는 목표는 바로 빼고 canceled로 끝낸다. 이미 생성 중인 목표는 Edge-LLM 생성을 중간에 끊지 못해(LLM.chat 한 번이 끝까지 돈다)
  끝난 뒤 결과를 버리고 canceled로 끝낸다(cancel_running 수로 기록).
- /diagnostics: name 'jetson_llm' — 준비 여부, 대기 수, 생성 중 여부, 처리·취소 수, 최근 ms.
- 두 번 켜짐 방지: .cache/ipc_vlm/llm.lock(flock). 결과 폴더 results/ipc_vlm/llm_<시각>/(requests.jsonl, model.log, session.json).
- --fake-model: 개발 PC 시험용(Edge-LLM 없이 받은 글 앞부분을 돌려줌).
"""
import argparse
from datetime import datetime
import heapq
import itertools
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
import uuid

ROOT = Path(os.environ.get('VLM_PROJECT_ROOT', Path(__file__).resolve().parents[1])).resolve()
DEFAULT_MODEL = Path.home() / 'amr_status_llm/models/Qwen3-1.7B_int4_awq'
DEFAULT_ENGINES = Path.home() / 'amr_status_llm/engines'  # 0.26.0 서버가 이미 만든 엔진을 그대로 씀
ACTION = '/amr/llm/generate_text'


# ---------------- 자식: 모델 ----------------
class Model:
    """sv_llm_server.py(0.26.0) Model과 같음."""

    def __init__(self, path, engines, context_cache=True):
        from experimental.server import LLM, SamplingParams
        self.SP = SamplingParams
        kw = {'context_cache_config': {'enabled': True}} if context_cache else {}
        self.m = LLM(model=str(path), cache_dir=str(engines), engine_cache_max_size_gb=12, max_input_len=4096,
                     max_kv_cache_capacity=4096, max_batch_size=1, **kw)
        self.reuse = context_cache
        self.sys_role = True
        self.name = Path(path).name + '(edge-llm)'

    def _msgs(self, system, user, shots):
        tx = lambda s: [{'type': 'text', 'text': s}]  # noqa: E731
        turns = []
        for u, a in shots:
            turns += [{'role': 'user', 'content': tx(u)}, {'role': 'assistant', 'content': tx(a)}]
        if self.sys_role:
            return [{'role': 'system', 'content': tx(system)}] + turns + [{'role': 'user', 'content': tx(user)}]
        if turns:
            turns[0] = {'role': 'user', 'content': tx(system + '\n\n' + shots[0][0])}
            return turns + [{'role': 'user', 'content': tx(user)}]
        return [{'role': 'user', 'content': tx(system + '\n\n' + user)}]

    def chat(self, system, user, max_tokens, shots):
        sp = self.SP(max_tokens=max_tokens, temperature=0, top_k=-1, seed=1, reuse_context=self.reuse)
        try:
            r = self.m.chat(self._msgs(system, user, shots), sp)
        except Exception:
            if not self.sys_role:
                raise
            self.sys_role = False
            r = self.m.chat(self._msgs(system, user, shots), sp)
        reused = False
        if self.reuse:
            try:
                cc = self.m.get_context_cache_metrics()
                reused = bool(getattr(cc, 'matched_tokens', 0) or getattr(cc, 'reused_tokens', 0))
            except Exception:
                pass
        return r.text, int(getattr(r, 'prompt_tokens', 0) or 0), len(r.token_ids), reused


class FakeModel:
    name = 'fake'

    def chat(self, system, user, max_tokens, shots):
        time.sleep(float(os.environ.get('JETSON_LLM_FAKE_S', '0.2')))
        return 'ok: ' + user[:20], 0, 0, False


def model_worker(args):
    """모델을 한 번 올리고, 표준 입력 요청 한 줄마다 답 한 줄."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    wire = os.fdopen(os.dup(sys.stdout.fileno()), 'w', buffering=1)

    def send(v):
        wire.write(json.dumps(v, ensure_ascii=False) + '\n')
        wire.flush()
    with (args.output_dir / 'model.log').open('a', buffering=1) as log:
        os.dup2(log.fileno(), 1)
        os.dup2(log.fileno(), 2)
        t0 = time.monotonic()
        try:
            m = FakeModel() if args.fake_model else Model(args.model, args.engines, not args.no_context_cache)
            if not args.fake_model:
                m.chat('Answer briefly.', 'Say ok.', 4, [])
        except Exception as e:
            send({'kind': 'fatal', 'error': repr(e)})
            return 1
        send({'kind': 'ready', 'load_seconds': round(time.monotonic() - t0, 1), 'name': m.name})
        for line in sys.stdin:
            r = json.loads(line)
            t1 = time.monotonic()
            try:
                text, tin, tout, reused = m.chat(r['system'], r['user'], r['max_tokens'], [tuple(x) for x in r['shots']])
                send({'kind': 'result', 'id': r['id'], 'ok': True, 'text': text, 'prompt_tokens': tin, 'generated_tokens': tout,
                      'llm_ms': (time.monotonic() - t1) * 1e3, 'cache_reused': reused})
            except Exception as e:
                send({'kind': 'result', 'id': r['id'], 'ok': False, 'text': '', 'error': repr(e)[:200], 'llm_ms': (time.monotonic() - t1) * 1e3})
    return 0


# ---------------- ROS: 액션 서버 ----------------
class Jobs:
    """우선순위 줄(ROS 없음, 시험 가능). put/cancel/next/finish."""

    def __init__(self):
        self.heap, self.seq, self.lock = [], itertools.count(), threading.Lock()
        self.items, self.running = {}, None

    def put(self, job):
        with self.lock:
            self.items[job['id']] = job
            heapq.heappush(self.heap, (job['priority'], next(self.seq), job['id']))

    def position(self, jid):
        with self.lock:
            if self.running == jid:
                return 0
            order = sorted(self.heap)
            return next((i for i, (_, _, x) in enumerate(order) if x == jid), -1)

    def cancel(self, jid):
        """대기 중이면 빼고 True, 생성 중이면 표시만 하고 False."""
        with self.lock:
            job = self.items.get(jid)
            if job is None:
                return True
            if self.running == jid:
                job['cancel_running'] = True
                return False
            self.heap = [h for h in self.heap if h[2] != jid]
            heapq.heapify(self.heap)
            self.items.pop(jid, None)
            return True

    def next(self):
        with self.lock:
            while self.heap:
                _, _, jid = heapq.heappop(self.heap)
                if jid in self.items:
                    self.running = jid
                    return self.items[jid]
            return None

    def finish(self, jid):
        with self.lock:
            self.running = None
            return self.items.pop(jid, None)

    def waiting(self):
        with self.lock:
            return len(self.heap)


def serve(args):
    import rclpy
    from rclpy.action import ActionServer, CancelResponse, GoalResponse
    from rclpy.callback_groups import ReentrantCallbackGroup
    from rclpy.executors import MultiThreadedExecutor
    from rclpy.signals import SignalHandlerOptions
    from amr_llm_msgs.action import GenerateText
    from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue

    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = rclpy.create_node('jetson_llm')
    stopped = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stopped.set())
    jobs = Jobs()
    systems = {}  # system_id → 본문(한 번 받으면 다음부터 id만으로)
    st = {'ready': False, 'name': '', 'served': 0, 'failed': 0, 'canceled_waiting': 0, 'canceled_running': 0, 'last_ms': None,
          'error': None}
    req_log = (args.output_dir / 'requests.jsonl').open('a', buffering=1)
    session = {'role': 'jetson_llm', 'started': datetime.now().isoformat(), 'model': str(args.model), 'engines': str(args.engines),
               'action': args.action, 'fake': args.fake_model, 'context_cache': not args.no_context_cache}
    (args.output_dir / 'session.json').write_text(json.dumps(session, ensure_ascii=False, indent=2))

    env = dict(os.environ)
    if args.fake_model:
        interpreter = Path(sys.executable)
    else:
        cfg = json.loads(args.config.read_text())['jetson']
        interpreter = (ROOT / cfg['python']).absolute()
        env['PYTHONPATH'] = str(ROOT / '.cache/video/python')
        env['CUDA_CACHE_PATH'] = str(ROOT / '.cache/cuda_speed14')
    cmd = [str(interpreter), str(Path(__file__).resolve()), '--worker', '--output-dir', str(args.output_dir), '--model', str(args.model),
           '--engines', str(args.engines)] + (['--fake-model'] if args.fake_model else []) + (['--no-context-cache'] if args.no_context_cache else [])
    worker = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env,
                              cwd=ROOT)
    results, wake = {}, threading.Condition()

    def read_worker():
        try:
            for line in worker.stdout:
                item = json.loads(line)
                if item['kind'] == 'ready':
                    st.update(ready=True, name=item['name'])
                    print(f"LLM_READY {item['load_seconds']:.1f}s {item['name']}", flush=True)
                elif item['kind'] == 'fatal':
                    st['error'] = item['error']
                    print('LLM 모델 오류:', item['error'], flush=True)
                    stopped.set()
                else:
                    with wake:
                        results[item['id']] = item
                        wake.notify_all()
        except Exception as e:
            st['error'] = repr(e)
            stopped.set()

    def dispatch():
        while not stopped.is_set():
            if not st['ready']:
                time.sleep(.05)
                continue
            job = jobs.next()
            if job is None:
                time.sleep(.005)
                continue
            job['started'] = time.monotonic()
            worker.stdin.write(json.dumps({'id': job['id'], 'system': job['system'], 'user': job['user'], 'max_tokens': job['max_tokens'],
                                           'shots': job['shots']}, ensure_ascii=False) + '\n')
            worker.stdin.flush()
            with wake:
                while job['id'] not in results and not stopped.is_set():
                    wake.wait(.1)
            jobs.finish(job['id'])
            job['done'].set()

    def goal_cb(goal):
        return GoalResponse.ACCEPT

    def cancel_cb(handle):
        return CancelResponse.ACCEPT

    def execute(handle):
        g = handle.request
        jid = uuid.uuid4().hex[:12]
        system = g.system or systems.get(g.system_id, '')
        if g.system_id and g.system:
            systems[g.system_id] = g.system
        res = GenerateText.Result()
        if not system:
            handle.abort()
            res.error = f'모르는 system_id: {g.system_id}'
            return res
        job = {'id': jid, 'priority': int(g.priority), 'system': system, 'user': g.user, 'max_tokens': int(g.max_tokens or 160),
               'shots': [[u, a] for u, a in zip(g.shot_user, g.shot_answer)], 'put': time.monotonic(), 'done': threading.Event()}
        jobs.put(job)
        fb = GenerateText.Feedback()
        last_fb = 0.
        while not job['done'].is_set():
            if handle.is_cancel_requested:
                if jobs.cancel(jid):  # 대기 중이면 바로 빠짐
                    st['canceled_waiting'] += 1
                    handle.canceled()
                    res.error = 'canceled while queued'
                    req_log.write(json.dumps({'t': time.time(), 'id': jid, 'kind': g.kind, 'priority': g.priority, 'canceled': 'queued',
                                              'request_id': g.request_id}) + '\n')
                    return res
            now = time.monotonic()
            if now - last_fb >= .5:
                last_fb = now
                fb.state = 'running' if job.get('started') else 'queued'
                fb.queue_position = max(0, jobs.position(jid))
                handle.publish_feedback(fb)
            job['done'].wait(.02)
        with wake:
            item = results.pop(jid)
        q_ms = (job['started'] - job['put']) * 1e3
        st['last_ms'] = round(item.get('llm_ms', 0))
        rec = {'t': time.time(), 'id': jid, 'request_id': g.request_id, 'kind': g.kind, 'priority': g.priority, 'queue_ms': round(q_ms),
               'llm_ms': round(item.get('llm_ms', 0)), 'ok': item['ok'], 'cache_reused': item.get('cache_reused'),
               'prompt_tokens': item.get('prompt_tokens'), 'generated_tokens': item.get('generated_tokens')}
        if handle.is_cancel_requested or job.get('cancel_running'):
            st['canceled_running'] += 1
            rec['canceled'] = 'running'
            req_log.write(json.dumps(rec) + '\n')
            handle.canceled()
            res.error = 'canceled while running (result dropped)'
            return res
        req_log.write(json.dumps(rec) + '\n')
        res.ok, res.text, res.error = item['ok'], item.get('text', ''), item.get('error', '')
        res.prompt_tokens, res.generated_tokens = int(item.get('prompt_tokens') or 0), int(item.get('generated_tokens') or 0)
        res.queue_ms, res.llm_ms, res.cache_reused = float(q_ms), float(item.get('llm_ms', 0)), bool(item.get('cache_reused'))
        if item['ok']:
            st['served'] += 1
            handle.succeed()
        else:
            st['failed'] += 1
            handle.abort()
        return res

    cg = ReentrantCallbackGroup()
    ActionServer(node, GenerateText, args.action, execute_callback=execute, goal_callback=goal_cb, cancel_callback=cancel_cb,
                 callback_group=cg)
    diag = node.create_publisher(DiagnosticArray, '/diagnostics', 10)

    def publish_diag():
        d = DiagnosticStatus(name='jetson_llm', hardware_id='jetson')
        d.level = DiagnosticStatus.ERROR if st['error'] else (DiagnosticStatus.OK if st['ready'] else DiagnosticStatus.WARN)
        d.message = st['error'] or ('ready' if st['ready'] else 'loading')
        d.values = [KeyValue(key=k, value=str(v)) for k, v in (('model', st['name']), ('waiting', jobs.waiting()),
                    ('running', jobs.running is not None), ('served', st['served']), ('failed', st['failed']),
                    ('canceled_waiting', st['canceled_waiting']), ('canceled_running', st['canceled_running']), ('last_ms', st['last_ms']))]
        a = DiagnosticArray(status=[d])
        a.header.stamp = node.get_clock().now().to_msg()
        diag.publish(a)
    node.create_timer(1.0, publish_diag, callback_group=cg)
    threading.Thread(target=read_worker, daemon=True).start()
    threading.Thread(target=dispatch, daemon=True).start()
    ex = MultiThreadedExecutor(num_threads=8)
    ex.add_node(node)
    print(f'상태 안내 LLM 노드 준비 중 | 액션 {args.action} | 결과 {args.output_dir}', flush=True)
    code = 0
    try:
        while not stopped.is_set():
            ex.spin_once(timeout_sec=.1)
            if worker.poll() is not None:
                st['error'] = f'모델 프로세스 종료: {worker.returncode}; model.log 확인'
                print(st['error'], flush=True)
                code = 1
                break
    finally:
        try:
            publish_diag()
        except Exception:
            pass
        try:
            worker.stdin.close()
            worker.wait(timeout=10)
        except (OSError, subprocess.TimeoutExpired):
            worker.kill()
        session.update(ended=datetime.now().isoformat(), **{k: v for k, v in st.items() if k != 'ready'})
        (args.output_dir / 'session.json').write_text(json.dumps(session, ensure_ascii=False, indent=2))
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return code or (1 if st['error'] else 0)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config', type=Path, default=ROOT / 'config/ipc_vlm.json')
    ap.add_argument('--model', type=Path, default=DEFAULT_MODEL)
    ap.add_argument('--engines', type=Path, default=DEFAULT_ENGINES)
    ap.add_argument('--action', default=ACTION)
    ap.add_argument('--no-context-cache', action='store_true')
    ap.add_argument('--fake-model', action='store_true')
    ap.add_argument('--output-dir', type=Path)
    ap.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    if '--worker' in sys.argv:
        args = ap.parse_args()
    else:
        from rclpy.utilities import remove_ros_args
        args = ap.parse_args(remove_ros_args(args=sys.argv)[1:])
    if not args.worker:
        import fcntl
        lock_dir = ROOT / '.cache/ipc_vlm'
        lock_dir.mkdir(parents=True, exist_ok=True)
        lock = (lock_dir / 'llm.lock').open('a')
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print('상태 안내 LLM 노드가 이미 실행 중입니다.', flush=True)
            return 73
    args.output_dir = (args.output_dir or ROOT / 'results/ipc_vlm' / ('llm_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))).resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    return model_worker(args) if args.worker else serve(args)


if __name__ == '__main__':
    sys.exit(main())
