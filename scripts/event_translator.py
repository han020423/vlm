#!/usr/bin/python3
"""IPC 이벤트의 4B 영어 문장을 한국어로 바꿔 붙이는 노드(11/20).

<prefix>/event(std_msgs/String JSON)를 받아 4B 문장(see·implication·situation)에 *_ko를 붙여 <prefix>/event_ko로 낸다.
화면 4B 칸용(11/20): <prefix>/situation(3초마다 4B 결과)도 받아 answer의 문장 번역만 <prefix>/situation_ko로 낸다(사진은 빼고 request_id로 맞춤).
abnormal은 이벤트 바로 아래, blocked·blocked_detail은 detail 안의 문장을 바꾼다. 영어 원문은 그대로 둔다.
번역 모델: quickmt-en-ko를 4B 문장으로 추가 학습한 CTranslate2 int8(models/quickmt_en_ko_ft2_20261119, CPU, 문장당 약 20 ms).
모델이 없거나 번역이 실패해도 이벤트는 *_ko 없이(null) 그대로 낸다. ACS 전달은 막지 않는다.
학습 문장에 없던 영어 단어가 든 문장은 결과 폴더 translate_unknown.jsonl에 남긴다(다음 추가 학습용). 전체 번역은 translate.jsonl.
ctranslate2·sentencepiece는 setup_ipc.sh가 시스템 파이썬과 따로 project_root/.pylib/translate에 설치한다.
"""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import re
import signal
import sys
import time

ROOT = Path(os.environ.get('VLM_PROJECT_ROOT', Path(__file__).resolve().parents[1])).resolve()
MODEL = ROOT / 'models/quickmt_en_ko_ft2_20261119'
PYLIB = ROOT / '.pylib/translate'
KEYS = ('see', 'implication', 'situation')


def words(text):
    return set(re.findall(r'[a-z]+', text.lower()))


class Translator:
    """CTranslate2 번역기. 문장 목록 → 한국어 목록."""

    def __init__(self, model=MODEL, threads=4):
        if PYLIB.is_dir() and str(PYLIB) not in sys.path:
            sys.path.insert(0, str(PYLIB))
        import ctranslate2
        import sentencepiece as spm
        model = Path(model)
        self.name = model.name
        self.src = spm.SentencePieceProcessor(model_file=str(model / 'src.spm.model'))
        self.tgt = spm.SentencePieceProcessor(model_file=str(model / 'tgt.spm.model'))
        self.model = ctranslate2.Translator(str(model), device='cpu', compute_type='int8', intra_threads=threads)
        vocab = model / 'train_vocab.txt'
        self.vocab = set(vocab.read_text(encoding='utf-8').split()) if vocab.is_file() else None

    def __call__(self, texts):
        res = self.model.translate_batch(self.src.encode(texts, out_type=str), beam_size=2, max_decoding_length=128)
        return [self.tgt.decode(r.hypotheses[0]) for r in res]

    def unknown(self, text):
        return sorted(words(text) - self.vocab) if self.vocab is not None else []


def slots(event):
    """번역할 문장 자리 [(담긴 dict, 필드)]. abnormal은 이벤트 자체, 막힘 이벤트는 detail."""
    holders = []
    if event.get('kind') == 'abnormal':
        holders.append(event)
    if isinstance(event.get('detail'), dict):
        holders.append(event['detail'])
    return [(h, k) for h in holders for k in KEYS if isinstance(h.get(k), str) and h[k].strip()]


def translate_event(event, translator, name=None):
    """event(dict)에 *_ko와 translation을 붙인 새 dict와 문장별 기록 목록을 돌려준다. translator가 None이거나 실패하면 *_ko는 None."""
    event = json.loads(json.dumps(event))  # 받은 이벤트는 건드리지 않음
    found = slots(event)
    if not found:
        return event, []
    texts = [h[k] for h, k in found]
    started = time.perf_counter()
    meta = dict(model=getattr(translator, 'name', name))
    try:
        if translator is None:
            raise RuntimeError('번역 모델 없음')
        out = translator(texts)
        if len(out) != len(texts):
            raise RuntimeError(f'번역 수 {len(out)} != 문장 수 {len(texts)}')
    except Exception as exc:  # 번역이 안 돼도 이벤트는 낸다
        out = [None] * len(texts)
        meta['error'] = f'{type(exc).__name__}: {exc}'
    meta['ms'] = round((time.perf_counter() - started) * 1000, 1)
    rows, unknown = [], set()
    for (h, k), text, ko in zip(found, texts, out):
        h[k + '_ko'] = ko
        miss = translator.unknown(text) if translator is not None and hasattr(translator, 'unknown') else []
        unknown |= set(miss)
        rows.append(dict(field=k, text=text, ko=ko, unknown=miss))
    meta['unknown_words'] = sorted(unknown)
    event['translation'] = meta
    return event, rows


def translate_situation(item, translator, name=None):
    """4B 결과(dict, answer 안에 see·implication·situation) → 화면용 작은 dict(request_id·source_id·stamps_ns·*_ko·translation). 문장이 없으면 None."""
    answer = item.get('answer') if isinstance(item.get('answer'), dict) else {}
    # abnormal 이벤트와 같은 자리로 옮겨 translate_event를 그대로 쓴다.
    new, rows = translate_event(dict(kind='abnormal', **{k: answer.get(k) for k in KEYS}), translator, name)
    if not rows:
        return None, []
    out = dict(request_id=item.get('request_id'), source_id=item.get('source_id'), stamps_ns=item.get('stamps_ns'),
               status=item.get('status'), translation=new['translation'], **{k + '_ko': new.get(k + '_ko') for k in KEYS})
    return out, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'config/ipc_vlm.json')
    parser.add_argument('--topic-prefix')
    parser.add_argument('--in-topic', default='event', help='받는 토픽(<prefix>/ 뒤)')
    parser.add_argument('--out-topic', default='event_ko', help='내는 토픽(<prefix>/ 뒤)')
    parser.add_argument('--situation-in', default='situation', help='4B 결과 토픽(<prefix>/ 뒤). 비우면 4B 칸 번역 안 함')
    parser.add_argument('--situation-out', default='situation_ko', help='4B 칸 번역을 내는 토픽(<prefix>/ 뒤)')
    parser.add_argument('--model', type=Path, default=MODEL)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--duration', type=float, default=0)
    parser.add_argument('--output-dir', type=Path)
    from rclpy.utilities import remove_ros_args
    args = parser.parse_args(remove_ros_args(args=sys.argv)[1:])
    prefix = args.topic_prefix or json.loads(args.config.read_text(encoding='utf-8'))['network'].get('topic_prefix', '/vlm_live')
    out = (args.output_dir or ROOT / 'results/ipc_vlm' / ('translate_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))).resolve()
    out.mkdir(parents=True)
    try:
        started = time.perf_counter()
        translator = Translator(args.model, args.threads)
        translator(['Warm up.'])
        print(f'번역 모델 {translator.name} 준비 {(time.perf_counter() - started):.1f}초', flush=True)
    except Exception as exc:
        translator = None
        print(f'번역 모델을 못 열어 한국어 없이 넘깁니다({args.model}): {type(exc).__name__}: {exc}', flush=True)
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from rclpy.signals import SignalHandlerOptions
    from std_msgs.msg import String
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = Node('event_translator')
    stopping = []
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stopping.append(1))
    log = (out / 'translate.jsonl').open('w', buffering=1, encoding='utf-8')
    unknown_log = (out / 'translate_unknown.jsonl').open('w', buffering=1, encoding='utf-8')
    qos = QoSProfile(depth=50, reliability=ReliabilityPolicy.RELIABLE)
    pub = node.create_publisher(String, f'{prefix}/{args.out_topic}', qos)
    counts = dict(events=0, translated=0, unknown=0)

    def on_event(msg):
        try:
            event = json.loads(msg.data)
        except ValueError:
            return
        if not isinstance(event, dict):
            return
        new, rows = translate_event(event, translator, args.model.name)
        pub.publish(String(data=json.dumps(new, ensure_ascii=False)))
        counts['events'] += 1
        if not rows:
            return
        counts['translated'] += 1
        head = dict(time=datetime.now().isoformat(timespec='milliseconds'), kind=new.get('kind'),
                    event_id=new.get('event_id'), stamp_ns=new.get('stamp_ns'), **new['translation'])
        log.write(json.dumps(dict(head, rows=rows), ensure_ascii=False) + '\n')
        for row in rows:
            if row['unknown']:
                counts['unknown'] += 1
                unknown_log.write(json.dumps(dict(head, **row), ensure_ascii=False) + '\n')
        print(f"번역 {new.get('kind')} {new.get('event_id') or ''} {new['translation']['ms']} ms"
              + (f" | 모르는 단어 {','.join(new['translation']['unknown_words'])}" if new['translation']['unknown_words'] else '')
              + (f" | 실패 {new['translation']['error']}" if 'error' in new['translation'] else ''), flush=True)

    node.create_subscription(String, f'{prefix}/{args.in_topic}', on_event, qos)
    if args.situation_in:
        # 화면 4B 칸(11/20): 3초마다 오는 4B 결과의 문장을 번역해 작은 메시지로 낸다. 기록은 translate.jsonl에 kind situation으로.
        sit_pub = node.create_publisher(String, f'{prefix}/{args.situation_out}', qos)

        def on_situation(msg):
            try:
                item = json.loads(msg.data)
            except ValueError:
                return
            if not isinstance(item, dict):
                return
            out_item, rows = translate_situation(item, translator, args.model.name)
            if out_item is None:
                return
            sit_pub.publish(String(data=json.dumps(out_item, ensure_ascii=False)))
            counts['situations'] = counts.get('situations', 0) + 1
            log.write(json.dumps(dict(time=datetime.now().isoformat(timespec='milliseconds'), kind='situation',
                                      request_id=out_item['request_id'], **out_item['translation'], rows=rows), ensure_ascii=False) + '\n')

        node.create_subscription(String, f'{prefix}/{args.situation_in}', on_situation, QoSProfile(depth=5, reliability=ReliabilityPolicy.RELIABLE))
        print(f'4B 칸 번역 | {prefix}/{args.situation_in} → {prefix}/{args.situation_out}', flush=True)
    print(f'이벤트 번역 | {prefix}/{args.in_topic} → {prefix}/{args.out_topic} | {out}', flush=True)
    started = time.monotonic()
    try:
        while not stopping and not (args.duration and time.monotonic() - started >= args.duration):
            rclpy.spin_once(node, timeout_sec=.1)
    finally:
        print(f"이벤트 번역 끝 | 이벤트 {counts['events']} / 번역 {counts['translated']} / 모르는 단어 문장 {counts['unknown']}"
              f" / 4B 칸 {counts.get('situations', 0)}", flush=True)
        log.close()
        unknown_log.close()
        node.destroy_node()
        rclpy.try_shutdown()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
