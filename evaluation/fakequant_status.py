"""Jetson 4B가 위험을 놓친 원인이 INT4 양자화인지 Jetson 실행기인지 가른다(Ubuntu-22.04 .venv-awq-host, 개발 PC GPU).

fp16: 원본 4B를 fp16으로 읽어 묻는다(Jetson 엔진과 같은 자료형, 양자화 없음).
fakequant: Jetson용과 같은 절차(int4_awq, MMMU 128장, 512px)로 보정한 직후, 내보내기 대신 가짜 양자화 상태 그대로 묻는다.
질문은 time_status_jetson.py와 같은 98개(쓰러짐 10, 위험 14, 실제 기록 25 × photo/hints), 사진 처리는 run_status_vlm.py와 같다.
실행: python evaluation/fakequant_status.py --mode fakequant --out results/qwen3vl4b_awq_20261109
"""
import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation.run_real_event_vlm import parse
from evaluation.run_status_vlm import RAW, SRC, change
from evaluation.time_status_jetson import jobs

MODEL = ROOT / 'models/qwen3vl4b_source_ebb281ec'


class Done(Exception):
    pass


def ask_all(model, processor, path):
    import torch
    from PIL import Image
    events = {e['id']: e for e in json.loads((SRC['real'] / 'events.json').read_text(encoding='utf-8'))}
    model.eval()
    with path.open('w', encoding='utf-8') as log:
        for group, name, variant, text in jobs():
            if group == 'real':
                pics = [Image.open(SRC['real'] / 'images' / f'{n}.png').convert('RGB') for n in events[name]['files']]
            else:
                base = Image.open(RAW[group] / f'{name}.png').convert('RGB').resize((512, 384), Image.BOX)
                pics = [base, base, Image.open(SRC[group] / 'images' / f'{name}.png').convert('RGB')]
            content = [{'type': 'image', 'image': p} for p in pics] + [{'type': 'text', 'text': change(text)}]
            enc = processor.apply_chat_template([{'role': 'user', 'content': content}], add_generation_prompt=True, tokenize=True,
                                                return_dict=True, return_tensors='pt').to(model.device)
            enc['pixel_values'] = enc['pixel_values'].to(next(model.parameters()).dtype)
            tick = time.time()
            with torch.no_grad():
                out = model.generate(**enc, max_new_tokens=170, do_sample=False)
            reply = processor.batch_decode(out[:, enc['input_ids'].shape[1]:], skip_special_tokens=True)[0]
            obj, status = parse(reply)
            log.write(json.dumps(dict(group=group, id=name, variant=variant, ms=(time.time() - tick) * 1000, status=status, parsed=obj, raw=reply), ensure_ascii=False) + '\n')
            log.flush()
            print(group, name, variant, status, (obj or {}).get('status'), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--mode', choices=('fp16', 'fakequant'), required=True)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor
    processor = AutoProcessor.from_pretrained(str(MODEL))
    path = a.out / f'rows_pc_{a.mode}.jsonl'
    if a.mode == 'fp16':
        model = AutoModelForImageTextToText.from_pretrained(str(MODEL), dtype=torch.float16, device_map='cuda')
        ask_all(model, processor, path)
        return
    sys.path.insert(0, str(ROOT / 'scripts'))
    from quantize_vlm_awq import resize_calibration_images
    from tensorrt_edgellm.quantization import quantize as Q
    from tensorrt_edgellm.quantization.datasets import resolve_dataset

    def evaluate_instead_of_export(model, *args, **kwargs):
        ask_all(model, processor, path)
        raise Done

    Q.export_hf_checkpoint = evaluate_instead_of_export
    source = resolve_dataset('mmmu', 'image')
    try:
        Q.quantize_and_export(model_dir=str(MODEL), output_dir=str(a.out / 'fakequant_unused'), quantization='int4_awq', dtype='fp16', device='cuda',
                              image_dataset=lambda: resize_calibration_images(source, 512), num_samples=128)
    except Done:
        pass


if __name__ == '__main__':
    main()
