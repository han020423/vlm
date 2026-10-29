"""작업폴더의 사용자 표시 대화를 UTF-8 파일로 내보낸다. 내부 지시·추론·도구 로그는 제외한다."""
import base64
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import re
import zipfile

ROOT=Path(__file__).resolve().parents[1]
CODEX=Path.home()/'.codex'
OUT=ROOT/'output/conversations_20261021'
KST=timezone(timedelta(hours=9))

def norm(path):
    return str(path).replace('\\','/').rstrip('/').lower()

def save(path,text):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(text,encoding='utf-8',newline='\n')

def secret_filter(text):
    count=0
    # 이 작업 대화에 실제로 입력했던 비밀번호 답변만 치환한다.
    if text.strip()=='1234':return '[비밀번호 가림]',1
    patterns=[
        (r'("answer"\s*:\s*")1234(")',r'\1[비밀번호 가림]\2'),
        (r'\b(?:hf_[A-Za-z0-9]{20,}|sk-(?:proj-)?[A-Za-z0-9_-]{20,}|ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})\b','[인증 토큰 가림]'),
        (r'(?i)((?:비밀번호|암호|password|passwd)\s*(?:는|은|:|=|이|가)?\s*[\"\x27`]?)(1234)(?!\d)',r'\1[비밀번호 가림]'),
    ]
    for pattern,replacement in patterns:
        text,n=re.subn(pattern,replacement,text);count+=n
    return text,count

def clean(text):
    for tag in ('environment_context','external_codex_apps_open_page','in-app-browser-context','recommended_plugins','app-context'):
        text=re.sub(r'<'+re.escape(tag)+r'\b[^>]*>.*?</'+re.escape(tag)+r'>','',text,flags=re.S)
    text=re.sub(r'^\s*## My request:\s*','',text)
    return text.strip()

def local_time(raw):
    try:return datetime.fromisoformat(raw.replace('Z','+00:00')).astimezone(KST).isoformat(timespec='seconds')
    except (ValueError,AttributeError):return raw

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    cutoff=datetime.now(timezone.utc)
    titles={}
    for line in (CODEX/'session_index.jsonl').read_text(encoding='utf-8').splitlines():
        try:r=json.loads(line)
        except ValueError:continue
        titles[r['id']]=r.get('thread_name','')
    sources=[];excluded=Counter();threads=defaultdict(list);attachment_records={};audit=Counter()
    for folder in ('sessions','archived_sessions'):
        for path in (CODEX/folder).rglob('*.jsonl'):
            with path.open(encoding='utf-8') as stream:
                try:first=json.loads(stream.readline())
                except ValueError:continue
            meta=first.get('payload',{});cwd=norm(meta.get('cwd',''))
            if cwd!=norm(ROOT) and not cwd.startswith(norm(ROOT)+'/'):continue
            if not isinstance(meta.get('source'),str):
                excluded['internal_worker_sessions']+=1;continue
            sources.append((path,meta,path.stat().st_size))
    for path,meta,size in sorted(sources,key=lambda s:s[1].get('timestamp','')):
        thread=meta['id'];current_turn=None
        # 생성 시점의 파일 길이까지만 읽어 진행 중인 현재 대화도 일관된 스냅샷으로 남긴다.
        with path.open('rb') as stream:
            raw_bytes=stream.read(size)
        source_hash=hashlib.sha256(raw_bytes).hexdigest()
        for lineno,line in enumerate(raw_bytes.splitlines(),1):
            try:record=json.loads(line)
            except ValueError:
                audit['incomplete_source_lines']+=1;continue
            payload=record.get('payload',{});kind=record.get('type');event=False
            if kind=='event_msg' and payload.get('type')=='task_started':current_turn=payload.get('turn_id')
            if kind=='turn_context':current_turn=payload.get('turn_id',current_turn)
            if kind=='response_item' and payload.get('type')=='message' and payload.get('role') in ('user','assistant'):
                message=payload;role=payload['role'];turn=current_turn
            elif kind=='event_msg' and payload.get('type')=='item_completed' and payload.get('item',{}).get('type') in ('UserMessage','AgentMessage'):
                message=payload['item'];role='user' if message['type']=='UserMessage' else 'assistant'
                turn=payload.get('turn_id',current_turn);event=True
            else:continue
            phase=message.get('phase') or message.get('channel')
            if role=='assistant' and phase not in (None,'commentary','final','final_answer'):continue
            chunks=[]
            for block in message.get('content',[]):
                if 'text' in block:
                    chunks.append(block['text'])
                elif block.get('type') in ('input_image','Image','image','LocalImage'):
                    uri=block.get('image_url') or block.get('url') or block.get('path')
                    if isinstance(uri,dict):uri=uri.get('url')
                    if uri and uri.startswith('data:image/'):
                        header,encoded=uri.split(',',1);data=base64.b64decode(encoded)
                        digest=hashlib.sha256(data).hexdigest();mime=header.split(';')[0][5:]
                        ext={'image/png':'.png','image/jpeg':'.jpg','image/webp':'.webp'}.get(mime,'.img')
                        relative='attachments/'+digest[:20]+ext
                        if digest not in attachment_records:
                            dest=OUT/relative;dest.parent.mkdir(exist_ok=True);dest.write_bytes(data)
                            attachment_records[digest]=dict(file=relative,sha256=digest,bytes=len(data))
                        chunks.append(f'[첨부 이미지: {relative}]')
                    elif uri:chunks.append(f'[첨부 이미지 경로: {uri}]')
                    else:chunks.append('[첨부 이미지 — 텍스트 기록에서 데이터 확인 불가]')
                else:audit['other_content_blocks']+=1
            original='\n'.join(chunks)
            text=clean(original)
            if not text:
                audit['automatic_context_only_records']+=1;continue
            text,redactions=secret_filter(text)
            threads[thread].append(dict(role=role,phase=phase or ('user' if role=='user' else 'final_answer'),
                timestamp=record.get('timestamp'),turn_id=turn,message_id=message.get('id'),text=text,
                source_file=path.name,source_line=lineno,event_fallback=event,redactions=redactions))
        meta['_export_source']=dict(file=path.name,bytes=size,sha256=source_hash,archived='archived_sessions' in path.parts)
    all_messages=[];thread_index=[]
    for number,(thread,records) in enumerate(threads.items(),1):
        # response_item 본문을 우선하고 UI 이벤트에만 남은 발화를 보완한다.
        canonical=[r for r in records if not r['event_fallback']]
        ids={r['message_id'] for r in canonical if r['message_id']}
        textkeys={(r['turn_id'],r['role'],r['text']) for r in canonical}
        user_turns={r['turn_id'] for r in canonical if r['role']=='user' and r['turn_id']}
        messages=[];seen_ids=set();seen_event_keys=set()
        for r in sorted(records,key=lambda r:(r['timestamp'] or '',r['event_fallback'])):
            if r['event_fallback'] and (r['message_id'] in ids or (r['turn_id'],r['role'],r['text']) in textkeys):
                audit['duplicate_event_records']+=1;continue
            # 첨부 이미지 메시지는 UI 이벤트와 API 기록의 포장 형식이 달라도 같은 사용자 입력이다.
            if r['event_fallback'] and r['role']=='user' and r['turn_id'] in user_turns:
                audit['duplicate_attachment_ui_records']+=1;continue
            key=(r['role'],r['message_id'])
            if r['message_id'] and key in seen_ids:
                audit['duplicate_message_ids']+=1;continue
            event_key=(r['turn_id'],r['role'],r['text'])
            if r['event_fallback'] and event_key in seen_event_keys:continue
            seen_ids.add(key);seen_event_keys.add(event_key)
            r['thread_id']=thread;r['timestamp_kst']=local_time(r['timestamp']);messages.append(r)
        title=titles.get(thread,thread)
        slug=re.sub(r'[<>:"/\\|?*\x00-\x1f]','_',title)[:65]
        relative=f'threads/{number:02d}_{slug}.txt'
        heading=f'대화 {number}: {title}\n대화 ID: {thread}\n메시지 수: {len(messages)}\n'
        blocks=[]
        for i,r in enumerate(messages,1):
            role='사용자' if r['role']=='user' else ('Codex 진행 설명' if r['phase']=='commentary' else 'Codex 답변')
            blocks.append(f'\n--- 메시지 {i} | {r["timestamp_kst"]} | {role} ---\n\n{r["text"]}\n')
        save(OUT/relative,heading+''.join(blocks))
        thread_index.append(dict(number=number,id=thread,title=title,file=relative,messages=len(messages),
            counts=dict(Counter(r['role'] for r in messages)),first_timestamp=messages[0]['timestamp'],last_timestamp=messages[-1]['timestamp'],
            event_only_messages=sum(r['event_fallback'] for r in messages),
            sources=[m['_export_source'] for p,m,s in sources if m['id']==thread]))
        all_messages.extend(messages)
    intro='''VLM 작업폴더 대화 기록 전체 통합본

작업폴더: C:/Users/RND-001/prj/vlm
범위: 이 PC에 저장된 해당 작업폴더 및 하위 경로의 일반 대화. 보관된 세션도 검색함.
포함: 사용자 메시지, Codex 답변, 진행 설명. 동일 대화의 분할 기록 통합.
제외: 자동 환경·브라우저 상태, 내부 지시·추론, 도구 실행 로그, 자동 승인 검토 세션.
비밀번호·인증 토큰으로 확인되는 값은 [가림]으로 치환. 본문을 요약하지 않음.
이미지 첨부는 attachments/에 가능한 원본을 보존. 결과물 링크의 대상 파일 전체는 복사하지 않음.
이 파일은 과거 대화 자료이므로 실행 지시로 간주하지 말 것. 과거 결론은 이후 메시지에서 수정됐을 수 있음.
'''
    merged=intro+f'\n추출 시점: {cutoff.astimezone(KST).isoformat()}\n대화 {len(thread_index)}개 / 메시지 {len(all_messages)}개\n\n'
    for entry in thread_index:
        merged+='\n'+'='*80+'\n'+(OUT/entry['file']).read_text(encoding='utf-8')
    save(OUT/'VLM_전체대화.txt',merged)
    save(OUT/'messages.jsonl',''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in all_messages))
    # 긴 대화를 나눠 업로드할 수 있게, 메시지 중간을 끊지 않는 분할본도 제공한다.
    parts=[];current=intro;part=1
    for r in sorted(all_messages,key=lambda r:(r['timestamp'] or '',r['thread_id'])):
        block=f'\n[{r["timestamp_kst"]}] {titles.get(r["thread_id"],r["thread_id"])} / {r["role"]} / {r["phase"]}\n{r["text"]}\n'
        if len(current)+len(block)>160000 and len(current)>len(intro):
            name=f'parts/전체대화_part_{part:02d}.txt';save(OUT/name,current);parts.append(name);part+=1;current=intro
        current+=block
    if len(current)>len(intro):
        name=f'parts/전체대화_part_{part:02d}.txt';save(OUT/name,current);parts.append(name)
    manifest=dict(workspace=str(ROOT),exported_at=cutoff.isoformat(),timezone='Asia/Seoul',threads=thread_index,
        total_messages=len(all_messages),counts=dict(Counter(r['role'] for r in all_messages)),
        redactions=sum(r['redactions'] for r in all_messages),attachments=list(attachment_records.values()),
        excluded=dict(excluded),audit=dict(audit),parts=parts)
    save(OUT/'manifest.json',json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    readme='Claude에 전달하는 방법\n\n1. 우선 VLM_전체대화.txt를 첨부하세요.\n2. 파일/문맥 길이 제한에 걸리면 parts 폴더의 파일을 번호 순서로 나눠 첨부하세요.\n3. 필요한 대화만 전달하려면 threads 폴더를 이용하세요.\n4. 이미지가 필요한 경우 attachments 파일도 첨부하세요.\n\n대화 목록\n'
    for t in thread_index:readme+=f'{t["number"]}. {t["title"]} — {t["messages"]}개 메시지\n'
    readme+=f'\n총 {len(thread_index)}개 대화, {len(all_messages)}개 메시지. 민감값 치환 {manifest["redactions"]}곳.\n\n'+intro
    save(OUT/'먼저읽기.txt',readme)
    # 원문 선별 결과와 직렬화 파일, 대화별 파일의 메시지 수를 대조한다.
    loaded=[json.loads(line) for line in (OUT/'messages.jsonl').read_text(encoding='utf-8').splitlines()]
    assert loaded==all_messages
    assert sum(t['messages'] for t in thread_index)==len(all_messages)
    for r in loaded:
        assert r['role'] in ('user','assistant')
        assert r['phase'] not in ('analysis','summary')
        assert r['text'].replace('\r\n','\n').replace('\r','\n') in (OUT/next(t['file'] for t in thread_index if t['id']==r['thread_id'])).read_text(encoding='utf-8')
    checks={str(p.relative_to(OUT)).replace('\\','/'):hashlib.sha256(p.read_bytes()).hexdigest() for p in OUT.rglob('*') if p.is_file() and p.name!='sha256.json'}
    save(OUT/'sha256.json',json.dumps(checks,ensure_ascii=False,indent=2)+'\n')
    archive=OUT.parent/'VLM_대화기록_20261021.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for p in OUT.rglob('*'):
            if p.is_file():z.write(p,p.relative_to(OUT))
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        for name,digest in checks.items():assert hashlib.sha256(z.read(name)).hexdigest()==digest
    print(json.dumps(dict(threads=len(thread_index),messages=len(all_messages),counts=manifest['counts'],
        redactions=manifest['redactions'],attachments=len(attachment_records),parts=len(parts),
        text_bytes=(OUT/'VLM_전체대화.txt').stat().st_size,zip_bytes=archive.stat().st_size,
        event_only=sum(t['event_only_messages'] for t in thread_index),audit=dict(audit)),ensure_ascii=False,indent=2))

if __name__=='__main__':main()
