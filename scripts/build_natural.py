"""Build a local Russian prose corpus from Wikisource. Python 3.10+, stdlib only.
Network access is required. Never silently substitutes synthetic text.
"""
import argparse, hashlib, json, re, time, unicodedata, ssl, subprocess, shutil
from urllib.error import URLError, HTTPError
from email.utils import parsedate_to_datetime
import tempfile, math
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

UA='VECTRA-Research-Corpus/0.2 (https://labs.gudex.ru; local corpus builder)'
API='https://ru.wikisource.org/w/api.php'
ROMAN='I II III IV V VI VII VIII IX X XI'.split()
TRAIN=[('Гончаров — Обломов',['Обломов (Гончаров)/Версия 2']),
       ('Тургенев — Отцы и дети',[f'Отцы и дети (Тургенев)/Глава {i}' for i in range(1,29)]),
       ('Гоголь — Мёртвые души',[f'Мёртвые души (Гоголь)/Том I/Глава {i}' for i in ROMAN])]
VAL_TITLES=[f'Детство (Толстой)/Глава {i}' for i in ('I II III IV V VI VII VIII IX X XI XII XIII XIV XV XVI XVII XVIII XIX XX XXI XXII XXIII XXIV XXV XXVI XXVII XXVIII'.split())]
HTTP_CLIENT="auto"
CACHE=Path('.vectra_corpus_cache')
DELAY=8.0
MAX_WAIT=120.0
LAST_REQUEST=None

class ResponseError(RuntimeError):
    def __init__(self,status,retry_after=None):
        self.status=status; self.retry_after=retry_after
        super().__init__(f'HTTP {status}, Retry-After={retry_after!r}')

def retry_seconds(value):
    if value:
        try:
            delay=float(value)
            if math.isfinite(delay) and delay>=0: return delay
        except ValueError: pass
        try: return max(0,parsedate_to_datetime(value).timestamp()-time.time())
        except (ValueError,TypeError,OverflowError): pass
    return 300.0

def atomic_write(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
        temp=Path(f.name); f.write(data)
    try: temp.replace(path)
    finally: temp.unlink(missing_ok=True)

def cooldown_path(): return CACHE/'cooldown.json'

def wait_cooldown():
    p=cooldown_path()
    if not p.exists(): return
    seconds=max(0,float(json.loads(p.read_text())['until'])-time.time())
    if seconds>MAX_WAIT:
        raise RuntimeError(f'Server cooldown active: retry after {math.ceil(seconds)} seconds. Cache preserved.')
    if seconds:
        print(f'Server cooldown: waiting {math.ceil(seconds)} seconds',flush=True); time.sleep(seconds)
    p.unlink(missing_ok=True)

def via_curl(url):
    exe=shutil.which('curl.exe') or shutil.which('curl')
    if not exe: raise RuntimeError('curl not found')
    with tempfile.TemporaryDirectory() as tmp:
        headers=Path(tmp)/'headers'; body=Path(tmp)/'body'
        result=subprocess.run([exe,'--silent','--show-error','--location',
            '--proto','=https','--proto-redir','=https','--connect-timeout','20',
            '--max-time','90','--user-agent',UA,'--dump-header',str(headers),
            '--output',str(body),'--write-out','%{http_code}',url],capture_output=True,timeout=100)
        if result.returncode:
            raise RuntimeError(f'curl exit {result.returncode}: '+result.stderr.decode('utf-8','replace').strip())
        status=int(result.stdout.decode().strip())
        raw=headers.read_bytes().decode('iso-8859-1')
        blocks=re.split(r'\r?\n\r?\n',raw)
        final=next((x for x in reversed(blocks) if x.startswith('HTTP/')), '')
        retry=next((v.split(':',1)[1].strip() for v in final.splitlines() if v.lower().startswith('retry-after:')),None)
        if status!=200: raise ResponseError(status,retry)
        return body.read_bytes().decode('utf-8-sig')

def via_urllib(url):
    try:
        with urlopen(Request(url,headers={'User-Agent':UA}),timeout=45) as r:
            return r.read().decode('utf-8-sig')
    except HTTPError as exc:
        raise ResponseError(exc.code,exc.headers.get('Retry-After')) from exc

def request_once(url):
    global LAST_REQUEST
    wait_cooldown()
    if LAST_REQUEST is not None: time.sleep(max(0,DELAY-(time.monotonic()-LAST_REQUEST)))
    try:
        if HTTP_CLIENT=='curl': return via_curl(url)
        try: return via_urllib(url)
        except (ssl.SSLCertVerificationError,URLError) as exc:
            if HTTP_CLIENT=='auto' and (isinstance(exc,ssl.SSLCertVerificationError) or isinstance(getattr(exc,'reason',None),ssl.SSLCertVerificationError)):
                print('Python TLS failed; using verified curl HTTPS',flush=True)
                time.sleep(DELAY); return via_curl(url)
            raise
    finally: LAST_REQUEST=time.monotonic()

def get(url):
    for attempt in range(3):
        try:
            data=request_once(url)
            # MediaWiki may return a rate-limit error inside HTTP 200.
            obj=json.loads(data)
            if obj.get('error',{}).get('code') in ('ratelimited','maxlag'):
                raise ResponseError(429)
            return data
        except ResponseError as exc:
            if exc.status not in (429,503): raise
            delay=max(DELAY,retry_seconds(exc.retry_after), 60.0*(2**attempt))
            atomic_write(cooldown_path(),json.dumps({'until':time.time()+delay}).encode())
            print(f'HTTP {exc.status}: cooldown {math.ceil(delay)} seconds; cache preserved',flush=True)
            if attempt==2 or delay>MAX_WAIT:
                raise RuntimeError(f'Server rate limit: rerun after at least {math.ceil(delay)} seconds; no chapters need redownloading if cached.') from exc
            # request_once enforces the persisted cooldown before retrying.
    raise AssertionError('unreachable')

def clean(s):
    s=unicodedata.normalize('NFC',s).replace('\u00a0',' ').replace('\u202f',' ').replace('\u2009',' ').replace('\u200b','').replace('\ufeff','')
    s=re.sub(r'\[\d+\]','',s)
    return re.sub(r'\s+',' ',s).strip()

def usable(s):
    return len(s)>=20 and len(re.findall('[А-Яа-яЁё]',s))>=len(s)*.4 and not any(x in s.lower() for x in ('общественное достояние','creative commons','wikisource','project gutenberg','источник:','категории:'))

class Paragraphs(HTMLParser):
    VOID=set('area base br col embed hr img input link meta param source track wbr'.split())
    def __init__(self):
        super().__init__(convert_charrefs=True); self.stack=[]; self.buf=None; self.paragraphs=[]
    def handle_starttag(self,tag,attrs):
        a=dict(attrs); cls=a.get('class','').lower(); blocked=any(v for _,v in self.stack) or tag in ('table','script','style','sup','nav','aside','ol','ul') or any(c in cls for c in ('reference','reflist','navigation','mw-editsection','license','header','footer','noprint','toc','ws-noexport'))
        if tag=='p' and not blocked: self.buf=[]
        if tag=='br' and self.buf is not None and not blocked: self.buf.append(' ')
        if tag not in self.VOID: self.stack.append((tag,blocked))
    def handle_endtag(self,tag):
        if tag=='p' and self.buf is not None:
            s=clean(''.join(self.buf)); self.buf=None
            if usable(s): self.paragraphs.append(s)
        for i in range(len(self.stack)-1,-1,-1):
            if self.stack[i][0]==tag: del self.stack[i:]; break
    def handle_data(self,data):
        if self.buf is not None and not any(v for _,v in self.stack): self.buf.append(data)

def wiki(title):
    url=API+'?'+urlencode({'action':'parse','page':title,'prop':'text|revid','format':'json','formatversion':2,'redirects':1,'disableeditsection':1})
    cache_path=CACHE/(hashlib.sha256(url.encode()).hexdigest()+'.json')
    cached=cache_path.is_file()
    raw=cache_path.read_text(encoding='utf-8') if cached else get(url)
    result=json.loads(raw)
    if 'parse' not in result: raise RuntimeError(f'{title}: {result.get("error")}')
    obj=result['parse']; p=Paragraphs(); p.feed(obj['text']); p.close()
    if not p.paragraphs: raise RuntimeError(f'No prose extracted: {title}')
    if not cached: atomic_write(cache_path,raw.encode('utf-8'))
    else: print('  cache hit',flush=True)
    return p.paragraphs,{'title':obj.get('title',title),'revision':obj.get('revid'),'url':'https://ru.wikisource.org/wiki/'+title.replace(' ','_'),'paragraphs':len(p.paragraphs)}


def unique(pars,seen):
    out=[]
    for p in pars:
        key=p.casefold()
        if key not in seen: seen.add(key); out.append(p)
    return out

def take(pars,limit):
    out=[]; n=0
    for p in pars:
        out.append(p); n+=len((p+'\n\n').encode())
        if n>=limit: break
    return out

def payload(pars): return ('\n\n'.join(pars)+'\n').encode('utf-8')

def main():
    global HTTP_CLIENT, CACHE, DELAY, MAX_WAIT, UA
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--out',type=Path,default=Path('data_natural')); p.add_argument('--http-client',choices=['auto','urllib','curl'],default='auto'); p.add_argument('--cache',type=Path,default=Path('.vectra_corpus_cache')); p.add_argument('--delay',type=float,default=8); p.add_argument('--max-wait',type=float,default=120); p.add_argument('--contact',help='Contact URL or email for Wikimedia User-Agent'); a=p.parse_args()
    if not math.isfinite(a.delay) or a.delay<5 or not math.isfinite(a.max_wait) or a.max_wait<0: p.error('delay must be >=5 and max-wait >=0')
    HTTP_CLIENT=a.http_client; CACHE=a.cache; DELAY=a.delay; MAX_WAIT=a.max_wait
    if a.contact:
        if not a.contact.isascii() or any(c in a.contact for c in "\r\n"): p.error('invalid contact')
        UA=f'VECTRA-Research-Corpus/0.2 ({a.contact}; local corpus builder)'
    if a.out.exists() and any(a.out.iterdir()): p.error('Output directory must be empty; choose a new directory')
    seen=set(); val=[]; vs=[]
    for title in VAL_TITLES:
        print('Fetching validation:',title,flush=True)
        items,meta=wiki(title); val.extend(unique(items,seen)); vs.append(meta)
        if len(payload(val))>=100*1024: break
    val=take(val,100*1024); vb=payload(val)
    if len(vb)<100*1024: raise RuntimeError('Insufficient validation prose')
    groups=[]; sources=[]
    for name,titles in TRAIN:
        pars=[]
        for title in titles:
            print('Fetching:',title,flush=True); items,meta=wiki(title); pars.extend(unique(items,seen)); sources.append(meta)
        groups.append(pars)
        print(name,len(payload(pars)), 'bytes',flush=True)
    # Interleave long consecutive blocks across authors, preserving prose continuity within a block.
    chunks=[]; cursors=[0]*len(groups); total=0
    while total<2*1024*1024:
        moved=False
        for i,group in enumerate(groups):
            block=take(group[cursors[i]:],32*1024)
            if not block: continue
            moved=True; cursors[i]+=len(block); chunks.extend(block); total+=len(payload(block))
        if not moved: break
    train=chunks; tb=payload(train)
    if len(tb)<2*1024*1024: raise RuntimeError(f'Insufficient training prose: {len(tb)} bytes; no files written')
    assert not {x.casefold() for x in train}&{x.casefold() for x in val}
    a.out.mkdir(parents=True,exist_ok=True)
    manifest={'type':'Russian prose from Wikisource; source site editorial markup excluded heuristically','train_sources':sources,'validation_sources':vs,'exact_normalized_paragraph_overlap':0,'files':{}}
    for name,b in [('train.txt',tb),('val.txt',vb)]:
        (a.out/name).write_bytes(b); manifest['files'][name]={'bytes':len(b),'sha256':hashlib.sha256(b).hexdigest()}
    (a.out/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8'); print(json.dumps(manifest['files'],ensure_ascii=False,indent=2))
if __name__=='__main__':
    try: main()
    except (RuntimeError, URLError, OSError, ValueError) as exc:
        raise SystemExit(f'Corpus builder: {exc}') from exc
