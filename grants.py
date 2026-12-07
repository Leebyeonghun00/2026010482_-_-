"""연구실 과제 탐색기 • 모든 분석은 실행 환경 안에서 처리한다."""
import os, csv, hashlib, io, json, re, time, unicodedata
from datetime import datetime, timedelta, timezone
from pathlib import Path
from html import escape
from urllib import request, parse, error, robotparser
from functools import lru_cache
from lxml import html
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer

KST=timezone(timedelta(hours=9))
UNKNOWN='원문 확인 필요'
ALIASES={'미세조류':['microalgae','microalgal','haematococcus','헤마토코쿠스'], '탄소전환':['탄소자원화','carbon utilization','ccu','이산화탄소 전환'], '바이오연료':['biofuel','지속가능항공유','sustainable aviation fuel','saf'], '아스타잔틴':['astaxanthin'], '라만':['raman']}
SITES={'IRIS':'https://www.iris.go.kr/contents/retrieveBsnsAncmBtinSituListView.do','기업마당':'https://www.bizinfo.go.kr/sii/siia/selectSIIA200View.do'}
UA='LabGrantMonitor'
LABELS={'구분':'과제구분|사업구분|과제유형|구분','주관 기관':'주관기관|주관부처|사업주관기관|발주기관','접수기간':'접수기간|신청기간|공모기간|접수일정','지원규모':'지원규모|지원금액|지원한도|사업비|지원예산|연구비', '수행기간':'과제수행기간|수행기간|연구개발기간|연구기간|사업기간|과제기간','지원자격':'지원자격|신청자격|지원대상|신청대상','연구분야':'연구분야|지원분야|공모분야|사업분야','제출서류':'제출서류|구비서류|신청서류','접수마감':'접수마감|신청마감|마감일시|마감일','설명회':'사업설명회|설명회','접수시작':'접수시작|접수개시'}
def norm(s):
    return ' '.join(unicodedata.normalize('NFKC',s).lower().split())
def groups(keys):
    return {k:next(([main]+other for main,other in ALIASES.items() if norm(k) in [norm(x) for x in [main]+other]),[k]) for k in dict.fromkeys(x.strip() for x in re.split('[,，;\\n]',keys) if x.strip())}
def hits(text, vocab):
    t=norm(text)
    def has(w):
        w=norm(w)
        return bool(re.search(r'(?<![a-z0-9])'+re.escape(w)+(r's?(?![a-z0-9])' if w.isascii() else ''),t))
    return [k for k,terms in vocab.items() if any(has(x) for x in terms)]
def fields(text):
    label='|'.join('(?:'+v+')' for v in LABELS.values())
    label=re.sub(r'([가-힣])(?=[가-힣])',r'\1\\s*',label)
    label=label.replace(r'\s*',r'[^\S\n]*')
    pattern=r'(?m)^[ \t•□○▪|*\-]*('+label+r')(?=[ \t]*[:：]|[ \t]*$)[ \t]*[:：]?[ \t]*'
    out={k:UNKNOWN for k in LABELS}
    matches=list(re.finditer(pattern,text))
    for i,m in enumerate(matches):
        key=next(k for k,v in LABELS.items() if re.fullmatch(v,re.sub(r'\s','',m[1])))
        end=matches[i+1].start() if i+1<len(matches) else len(text)
        lines=text[m.end():end].strip().splitlines()
        if not lines:continue
        value=lines[0].strip()
        if key=='접수기간' and re.search('[~∼–]$',value) and len(lines)>1:
            value+=' '+lines[1].strip()
        if value and out[key]==UNKNOWN:out[key]=value[:450]
    return out
def datepoints(s):
    pat=r'(20\d\d)\s*[.년/\-]\s*(\d{1,2})\s*[.월/\-]\s*(\d{1,2})(?:\s*[일.])?(?:\s*\([월화수목금토일]\))?(?:\s+(\d{1,2})(?::(\d{2})|시(?:\s*(\d{1,2})분)?))?'
    result=[]
    for m in re.finditer(pat,s):
        y,mo,d,h,mi,km=m.groups()
        try:result.append((datetime(int(y),int(mo),int(d),int(h or 0),int(mi or km or 0),tzinfo=KST),bool(h)))
        except ValueError:pass
    return result
def milestones(f):
    out={}
    for k in ('접수시작','접수마감','설명회'):
        pts=datepoints(f[k])
        if len(pts)==1:out[k]=pts[0]
    period=f['접수기간']
    # Restore omitted year/month in ranges before extracting either endpoint.
    period=re.sub(r'(20\d{2})([-./])(\d{1,2})\2(\d{1,2})([^~∼–\n]{0,18}[~∼–]\s*)(\d{1,2})([-./])(\d{1,2})(?!\d)',
                  lambda m: m[0][:m.start(6)-m.start()]+m[1]+m[7]+m[6]+m[7]+m[8],period)
    pts=datepoints(period)
    if len(pts)==2 and pts[0][0]<=pts[1][0]:
        out.setdefault('접수시작',pts[0]);out.setdefault('접수마감',pts[1])
    return out
def read_folder(location):
    if not location.strip():return [],[]
    folder=Path(location.strip()).expanduser()
    if not folder.is_dir():raise ValueError('논문 폴더가 없습니다. 실행 환경에서 접근할 수 있는 경로를 확인하세요: '+str(folder))
    pages=[];notes=[];count=0
    for path in sorted(folder.rglob('*')):
        if not path.is_file() or path.suffix.lower() not in ('.pdf','.txt'):continue
        count+=1
        try:
            items,warnings=paper_pages([(path.relative_to(folder).as_posix(),path.read_bytes())])
            pages.extend(items);notes.extend(warnings)
        except OSError as exc:notes.append(f'{path.name} · 읽기 실패 ({exc.strerror})')
    if not count:notes.append('지정한 폴더와 하위 폴더에 PDF/TXT가 없습니다.')
    return pages,notes

def paper_pages(files):
    pages=[];notes=[]
    for name,data in files:
        try:
            if name.lower().endswith('.pdf'):
                parts=[(name,i,(p.extract_text() or '').strip()) for i,p in enumerate(PdfReader(io.BytesIO(data)).pages,1)]
            else:parts=[(name,1,data.decode('utf-8-sig').strip())]
            usable=[p for p in parts if p[2]]
            pages.extend(usable)
            if len(usable)<len(parts) or not usable:notes.append(name+' · 빈 페이지 또는 스캔 이미지. 텍스트 PDF 권장.')
        except Exception as exc:notes.append(name+' · 읽기 실패 ('+type(exc).__name__+')')
    return pages,notes
def recommend(query,pages,vocab):
    if not pages:return []
    def enrich(t):return norm(t)+' '+' '.join(hits(t,vocab))
    chunks=[(name,p,txt[i:i+750]) for name,p,txt in pages for i in range(0,len(txt),650)]
    texts=[enrich(query)]+[enrich(c[2]) for c in chunks]
    try:mat=TfidfVectorizer(analyzer='char',ngram_range=(2,4),max_features=40000).fit_transform(texts)
    except ValueError:return []
    cos=(mat[1:] @ mat[0].T).toarray().ravel()
    q=set(hits(query,vocab));best={}
    for (name,page,txt),score in zip(chunks,cos):
        shared=sorted(q.intersection(hits(txt,vocab)))
        score=.65*len(shared)/max(1,len(q))+.35*float(score)
        if not shared and score<.045:continue
        near=next((s for s in re.split(r'(?<=[.!?。])\s+|\n',txt) if hits(s,vocab)),txt)
        row=dict(name=name,page=page,reason=', '.join(shared) or '공고와 본문의 문자 표현 유사',quote=' '.join(near.split())[:200],score=round(score,3))
        if name not in best or score>best[name]['score']:best[name]=row
    return sorted(best.values(),key=lambda r:-r['score'])[:3]
ALIASES.update({'머신러닝':['machine learning','기계학습'],'딥러닝':['deep learning'],'인공지능':['artificial intelligence'],'교육':['education','educational'],'보행 안전':['pedestrian safety','교통안전'],'도시설계':['urban design'],'반도체':['semiconductor'],'이차전지':['lithium-ion','리튬이온'],'기후변화':['climate change'],'보건':['public health'],'암':['oncology','cancer'],'문화유산':['cultural heritage'],'사회복지':['social welfare']})
GENERIC=set('있다 대한 위해 대해 연구 본연구 분석 결과 활용 연구실 using used methods study research studies result results abstract paper coursework demonstration fictional laboratory measurements compare based shows shown performed introduction references authors university their between data compared effect effects'.split())
def context_evidence(term,pages):
    search=groups(term)
    evidence=[]
    for name,page,text in pages:
        if not hits(text,search):continue
        for sent in re.split(r'(?<=[.!?。])\s+|\n',text):
            if hits(sent,search):
                at=next((norm(sent).find(norm(a)) for a in search[term] if norm(a) in norm(sent)),0)
                start=max(0,at-70)
                evidence.append({'file':name,'page':page,'quote':sent[start:start+210].strip()})
                break
        if len(evidence)>=3:break
    return evidence
def suggest(pages,keys=''):
    terms=list(groups(keys)); covered=set()
    docs={}
    for name,p,text in pages:docs.setdefault(name,[]).append(text)
    for name,parts in docs.items():
        body=' '.join(parts);known=hits(body,groups(','.join(ALIASES)))
        terms.extend(known)
        if known:covered.update(known)
    if docs:
        from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
        texts=[' '.join(parts)[:18000] for parts in docs.values()]
        vector=TfidfVectorizer(stop_words=sorted(GENERIC|set(ENGLISH_STOP_WORDS)),ngram_range=(1,2),token_pattern=r'(?u)\b[^\W\d_][^\W\d_]+\b',max_features=8000)
        try:matrix=vector.fit_transform(texts)
        except ValueError:matrix=None
        if matrix is not None:
            names=vector.get_feature_names_out()
            for i,doc in enumerate(texts):
                count=0
                for idx in matrix[i].toarray()[0].argsort()[::-1]:
                    if not matrix[i,idx]:break
                    t=str(names[idx])
                    if any(norm(t) in norm(a) or norm(a) in norm(t) for k in terms for a in groups(k)[k]):continue
                    terms.append(t);count+=1
                    if count>=2:break
    unique=list(dict.fromkeys(terms))[:32]
    return [{'term':k,'weight':2 if k in covered or k in groups(keys) else 1,'evidence':context_evidence(k,pages)} for k in unique]
def edit_rules(initial,edits,removed,pages):
    rules={norm(r['term']):dict(r) for r in initial}
    for line in re.split(r'[;；\n]',edits):
        if not line.strip():continue
        term,sep,weight=line.strip().rpartition('=')
        if not sep or not term.strip() or weight.strip() not in ('1','2','3','4','5'):raise ValueError('가중치는 기준명=1~5 형식입니다.')
        term=term.strip();rules[norm(term)]={'term':term,'weight':int(weight),'evidence':context_evidence(term,pages)}
    for k in re.split('[,，;\n]',removed):rules.pop(norm(k),None)
    return list(rules.values())
import base64
MISSING='미기재'
def prepare(notices):
    records=[];seen=set()
    for n in sorted(notices,key=lambda x:bool(x.get('preview'))):
        title=norm(n['title']);url=n['url']
        key=(canonical(url),title) if 'samsungstf.org' in url else canonical(url) if url else title
        if key in seen:continue
        seen.add(key);f=fields(n['text'])
        kind=f['구분']
        if kind==UNKNOWN:
            if n['source']=='IRIS' or urlsplit(url).hostname in {'www.iris.go.kr','www.ntis.go.kr'}:kind='국가과제'
            elif n['source']=='삼성미래기술육성사업':kind='기업과제'
        records.append(dict(n,number=len(records)+1,kind=kind,fields=f,dates={} if n.get('preview') else milestones(f)))
    return records

def score_conditions(records,rules,high,mid):
    if not rules or not 0<mid<high:raise ValueError('평가 기준과 등급 경계값을 확인하세요.')
    vocab={r['term']:groups(r['term'])[r['term']] for r in rules}
    scored=[]
    for r in records:
        f=r['fields']
        scope=r['title']+' '+(f['연구분야'] if f['연구분야']!=UNKNOWN else r['text'][:16000])
        matched=hits(scope,vocab);chosen=[x for x in rules if x['term'] in matched]
        score=sum(x['weight'] for x in chosen)
        grade='높음' if score>=high else '보통' if score>=mid else '낮음'
        reason=' + '.join(f"{x['term']}({x['weight']}점)" for x in chosen) or '일치하는 평가 기준 없음'
        refs=' / '.join(f"{x['term']} ← {x['evidence'][0]['file']} p.{x['evidence'][0]['page']}" if x['evidence'] else x['term']+' ← 연구자 지정' for x in chosen)
        scored.append(dict(r,scope=scope,grade=grade,score=score,reason=reason,refs=refs,matched=matched,papers=[]))
    return scored

def with_papers(rows,pages,rules):
    vocab={x['term']:groups(x['term'])[x['term']] for x in rules}
    return [dict(r,papers=recommend(r['scope'],pages,vocab)) if r['grade']=='높음' else r for r in rows]

def analyze(notices,keys,pages,rules=None,high=10,mid=5):
    rules=suggest(pages,keys) if rules is None else rules
    return with_papers(score_conditions(prepare(notices),rules,high,mid),pages,rules)

BOARD_STYLE="""<style>
.gb{box-sizing:border-box;color-scheme:light;background:#f3f5f5;color:#203035;border:1px solid #d9dfdf;border-radius:16px;padding:20px;font:14px/1.5 system-ui,sans-serif}
.gb *{box-sizing:border-box}.gb .stats{display:flex;gap:10px;flex-wrap:wrap;margin-bottom:18px}.gb .metric{flex:1;min-width:125px;padding:13px 17px;background:white;border-radius:10px;border:1px solid #dce2e1}.gb .metric span{color:#50615f}.gb .metric strong{display:block;font:600 24px/1.3 system-ui;color:#154c47;margin-top:3px}
.gb .viewport{overflow:auto;max-height:620px;background:white;border:1px solid #d7dedd;border-radius:10px}.gb table{border-collapse:separate;border-spacing:0;width:100%;font:inherit;color:#203035}.gb th,.gb td{text-align:left;padding:12px 13px;border-bottom:1px solid #e4eaea;vertical-align:top;min-width:100px;max-width:360px;overflow-wrap:anywhere}.gb th{background:#243d40;color:white;position:sticky;top:0;z-index:1;font-weight:600;white-space:nowrap}.gb td:first-child,.gb th:first-child{min-width:230px;position:sticky;left:0}.gb td:first-child{background:#fff;font-weight:600;border-right:1px solid #e4eaea}.gb th:first-child{z-index:2}.gb tbody tr:nth-child(even),.gb tbody tr:nth-child(even) td:first-child{background:#f8faf9}.gb small{display:block;color:#5b6b6b}.gb a{color:#155955}.gb .badge{display:inline-block;border-radius:20px;padding:2px 9px;font-weight:bold}.gb .high{background:#d2efe2;color:#155539}.gb .mid{background:#fff0c9;color:#744c07}.gb .low{background:#e6e9eb;color:#42515b}.gb .download,.gb label{display:inline-block;color:#214c49;background:white;padding:6px 12px;border:1px solid #c9d5d2;border-radius:7px;text-decoration:none;margin:0 8px 10px 0;cursor:pointer}.gb input:checked~.viewport tr[data-high="no"]{display:none}.gb input:checked+label{background:#d2efe2}.gb .empty{padding:12px;color:#58676a}
</style>"""
def present(v):return MISSING if v in (None,'',UNKNOWN) else str(v)
def date_cell(row,key):
    pair=row['dates'].get(key)
    if pair:return pair[0].strftime('%Y-%m-%d %H:%M' if pair[1] else '%Y-%m-%d')
    return present(row['fields'][key])

BASE_COLS=['공고명','구분','주관 기관','접수 시작','접수 마감','D-day','지원 규모','지원 자격','연구 분야','제출 서류','수행 기간','원문 링크']
def row_values(r,graded):
    f=r['fields'];due=r['dates'].get('접수마감')
    d=(due[0].date()-datetime.now(KST).date()).days if due else None
    countdown=MISSING if d is None else '마감' if d<0 else 'D-day' if d==0 else f'D-{d}'
    values=[r['title'],present(r['kind']),present(f['주관 기관']),date_cell(r,'접수시작'),date_cell(r,'접수마감'),countdown]+[present(f[k]) for k in ['지원규모','지원자격','연구분야','제출서류','수행기간']]+[present(r['url'])]
    if graded:values.extend([r['grade'],r['reason']])
    return values
def sheet_bytes(rows,graded):
    stream=io.StringIO();writer=csv.writer(stream)
    writer.writerow(BASE_COLS+(['적합도','평가 사유'] if graded else []))
    writer.writerows(row_values(r,graded) for r in rows)
    return stream.getvalue().encode('utf-8-sig')
def button(data,name,label):
    return '<a class="download" download="'+name+'" href="data:application/octet-stream;base64,'+base64.b64encode(data).decode()+'">'+escape(label)+'</a>'
def dashboard(rows,graded=False):
    heads=BASE_COLS+(['적합도','평가 사유'] if graded else [])
    high=[r for r in rows if r.get('grade')=='높음']
    metrics=[('수집한 공고',str(len(rows))+'건'),('적합도 높음',str(len(high))+'건' if graded else '평가 전'),('캘린더 내보내기 대상',str(ics_text(high)[1])+'개' if graded else '평가 전')]
    stats='<div class="stats">'+''.join('<div class="metric"><span>'+k+'</span><strong>'+v+'</strong></div>' for k,v in metrics)+'</div>'
    uid='flt'+os.urandom(5).hex()
    controls=(f'<input type="checkbox" id="{uid}"><label for="{uid}">적합도 높음만</label>' if graded else '')+button(sheet_bytes(rows,graded),'rated.csv' if graded else 'conditions.csv','CSV 내려받기')
    lines=[]
    for r in rows:
        cells=[escape(v) for v in row_values(r,graded)]
        cells[0]=f'<small>{r["number"]:02d} · {escape(r["source"])}</small>'+cells[0]+('<small>검색 요약만 확인</small>' if r.get('preview') else '')
        if urlsplit(r['url']).scheme in ('http','https'):cells[11]='<a target="_blank" rel="noopener" href="'+escape(r['url'],quote=True)+'">원문 ↗</a>'
        if graded:
            color={'높음':'high','보통':'mid','낮음':'low'}[r['grade']]
            cells[-2]='<span class="badge '+color+'">'+cells[-2]+'</span> · '+str(r['score'])+'점'
            if r['grade']=='높음':
                count=ics_text([r])[1]
                cells[-2]+=f'<small>ICS 대상 {count}개</small>'
        flag='yes' if r.get('grade')=='높음' else 'no'
        lines.append('<tr data-high="'+flag+'">'+''.join('<td>'+v+'</td>' for v in cells)+'</tr>')
    table='<div class="viewport"><table><thead><tr>'+''.join('<th>'+h+'</th>' for h in heads)+'</tr></thead><tbody>'+''.join(lines)+'</tbody></table></div>'
    return BOARD_STYLE+'<div class="gb">'+stats+controls+table+('' if rows else '<p class="empty">수집된 공고가 없습니다. 1단계 수집 상태를 확인하세요.</p>')+'</div>'

def rules_table(rules):
    rows=[]
    for r in rules:
        evidence=r['evidence']
        refs='<br>'.join(escape(f"{e['file']} · p.{e['page']} · {e['quote']}") for e in evidence) or '연구자 지정 · 논문에서 표현 미확인'
        rows.append('<tr><td>'+escape(r['term'])+'</td><td>'+str(r['weight'])+'</td><td>'+refs+'</td></tr>')
    return '<h3>논문에서 만든 평가 기준</h3><table><tr><th>기준</th><th>가중치</th><th>출처와 근거 문장</th></tr>'+''.join(rows)+'</table>'
def rank_table(rows):
    if not rows:return '<p>비교할 공고가 없습니다. 1단계의 수집 상태를 확인하세요.</p>'
    headers=['번호','공고 제목','연관성','지원 규모','접수 기간·마감','과제 수행 기간','판정 이유','바로가기']
    body=[]
    for i,r in enumerate(rows,1):
        f=r['fields'];period=f['접수기간']
        if period==UNKNOWN and f['접수마감']!=UNKNOWN:period='마감 '+f['접수마감']
        cells=[i,r['title'],f"{r['grade']} ({r['score']}점)",f['지원규모'],period,f['수행기간'],r['reason']]
        url=r['url'];source=escape(r['source'])
        link='<a target="_blank" rel="noopener" href="'+escape(url,quote=True)+'">'+source+' ↗</a>' if url.startswith('https://') else source+' · 링크 미제공'
        if r.get('preview'):link+='<br>검색 요약만 확인'
        body.append('<tr>'+''.join('<td>'+escape(str(v))+'</td>' for v in cells)+'<td>'+link+'</td></tr>')
    return '<div style="overflow-x:auto"><table style="min-width:800px"><thead><tr>'+''.join('<th>'+h+'</th>' for h in headers)+'</tr></thead><tbody>'+''.join(body)+'</tbody></table></div>'
class SameHost(request.HTTPRedirectHandler):
    def redirect_request(self,req,fp,code,msg,headers,newurl):
        if parse.urlsplit(newurl).netloc!=parse.urlsplit(req.full_url).netloc:raise ValueError('다른 도메인 이동')
        return super().redirect_request(req,fp,code,msg,headers,newurl)
def raw(url):
    if not allowed_host(url):raise ValueError('공개 HTTPS 주소를 확인할 수 없습니다.')
    opener=request.build_opener(SameHost)
    with opener.open(request.Request(url,headers={'User-Agent':UA}),timeout=8) as response:
        data=response.read(2_000_001)
        if len(data)>2_000_000:raise ValueError('페이지 크기 초과')
        return data.decode(response.headers.get_content_charset() or 'utf-8','replace')
@lru_cache(maxsize=8)
def policy(host):
    rp=robotparser.RobotFileParser()
    try:
        contents=raw('https://'+host+'/robots.txt')
        if '<html' in contents.lower():raise ValueError('robots.txt 확인 불가')
    except error.HTTPError as e:
        if e.code!=404:raise
        contents=''
    rp.parse(contents.splitlines());return rp
def page(url):
    if not allowed_host(url):raise ValueError('지원하지 않는 도메인')
    rp=policy(parse.urlsplit(url).netloc)
    if not rp.can_fetch(UA,url):raise ValueError('robots.txt 접근 제한')
    delay=rp.crawl_delay(UA) or 1
    if delay>15:raise ValueError('수집 간격 제한')
    time.sleep(delay)
    tree=html.fromstring(raw(url))
    for node in tree.xpath('//script|//style|//nav|//header|//footer'):node.drop_tree()
    return tree
def discover(tree,base):
    seen={}
    for a in tree.xpath('//a|//*[@onclick]'):
        attr=' '.join([a.get('href',''),a.get('onclick',''),a.get('data-ancm-id','')])
        link=parse.urljoin(base,a.get('href',''))
        if 'iris.go.kr' in base:
            m=re.search(r"(?:ancmId=|['\"])(\d{5,9})(?:\b|['\"])",attr)
            if m:link='https://www.iris.go.kr/contents/retrieveBsnsAncmView.do?ancmId='+m[1]
            elif 'ancmId=' not in link:continue
        else:
            m=re.search(r'PBLN_\d+',attr)
            if not m:continue
            link='https://www.bizinfo.go.kr/sii/siia/selectSIIA200Detail.do?pblancId='+m[0]
        title=' '.join(a.text_content().split())
        if allowed_host(link) and title and len(title)>4:seen.setdefault(link,title[:160])
    return list(seen.items())[:12]
def read_notice(url,title='',source='직접 입력'):
    tree=page(url)
    nodes=tree.xpath('//main|//*[@id="contents" or @id="content" or @id="container"]')
    node=nodes[0] if nodes else tree
    title=title or ' '.join(tree.xpath('//title/text()')) or url
    if '로그인' in title and len(title)<25:raise ValueError('로그인이 필요한 페이지')
    text='\n'.join(t.strip() for t in node.itertext() if t.strip())
    if len(text)<40:raise ValueError('본문 부족')
    return dict(title=title,source=source,url=url,text=text)
def corporate():
    url='https://www.samsungstf.org/ssrfPr/program/material.do'
    tree=page(url)
    rows=tree.xpath('//tr[th or td]')
    result=[]
    for row in rows:
        cells=[' '.join(c.text_content().split()) for c in row.xpath('./th|./td')]
        if len(cells)<2 or cells[0].replace(' ','')!='과제접수':continue
        table=row.xpath('ancestor::table[1]')[0]
        headers=[' '.join(c.text_content().split()) for c in table.xpath('.//tr[1]/*[self::td or self::th]')]
        for i,value in enumerate(cells[1:],1):
            val=re.sub(r"['‘’](\d{2})[.]",r'20\1.',value)
            val=re.sub(r'([)])(?=\d)',r'\1 ',val).strip('~ ')
            if not datepoints(val):continue
            label=headers[i] if i<len(headers) else val
            result.append(dict(title='삼성미래기술육성사업 Technology · '+label,source='삼성미래기술육성사업',url=url,text='연구분야: 소재 및 ICT\n접수마감: '+val))
    return result
# Multiple field-neutral queries discover hosts beyond the fixed connectors.
SEARCHES=(
    '국가 연구개발사업 신규지원 대상과제 공고',
    '인문 사회 예술 학술연구지원사업 신규과제 공모',
    '연구용역 정책연구과제 제안요청 공모',
    '기업 산학협력 연구과제 공모 연구비 지원',
    '민간 재단 학술 연구지원 과제 공모',
    '지자체 지역혁신 연구개발 신규과제 공고',
    '대학병원 보건 농림 환경 과학 연구사업 신규과제 공고')
from urllib.parse import urlsplit, urlunsplit, parse_qsl, urlencode
from concurrent.futures import ThreadPoolExecutor
import socket,ipaddress
import xml.etree.ElementTree as ET
@lru_cache(maxsize=256)
def public_host(host):
    if host in {'www.bing.com','html.duckduckgo.com','www.iris.go.kr','www.bizinfo.go.kr','www.samsungstf.org','science.snu.ac.kr','www.ntis.go.kr','ntis.go.kr','www.rndia.or.kr','srome.keit.re.kr','www.nkis.re.kr','www.prism.go.kr','researchall.net'}:return True
    try:
        return '.' in host and all(ipaddress.ip_address(i[4][0]).is_global for i in socket.getaddrinfo(host,443,type=socket.SOCK_STREAM))
    except (ValueError,OSError):return False
def allowed_host(url):
    try:
        p=urlsplit(url)
        return p.scheme=='https' and not p.username and not p.password and p.port in (None,443) and public_host(p.hostname or '')
    except ValueError:return False
def canonical(url):
    p=urlsplit(url)
    return urlunsplit((p.scheme,p.netloc.lower(),p.path,urlencode([(k,v) for k,v in parse_qsl(p.query) if not k.startswith('utm_')]),''))
def search_items(query):
    query=str(datetime.now(KST).year)+' '+query
    url='https://www.bing.com/search?'+urlencode({'q':query,'format':'rss','setlang':'ko','cc':'KR'})
    try:
        root=ET.fromstring(raw(url));items=[(i.findtext('title',''),i.findtext('link',''),i.findtext('description','')) for i in root.findall('.//item')]
        if items:return items
    except Exception:pass
    tree=html.fromstring(raw('https://html.duckduckgo.com/html/?'+urlencode({'q':query,'kl':'kr-kr'})))
    items=[]
    for a in tree.xpath('//a[contains(@class,"result__a")]'):
        href=a.get('href','')
        url=parse.parse_qs(urlsplit(href).query).get('uddg',[href])[0]
        items.append((a.text_content(),url,''))
    if not items:raise ValueError('검색엔진 응답에 결과가 없습니다.')
    return items
def likely_call(title,summary):
    return bool(re.search(r'연구|학술|기술개발|산학|R\s*&\s*D|실증|과제',title+' '+summary[:150],re.I)
                and re.search(r'모집|공모|공고|신규지원|제안요청|지원사업|수요조사',title)
                and not re.search(r'선정결과|채용|입찰결과|보도자료',title.replace(' ','')))
def looks_index(title,url):
    return bool(re.search(r'/list(?:[./?]|$)|ListView|selectNttList|/NTIS/?$',url,re.I) or
                ((' | ' in title or ' > ' in title) and not re.search(r'20\d\d|모집|신규|제안|재공고',title)))
def board_items(url):
    tree=page(url);seen={}
    for a in tree.xpath('//a[@href]'):
        link=parse.urljoin(url,a.get('href',''))
        title=' '.join(a.text_content().split())
        if link!=url and link.startswith('https://') and len(title)>12 and likely_call(title,'') and not looks_index(title,link):
            seen.setdefault(canonical(link),(title,''))
    return list(seen.items())[:12]

NATIONAL_BOARDS={
    'NTIS 국가R&D통합공고':'https://www.ntis.go.kr/rndgate/eg/un/ra/mng.do',
    'NKIS 외부기관 공고':'https://www.nkis.re.kr/externalAgency_list.do',
    'NKIS 연구과제공고':'https://www.nkis.re.kr/commonBoard_list.do?bbs_id=BBSMSTR_000000000151',
    'PRISM 정책연구':'https://www.prism.go.kr/homepage/asmt/list',
    'ResearchALL 국가 R&D 과제':'https://researchall.net/RD/task',
    'SROME 산업기술 과제공고':'https://srome.keit.re.kr/srome/biz/perform/opnnPrpsl/retrieveTaskAnncmListView.do?prgmId=XPG201040000'}
REFERENCE_PORTALS={'SROME 수행과제 조회':'https://srome.keit.re.kr/srome/biz/perform/reSrchDevSrch/retrieveProgTaskSrchLstView.do?prgmId=XPG306010000','연구24 및 연구지원 사이트 안내':'https://www.iris.go.kr/contents/retrieveRndPlcySiteInfoView.do'}
def portal_links():
    sources={**SITES,**NATIONAL_BOARDS,**REFERENCE_PORTALS}
    return '<details><summary>모니터링 출처 및 조회 서비스</summary><ul>'+''.join('<li><a target="_blank" rel="noopener" href="'+escape(u)+'">'+escape(k)+'</a>'+(' · 조회·접속 안내' if k in REFERENCE_PORTALS else '')+'</li>' for k,u in sources.items())+'</ul></details>'
def broad_search(progress,keywords=""):
    found={};logs=[]
    def search(q):
        try:return search_items(q),''
        except Exception as e:return [],str(e)[:85]
    domains=sorted({urlsplit(url).hostname.removeprefix('www.') for url in NATIONAL_BOARDS.values()})
    queries=[(q,'') for q in SEARCHES]+[(f'site:{d} 연구과제 공모 입찰 공고',d) for d in domains]
    terms=list(groups(keywords))
    for pos in range(0,len(terms),4):
        query=' OR '.join('"'+w.replace('"','')+'"' for w in terms[pos:pos+4])
        queries.append(('('+query+') 연구과제 공모 모집 공고',''))
    with ThreadPoolExecutor(4) as pool:
        for (query,domain),(items,err) in zip(queries,pool.map(search,[q for q,_ in queries])):
            count=0
            for title,url,summary in items[:12]:
                host=urlsplit(url).hostname or ''
                if domain and not (host==domain or host.endswith('.'+domain)):continue
                if not url.startswith('https://') or not (likely_call(title,summary) or (looks_index(title,url) and re.search('연구|과제|R&D',title,re.I))):continue
                key=canonical(url)
                if key not in found:
                    found[key]=(title,summary);count+=1
            logs.append(query+' · '+(err if err else str(count)+'개 신규 후보'))
    boards={'https://www.rndia.or.kr/board/rndBiz/list.do',
            'https://science.snu.ac.kr/research/support/NTIS',
            'https://srome.keit.re.kr/srome/biz/perform/opnnPrpsl/retrieveTaskAnncmListView.do?prgmId=XPG201040000'}
    for url,(title,_) in list(found.items()):
        if looks_index(title,url):
            if len(boards)<8:boards.add(url)
            del found[url]
    boards.update(NATIONAL_BOARDS.values())
    labels={url:name for name,url in NATIONAL_BOARDS.items()}
    for url in sorted(boards):
        try:
            items=board_items(url)
            for link,pair in items:found.setdefault(link,pair)
            logs.append(labels.get(url,urlsplit(url).hostname)+' · '+(f'상세 링크 {len(items)}건' if items else '목록에서 상세 링크 확인 불가'))
        except Exception as e:logs.append(labels.get(url,urlsplit(url).hostname)+' · 직접 수집 실패 · '+str(e)[:85])
    hosts={}
    for url,pair in found.items():hosts.setdefault(urlsplit(url).hostname,[]).append((url,pair))
    def fetch_host(group):
        items=[]
        for url,(title,summary) in group:
            source=urlsplit(url).hostname
            try:
                item=read_notice(url,title,source)
                if not re.search(r'신청|접수|공모|지원대상|응모|제안서',item['text']):raise ValueError('상세 공고 확인 필요')
            except Exception:
                item=dict(title=title,url=url,source=source,text=summary or title,preview=True)
            items.append(item)
        return items
    extra=[]
    from concurrent.futures import as_completed
    with ThreadPoolExecutor(6) as pool:
        jobs={pool.submit(fetch_host,group):host for host,group in hosts.items()}
        for task in as_completed(jobs):
            entries=task.result();extra.extend(entries)
            progress(f'{jobs[task]} · 원문 {sum(not r.get("preview") for r in entries)} / 후보 {len(entries)}건')
    return extra,logs

def live(progress=print,keywords=""):
    notices=[];notes=[]
    for source,base in SITES.items():
        try:
            progress(source+" 목록 확인 중…")
            pairs=discover(page(base),base)
            if not pairs:notes.append(source+' · 상세 링크를 읽지 못했습니다. 원문 붙여넣기를 이용하세요.')
            for i,(link,title) in enumerate(pairs,1):
                progress(f"{source} {i}/{len(pairs)} · {title[:35]}")
                try:notices.append(read_notice(link,title,source))
                except Exception as e:notes.append(source+' · '+title[:30]+' · '+str(e)[:80])
        except Exception as e:notes.append(source+' · 수집 실패 · '+str(e)[:120])
    try:
        progress("삼성미래기술육성사업 일정 확인 중…")
        entries=corporate();notices.extend(entries)
        if not entries:notes.append('삼성미래기술육성사업 · 프로그램 일정표를 확인하세요.')
    except Exception as exc:notes.append('삼성미래기술육성사업 · '+str(exc)[:120])
    additional,coverage=broad_search(progress,keywords)
    return notices+additional,notes+coverage
def manual(text):
    blocks=re.split(r'(?m)^\s*---\s*$',text.strip())
    notices=[];notes=[]
    for block in blocks:
        lines=block.strip().splitlines()
        if not lines:continue
        if len(lines)==1 and lines[0].startswith('https://'):
            try:notices.append(read_notice(lines[0]))
            except Exception as e:notes.append(str(e))
        else:
            urls=[line.strip() for line in lines[1:] if line.strip().startswith(('https://','http://'))]
            notices.append(dict(title=lines[0],text='\n'.join(lines[1:]),source='직접 입력',url=urls[0] if urls else ''))
    return notices,notes
def ics_text(rows,now=None):
    now=now or datetime.now(KST)
    def esc(s):return s.replace('\\','\\\\').replace('\r','').replace('\n','\\n').replace(',','\\,').replace(';','\\;')
    lines=['BEGIN:VCALENDAR','VERSION:2.0','PRODID:-//LabGrant//KO','CALSCALE:GREGORIAN']
    count=0
    for row in rows:
        if row['grade']!='높음':continue
        for label,(dt,timed) in row['dates'].items():
            if (dt<now if timed else dt.date()<now.date()):continue
            ident=hashlib.sha256((row['url']+row['title']+label).encode()).hexdigest()
            desc='\n'.join(k+' · '+row['fields'][k] for k in ('접수기간','지원자격','지원규모','제출서류'))+'\n출처 · '+(row['url'] or row['source'])
            lines+=['BEGIN:VEVENT','UID:'+ident+'@labgrant','DTSTAMP:'+now.astimezone(timezone.utc).strftime('%Y%m%dT%H%M%SZ'),'SUMMARY:'+esc(label+' · '+row['title']),'DESCRIPTION:'+esc(desc)]
            if timed:lines.append('DTSTART:'+dt.astimezone(timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
            else:lines.extend(['DTSTART;VALUE=DATE:'+dt.strftime('%Y%m%d'),'DTEND;VALUE=DATE:'+(dt+timedelta(days=1)).strftime('%Y%m%d')])
            lines.append('END:VEVENT');count+=1
    lines.append('END:VCALENDAR')
    folded=[]
    for line in lines:
        part=''
        for char in line:
            if len((part+char).encode())>75:folded.append(part);part=' '
            part+=char
        folded.append(part)
    return ('\r\n'.join(folded)+'\r\n').encode(),count
def export(rows,folder):
    folder=Path(folder);folder.mkdir(exist_ok=True,parents=True)
    ics,n=ics_text(rows);(folder/'deadlines.ics').write_bytes(ics)
    with (folder/'opportunities.csv').open('w',encoding='utf-8-sig',newline='') as fd:
        w=csv.writer(fd);w.writerow(['공고','출처','URL','적합도','합산점수','판정이유','논문근거','확인범위',*LABELS,'추천 논문 및 근거'])
        for r in rows:w.writerow([r['title'],r['source'],r['url'],r['grade'],r['score'],r['reason'],r['refs'],'검색요약' if r.get('preview') else '공고본문',*r['fields'].values(),' / '.join(p['name']+' p.'+str(p['page'])+' '+p['reason'] for p in r['papers'])])
    return n
def details_html(rows):
    e=lambda s:escape(str(s))
    cards=[]
    for r in rows:
        reason=' · '.join(r['matched']) or '전공 키워드 일치 없음'
        facts=''.join('<dt>'+e(k)+'</dt><dd>'+e(r['fields'][k])+'</dd>' for k in ('연구분야','접수기간','접수마감','지원규모','수행기간','지원자격','제출서류','설명회') if k not in ('설명회','접수마감') or r['fields'][k]!=UNKNOWN)
        papers=''.join('<li><b>'+e(p['name'])+'</b> · p.'+str(p['page'])+'<br>'+e(p['reason'])+'<blockquote>'+e(p['quote'])+'</blockquote></li>' for p in r['papers'])
        link='<a href="'+e(r['url'])+'" target="_blank" rel="noopener">공고 원문 ↗</a>' if r['url'] else e(r['source'])
        cards.append('<article><small>'+link+'</small><h3>'+e(r['title'])+'</h3><p><b>전공 적합도 '+r['grade']+'</b>　'+e(reason)+'</p><details><summary>신청 조건과 일정</summary><dl>'+facts+'</dl></details><details><summary>추천 논문과 근거</summary><ol>'+papers+'</ol>'+('' if papers else '인용 후보를 찾지 못했습니다.')+'</details></article>')
    return ''.join(cards)

STYLE='<style>.lg table{border-collapse:collapse;width:100%;font-size:14px}.lg td,.lg th{border-bottom:1px solid #bbb;text-align:left;vertical-align:top;padding:8px}.lg{font:16px/1.55 system-ui,sans-serif;background:#f5f5f4;color:#292929;padding:22px;max-width:900px;border-radius:14px}.lg h2,.lg h3,.lg b,.lg summary{color:#222}.lg article{background:white;border:1px solid #ccc;padding:16px 20px;margin:12px 0;border-radius:8px}.lg h3{margin:5px 0}.lg summary{cursor:pointer;padding:5px 0}.lg dt{font-weight:bold}.lg dd{margin:0 0 6px}.lg small,.lg blockquote{color:#555}.lg a{color:#333}.lg blockquote{margin:4px 0}</style>'
def panel(content):
    return STYLE+'<section class="lg">'+content+'</section>'

def report(rows,notes,mode):
    return panel('<h2>'+escape(mode)+'</h2>'+portal_links()+rank_table(rows)+details_html(rows)+''.join('<p>'+escape(n)+'</p>' for n in notes))
