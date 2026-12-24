import re, collections
D='/home/claude/pilot/xsid/data/xSID-0.7/'; D6='/home/claude/pilot/xsid/data/xSID-0.6/'
def low(s,lang): 
    if lang=='tr': s=s.replace('İ','i').replace('I','ı')
    return s.lower()
def tok(s,lang): return re.findall(r"\d+|[^\W\d_]+|[^\w\s]", low(s,lang))
def load(path,lang):
    out=[];t=None
    for l in open(path,encoding='utf8'):
        m=re.match(r'# text\s*[=:]\s*(.*)',l)
        if m: t=m.group(1).strip()
        m=re.match(r'# intent\s*[=:]\s*(.*)',l)
        if m and t is not None: out.append((tok(t,lang),m.group(1).strip())); t=None
    return out
