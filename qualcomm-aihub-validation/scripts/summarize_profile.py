"""List performance fields with their original JSON paths and units intact."""
import argparse
import json
import re
from pathlib import Path


def extract(value, path='$'):
    fields=[]
    if isinstance(value,dict):
        for k,v in value.items():
            p=f'{path}.{k}'
            if re.search(r'time|latency|memory|compute|energy|power|version|device|precision',k,re.I):
                if not isinstance(v,(dict,list)):
                    fields.append({'path':p,'value':v})
            if isinstance(v,(dict,list)):
                fields.extend(extract(v,p))
    elif isinstance(value,list):
        for i,v in enumerate(value):
            fields.extend(extract(v,f'{path}[{i}]'))
    return fields


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('profile',type=Path)
    p.add_argument('--out',type=Path)
    a=p.parse_args()
    result=extract(json.loads(a.profile.read_text(encoding='utf-8')))
    text=json.dumps(result,ensure_ascii=False,indent=2)
    if a.out:a.out.write_text(text,encoding='utf-8')
    else:print(text)


if __name__=='__main__':
    main()
