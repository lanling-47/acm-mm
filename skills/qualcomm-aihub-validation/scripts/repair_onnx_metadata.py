"""Remove conflicting intermediate shape annotations without changing computation."""
import argparse
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',type=Path,required=True)
    p.add_argument('--inputs',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    if a.model.resolve()==a.out.resolve():
        p.error('Write a separate model copy to preserve the original export.')
    model=onnx.load(str(a.model))
    count=len(model.graph.value_info)
    del model.graph.value_info[:]
    model=onnx.shape_inference.infer_shapes(model,strict_mode=True)
    onnx.checker.check_model(model,full_check=True)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    onnx.save(model,str(a.out))
    opts=ort.SessionOptions()
    opts.log_severity_level=3
    old=ort.InferenceSession(str(a.model),sess_options=opts,providers=['CPUExecutionProvider'])
    new=ort.InferenceSession(str(a.out),sess_options=opts,providers=['CPUExecutionProvider'])
    data=np.load(a.inputs,allow_pickle=False)
    max_abs=0.0
    for i in range(len(data[data.files[0]])):
        feed={v.name:data[v.name][i] for v in old.get_inputs()}
        for x,y in zip(old.run(None,feed),new.run(None,feed)):
            if not np.array_equal(x,y):
                raise ValueError('Metadata repair changed reference outputs.')
            max_abs=max(max_abs,float(np.max(np.abs(x-y))))
    report={'original':str(a.model),'repaired':str(a.out),'removed_value_info':count,
            'strict_onnx_check':True,'all_test_outputs_bit_exact':True,'max_abs':max_abs,
            'changes':'intermediate value_info only, graph nodes and weights preserved'}
    a.out.with_suffix('.repair.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
