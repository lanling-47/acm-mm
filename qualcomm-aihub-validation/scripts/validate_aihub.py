"""Validate static ONNX on AI Hub with resumable jobs and numerical evidence."""
import argparse
import hashlib
import importlib.metadata
import json
import shlex
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import qai_hub as hub


def save_json(path, value):
    temp = path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    temp.replace(path)


def file_hash(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def compare(reference, actual, atol, rtol, max_nrmse):
    if reference.shape != actual.shape:
        return {'passed':False, 'reason':'shape mismatch', 'reference_shape':list(reference.shape), 'actual_shape':list(actual.shape)}
    finite = bool(np.isfinite(reference).all() and np.isfinite(actual).all())
    if not finite:
        return {'passed':False, 'reason':'non-finite output'}
    x, y = reference.astype(np.float64), actual.astype(np.float64)
    error = y-x
    rmse = float(np.sqrt(np.mean(error**2)))
    ref_rms = float(np.sqrt(np.mean(x**2)))
    nrmse = rmse/max(ref_rms, 1e-12)
    allclose = bool(np.allclose(x,y,atol=atol,rtol=rtol))
    return {'passed':allclose and nrmse<=max_nrmse, 'allclose':allclose,
            'max_abs':float(np.max(np.abs(error))), 'mae':float(np.mean(np.abs(error))),
            'rmse':rmse, 'reference_rms':ref_rms, 'nrmse':nrmse,
            'shape':list(x.shape)}


def validate_state_map(session, rows, state_map, stream_steps):
    outputs = {v.name:v for v in session.get_outputs()}
    inputs = {v.name:v for v in session.get_inputs()}
    if not isinstance(state_map,dict) or not set(state_map).issubset(rows):
        raise ValueError('State map must map model input names to output names.')
    if stream_steps and not state_map:
        raise ValueError('Recursive streaming requires at least one state mapping.')
    for name, output in state_map.items():
        if not isinstance(output,str) or output not in outputs:
            raise ValueError('State map must map model input names to output names.')
        if inputs[name].type != outputs[output].type or inputs[name].shape != outputs[output].shape:
            raise ValueError(f'State feedback shape or dtype differs for {name} <- {output}.')


def validate_device_outputs(outputs, output_names, count):
    if outputs is None or set(outputs)!=set(output_names):
        raise ValueError(f'Device output names differ from ONNX outputs. Expected {output_names}.')
    if any(len(outputs[n])!=count for n in output_names):
        raise ValueError('Device returned a different number of samples.')


def wait_for_job(job, out, timeout):
    status = job.wait(timeout=timeout)
    if status.failure:
        try:
            job.download_job_logs(str(out/f'{job.job_id}-logs'))
        except Exception:
            pass
        raise RuntimeError(f'Job {job.job_id} failed. See {job.url}. {status.message}')
    if not status.success:
        raise TimeoutError(f'Job {job.job_id} is {status.code}. Resume using the same output directory. {job.url}')


def local_prepare(model_path, input_path, out, save_reference=True):
    model = onnx.load(str(model_path), load_external_data=True)
    onnx.checker.check_model(model, full_check=True)
    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    session = ort.InferenceSession(str(model_path), sess_options=opts, providers=['CPUExecutionProvider'])
    data = np.load(input_path, allow_pickle=False)
    names = [v.name for v in session.get_inputs()]
    if set(data.files) != set(names):
        raise ValueError('NPZ keys must exactly match model input names.')
    rows = {}
    dtype_map = {'tensor(float)':'float32', 'tensor(float16)':'float16', 'tensor(int64)':'int64',
                 'tensor(int32)':'int32', 'tensor(uint8)':'uint8', 'tensor(int8)':'int8',
                 'tensor(int16)':'int16', 'tensor(uint16)':'uint16', 'tensor(bool)':'bool'}
    count = None
    for value in session.get_inputs():
        if any(not isinstance(d,int) or d<=0 for d in value.shape):
            raise ValueError('Fix dynamic input shapes before running this helper.')
        array = data[value.name]
        if array.ndim != len(value.shape)+1 or list(array.shape[1:]) != value.shape:
            raise ValueError(f'Input {value.name} requires [N, {value.shape}], got {array.shape}')
        if np.dtype(dtype_map[value.type]) != array.dtype:
            raise ValueError(f'Wrong dtype for {value.name}: {array.dtype}, expected {value.type}')
        if not np.isfinite(array).all():
            raise ValueError(f'Non-finite input {value.name}')
        if count is not None and count != len(array):
            raise ValueError('Every input needs the same number of samples.')
        count = len(array)
        rows[value.name] = [np.ascontiguousarray(x) for x in array]
    if not count:
        raise ValueError('Empty input dataset.')
    output_names = [v.name for v in session.get_outputs()]
    references = {n:[] for n in output_names}
    for i in range(count):
        values = session.run(output_names,{n:v[i] for n,v in rows.items()})
        for n,v in zip(output_names, values):
            if not np.isfinite(v).all():
                raise ValueError(f'Local model output {n} contains non-finite values.')
            references[n].append(v)
    if save_reference:
        np.savez_compressed(out/'reference_outputs.npz', **{n:np.stack(v) for n,v in references.items()})
    return session, rows, references, output_names


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',type=Path,required=True)
    p.add_argument('--inputs',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--device',required=True)
    p.add_argument('--os',default='')
    p.add_argument('--compile-options',default='--target_runtime qnn_dlc --compute_unit npu')
    p.add_argument('--inference-options',default='--compute_unit npu --max_profiler_iterations 100')
    p.add_argument('--compile-job',help='Reuse a compatible existing compile job')
    p.add_argument('--state-map',type=Path)
    p.add_argument('--stream-steps',type=int,default=0)
    p.add_argument('--atol',type=float,default=0.002)
    p.add_argument('--rtol',type=float,default=0.02)
    p.add_argument('--max-nrmse',type=float,default=0.02)
    p.add_argument('--timeout',type=int,default=1800)
    p.add_argument('--prepare-only',action='store_true')
    a = p.parse_args()
    if min(a.atol,a.rtol,a.max_nrmse)<0 or a.stream_steps<0:
        p.error('Tolerances and stream steps must be nonnegative.')
    a.out.mkdir(parents=True,exist_ok=True)
    session, rows, references, output_names = local_prepare(a.model,a.inputs,a.out,save_reference=False)
    input_count = len(next(iter(rows.values())))
    if a.stream_steps and (not a.state_map or a.stream_steps>input_count):
        p.error('Streaming requires a state map and enough ordered input samples.')
    state_map = json.loads(a.state_map.read_text()) if a.state_map else {}
    validate_state_map(session,rows,state_map,a.stream_steps)
    config = {'model_sha256':file_hash(a.model), 'inputs_sha256':file_hash(a.inputs),
              'device':a.device,'os':a.os,'compile_options':a.compile_options,
              'inference_options':a.inference_options,'output_names':output_names,
              'state_map':state_map,'stream_steps':a.stream_steps,
              'tolerances':{'atol':a.atol,'rtol':a.rtol,'max_nrmse':a.max_nrmse},
              'versions':{n:importlib.metadata.version(n) for n in ['qai-hub','onnx','onnxruntime','numpy']}}
    # Include external tensor files so a weight change cannot reuse stale jobs.
    graph = onnx.load(str(a.model),load_external_data=False)
    external = set()
    for tensor in graph.graph.initializer:
        for entry in tensor.external_data:
            if entry.key=='location': external.add(entry.value)
    config['external_data_sha256']={n:file_hash(a.model.parent/n) for n in sorted(external)}
    manifest_path = a.out/'manifest.json'
    if manifest_path.exists() and json.loads(manifest_path.read_text(encoding='utf-8')) != config:
        raise ValueError('Run configuration changed. Choose a new output directory to avoid stale jobs.')
    save_json(manifest_path,config)
    np.savez_compressed(a.out/'reference_outputs.npz', **{n:np.stack(v) for n,v in references.items()})
    if a.prepare_only:
        print('Local ONNX and input checks passed. No cloud jobs submitted.')
        return 0
    device_matches = [d for d in hub.get_devices(name=a.device,os=a.os) if d.name==a.device]
    if len(device_matches)!=1:
        raise ValueError('Device name and OS must identify exactly one current device entry.')
    device = device_matches[0]
    save_json(a.out/'device.json',{'name':device.name,'os':device.os,'attributes':device.attributes})
    jobs_path = a.out/'jobs.json'
    jobs = json.loads(jobs_path.read_text()) if jobs_path.exists() else {}
    compile_id = jobs.get('compile_job_id') or a.compile_job
    if compile_id:
        compile_job = hub.get_job(compile_id)
        if compile_job.device.name!=device.name or compile_job.device.os!=device.os:
            raise ValueError('Reused compile job targets a different device or OS.')
        expected_options=a.compile_options+' --output_names '+','.join(output_names)
        if shlex.split(compile_job.options)!=shlex.split(expected_options):
            raise ValueError('Reused compile job options differ from this experiment.')
        if not (a.out/'source_verified.json').exists():
            source_path=Path(compile_job.model.download(str(a.out/'compile_source.onnx')))
            if source_path.is_dir() or file_hash(source_path)!=file_hash(a.model):
                raise ValueError('Reused compile job source hash differs from the local model.')
            save_json(a.out/'source_verified.json',{'source_sha256':file_hash(source_path),'compile_job_id':compile_id})
    else:
        compile_job = hub.submit_compile_job(model=a.model,device=device,name=f'{a.model.stem} validation',
            options=a.compile_options+' --output_names '+','.join(output_names),retry=False)
    jobs.update(compile_job_id=compile_job.job_id,compile_url=compile_job.url)
    save_json(jobs_path,jobs)
    wait_for_job(compile_job,a.out,a.timeout)
    save_json(a.out/'compile_info.json',{'job_id':compile_job.job_id,'options':compile_job.options,
              'hub_version':compile_job.hub_version,'source_model_id':compile_job.model.model_id})
    target = compile_job.get_target_model()
    if target is None:
        raise RuntimeError('Successful compile returned no target model.')
    if not (a.out/'target_download.json').exists():
        downloaded = target.download(str(a.out/'compiled_model'))
        save_json(a.out/'target_download.json',{'path':downloaded,'model_id':target.model_id})
    inference_id = jobs.get('inference_job_id')
    if inference_id:
        inference = hub.get_job(inference_id)
    else:
        inference = hub.submit_inference_job(model=target,device=device,inputs=rows,
            name=f'{a.model.stem} correctness and profile',options=a.inference_options,profile=True,retry=False)
        jobs.update(inference_job_id=inference.job_id,inference_url=inference.url)
        save_json(jobs_path,jobs)
    wait_for_job(inference,a.out,a.timeout)
    save_json(a.out/'inference_info.json',{'job_id':inference.job_id,'options':inference.options,
              'hub_version':inference.hub_version})
    profile = inference.download_profile()
    save_json(a.out/'profile.json',profile)
    outputs = inference.download_output_data()
    validate_device_outputs(outputs,output_names,input_count)
    np.savez_compressed(a.out/'device_outputs.npz',**{n:np.stack(v) for n,v in outputs.items()})
    checks = {}
    for n in output_names:
        checks[n] = compare(np.stack(references[n]),np.stack(outputs[n]),a.atol,a.rtol,a.max_nrmse)
    report = {'created_utc':datetime.now(timezone.utc).isoformat(),'snapshot_checks':checks,
              'snapshot_passed':all(c['passed'] for c in checks.values()),
              'stream_checks':[], 'stream_passed':None,
              'scope':'synthetic deployment numerical validation, not speech enhancement quality',
              'power_measurement':'only if explicitly provided in raw profile',
              'jobs':jobs}
    save_json(a.out/'validation.json',report)
    # Each call returns device state for the next call. Cloud round-trip time is excluded from model latency.
    if a.stream_steps:
        cloud_state = {n:rows[n][0].copy() for n in state_map}
        local_state = {n:rows[n][0].copy() for n in state_map}
        stream_ids = jobs.setdefault('stream_job_ids',[])
        for i in range(a.stream_steps):
            feed = {n:(cloud_state[n] if n in state_map else rows[n][i]) for n in rows}
            local_feed = {n:(local_state[n] if n in state_map else rows[n][i]) for n in rows}
            local_values = dict(zip(output_names,session.run(output_names,local_feed)))
            if i<len(stream_ids):
                stream_job = hub.get_job(stream_ids[i])
            else:
                stream_job = hub.submit_inference_job(model=target,device=device,
                    inputs={n:[v] for n,v in feed.items()},name=f'{a.model.stem} recursive step {i}',
                    options=a.inference_options,profile=False,retry=False)
                stream_ids.append(stream_job.job_id)
                save_json(jobs_path,jobs)
            wait_for_job(stream_job,a.out,a.timeout)
            result=stream_job.download_output_data()
            validate_device_outputs(result,output_names,1)
            step={n:compare(local_values[n],result[n][0],a.atol,a.rtol,a.max_nrmse) for n in output_names}
            report['stream_checks'].append({'step':i,'job_id':stream_job.job_id,'checks':step})
            np.savez_compressed(a.out/f'stream_{i:03d}_device.npz',**{n:v[0] for n,v in result.items()})
            cloud_state={n:result[out][0] for n,out in state_map.items()}
            local_state={n:local_values[out] for n,out in state_map.items()}
            save_json(a.out/'validation.json',report)
        report['stream_passed']=all(c['passed'] for step in report['stream_checks'] for c in step['checks'].values())
    report['passed']=report['snapshot_passed'] and report['stream_passed'] is not False
    report['jobs']=jobs
    save_json(a.out/'validation.json',report)
    print(json.dumps({'passed':report['passed'],'snapshot_passed':report['snapshot_passed'],
                      'stream_passed':report['stream_passed'],'report':str(a.out/'validation.json')},indent=2))
    return 0 if report['passed'] else 2


if __name__=='__main__':
    raise SystemExit(main())
