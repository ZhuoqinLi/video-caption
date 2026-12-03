import csv
import json
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from threading import Condition, Event, Thread
from tempfile import mkdtemp
from time import perf_counter


def save_json(path, payload):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(payload, indent=2) + '\n')
    temporary.replace(path)


def archive_telemetry(root):
    paths = [root / name for name in ('dispatch.json', 'gpu-samples.csv', 'gpu-telemetry-error.txt')]
    existing = [path for path in paths if path.is_file()]
    if existing:
        history = root / 'telemetry-history'
        history.mkdir(exist_ok=True)
        destination = mkdtemp(prefix='session-', dir=history)
        for path in existing:
            shutil.copy2(path, destination)
        (root / 'gpu-telemetry-error.txt').unlink(missing_ok=True)


@contextmanager
def gpu_telemetry(devices, root):
    done = Event()
    uuids = {device['uuid'] for device in devices}
    start = perf_counter()

    def poll():
        with (root / 'gpu-samples.csv').open('w') as stream:
            writer = csv.writer(stream)
            writer.writerow(('elapsed_s', 'uuid', 'gpu_busy_pct', 'memory_mib'))
            while True:
                elapsed = perf_counter() - start
                try:
                    text = subprocess.check_output(['nvidia-smi', '--query-gpu=uuid,utilization.gpu,memory.used',
                                                    '--format=csv,noheader,nounits'], text=True, timeout=5)
                except (OSError, subprocess.SubprocessError) as error:
                    (root / 'gpu-telemetry-error.txt').write_text(str(error) + '\n')
                    return
                for line in text.splitlines():
                    uuid, busy, memory = (value.strip() for value in line.split(','))
                    if uuid in uuids:
                        writer.writerow((f'{elapsed:.3f}', uuid, busy, memory))
                stream.flush()
                if done.wait(max(0., 2. - (perf_counter() - start - elapsed))):
                    return

    sampler = Thread(target=poll, daemon=True)
    sampler.start()
    try:
        yield
    finally:
        done.set()
        sampler.join()


def dispatch(devices, groups, root, on_stage, dependencies=None):
    affinity_path = root / 'affinity.json'
    affinity = json.loads(affinity_path.read_text()) if affinity_path.exists() else {}
    failures, records = [], []
    pending = list(groups)
    visible = {device['uuid'] for device in devices}
    runnable = []
    for stage, item, action in pending:
        key = json.dumps([stage, *item], separators=(',', ':'))
        if key in affinity and affinity[key] not in visible:
            failures.append(f'S{stage} {item}: resume needs GPU {affinity[key]}')
        else:
            runnable.append((key, stage, item, action))
    remaining = {stage: sum(group[1] == stage for group in runnable) for stage, _, _ in pending}
    lock = Condition()
    start = perf_counter()
    dependencies = dependencies or {}

    def ready(key):
        return all(future.done() for future in dependencies.get(key, ()))

    def wake_workers(_):
        with lock:
            lock.notify_all()

    for future in {future for required in dependencies.values() for future in required}:
        future.add_done_callback(wake_workers)

    def serve(gpu):
        uuid = gpu['uuid']
        while True:
            with lock:
                index = next((index for index, task in enumerate(runnable)
                              if affinity.get(task[0]) == uuid and ready(task[0])), None)
                if index is None:
                    index = next((index for index, task in enumerate(runnable)
                                  if task[0] not in affinity and ready(task[0])), None)
                if index is not None:
                    key, stage, item, action = runnable.pop(index)
                    if key not in affinity:
                        affinity[key] = uuid
                        save_json(affinity_path, affinity)
                else:
                    if not any(affinity.get(task[0], uuid) == uuid for task in runnable):
                        return
                    lock.wait()
                    continue
            begin = perf_counter() - start
            error = None
            try:
                for future in dependencies.get(key, ()):
                    future.result()
                action(gpu, *item)
            except Exception as caught:
                error = f'S{stage} {item}: {caught}'
            end = perf_counter() - start
            with lock:
                records.append(dict(stage=stage, args=item, uuid=uuid, begin_s=begin, end_s=end, error=error))
                if error:
                    failures.append(error)
                remaining[stage] -= 1
                save_json(root / 'dispatch.json', records)
                save_json(root / 'failures.json', failures)
                complete = remaining[stage] == 0
            if complete:
                on_stage(stage)

    with ThreadPoolExecutor(max_workers=len(devices)) as executor:
        for future in as_completed([executor.submit(serve, gpu) for gpu in devices]):
            future.result()
    save_json(root / 'dispatch.json', records)
    save_json(root / 'failures.json', failures)
    return failures
