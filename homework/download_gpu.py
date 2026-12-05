import concurrent.futures
import hashlib
import pathlib
import shutil
import subprocess
import sys

root = pathlib.Path(__file__).resolve().parents[1] / 'runtime'
torch = ('https://download.pytorch.org/whl/cu132/torch-2.15.0%2Bcu132-cp312-cp312-win_amd64.whl',
         'torch-2.15.0+cu132-cp312-cp312-win_amd64.whl', 2108273925,
         '14424b1514fc10a8a2352710234869c9af86a9223b582c3767b7512ec038f979', 'cuda-parts')
trt = ('https://pypi.nvidia.com/tensorrt-cu13-libs/tensorrt_cu13_libs-11.4.0.106-py3-none-win_amd64.whl',
       'tensorrt_cu13_libs-11.4.0.106-py3-none-win_amd64.whl', 1954140066,
       '4d6a6e8b644f7f24df686c13809de7935eb3878d2a48cda1c7342c31143d4c16', 'trt-parts')

def fetch(spec):
    url, name, size, wanted, folder = spec
    directory = root / folder
    directory.mkdir(exist_ok=True)
    step = (size + 31) // 32

    def part(i):
        begin, end = i * step, min((i + 1) * step, size)
        path = directory / f'part-{i:02}'
        tail = path.with_suffix('.partial')
        length = path.stat().st_size if path.exists() else 0
        if length == end - begin:
            return path
        # Тайм-аут ограничивает простой соединения, а не время передачи всего файла.
        for _ in range(4):
            tail.unlink(missing_ok=True)
            run = subprocess.run(['curl.exe', '-fsSL', '--connect-timeout', '20', '--speed-time',
                                  '45', '--speed-limit', '1024', '-r', f'{begin + length}-{end - 1}',
                                  '-w', '%{http_code}', '-o', str(tail), url], capture_output=True)
            if run.stdout.endswith(b'206') and tail.exists() and 0 < tail.stat().st_size <= end - begin - length:
                with path.open('ab') as output, tail.open('rb') as partial:
                    shutil.copyfileobj(partial, output)
                length = path.stat().st_size
                tail.unlink()
                if length == end - begin:
                    print(f'{name}: блок {i + 1}/32 готов', flush=True)
                    return path
            print(f'{name}: блок {i + 1}, код {run.returncode}, HTTP {run.stdout!r}', flush=True)
        raise RuntimeError(f'Блок {i + 1} не получен')

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        parts = list(pool.map(part, range(32)))
    output = root / name
    digest = hashlib.sha256()
    with output.open('wb') as stream:
        for path in parts:
            with path.open('rb') as chunk:
                for block in iter(lambda: chunk.read(1024 * 1024), b''):
                    stream.write(block)
                    digest.update(block)
    if digest.hexdigest() != wanted:
        raise RuntimeError(f'Несовпадение SHA-256: {output}')
    print(output, digest.hexdigest(), flush=True)
    subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-deps', '--target',
                    str(root / ('torch-gpu' if folder == 'cuda-parts' else 'trt-libs')),
                    str(output)], check=True)

if __name__ == '__main__':
    fetch(torch if sys.argv[1] == 'torch' else trt)

