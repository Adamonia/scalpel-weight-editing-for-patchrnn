"""Test of offline sessions and of the network block (Linux). Run: python tests/test_offline.py"""
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
EX = os.path.join(ROOT, 'examples', 'tiny_text')
CLI = [sys.executable, '-m', 'scalpel']

CONNECT = """
import os, socket, sys
def direct(host, port):
    try:
        socket.create_connection((host, port), 3).close()
        return 'open'
    except OSError:
        return 'closed'
def tunnel(target):
    if 'HTTPS_PROXY' not in os.environ:
        return 'no proxy'
    s = socket.create_connection(('127.0.0.1', int(os.environ['HTTPS_PROXY'].rsplit(':', 1)[1])), 5)
    s.sendall(('CONNECT %s HTTP/1.1\\r\\n\\r\\n' % target).encode())
    head = s.recv(1024).decode()
    if ' 200 ' not in head:
        return 'refused'
    s.sendall(b'ping')
    return s.recv(10).decode()
port = int(sys.argv[1])
print(direct('127.0.0.1', port), direct('1.1.1.1', 443), tunnel('localhost:%d' % port), tunnel('example.com:443'))
"""


def cli(*args):
    p = subprocess.run(CLI + list(args), cwd=ROOT, capture_output=True, text=True)
    return p.returncode, p.stdout, p.stderr


def main():
    if not os.path.exists(os.path.join(EX, 'model.pt')):
        subprocess.check_call([sys.executable, os.path.join(EX, 'train.py')])
    tmp = tempfile.mkdtemp(prefix='scalpel_offline_')
    from scalpel import Session, dispatch
    from scalpel.offline import is_offline
    run, task = os.path.join(tmp, 'run'), os.path.join(EX, 'task.py')

    # 1. A new session is offline: it refuses a program with internet access. --online switches this off.
    code, out, _ = cli('init', '--run', run, '--task', task, '--device', 'cpu')
    assert code == 0 and json.loads(out)['offline'] is True, out
    if is_offline():
        print('skip 1: this computer has no network')
    else:
        out = json.loads(cli('call', '--run', run, 'metrics')[1])
        assert 'has internet access' in out['error'], out
        assert 'has internet access' in dispatch(Session(run), 'metrics')['error']
        online = os.path.join(tmp, 'online')
        assert cli('init', '--run', online, '--task', task, '--device', 'cpu', '--online')[0] == 0
        assert 'original' in json.loads(cli('call', '--run', online, 'metrics')[1])
        print('ok 1: offline is the default; --online switches it off')
    if not sys.platform.startswith('linux'):
        assert 'needs Linux' in cli('run', '--', sys.executable, '-V')[1]
        print('skip 2 to 5: the network block needs Linux')
        return

    probe = os.path.join(tmp, 'probe.py')
    with open(probe, 'w') as fp:
        fp.write(CONNECT)
    server = socket.create_server(('127.0.0.1', 0))              # stands for the API of the agent
    port = str(server.getsockname()[1])

    def answer():
        while True:
            c = server.accept()[0]
            if c.recv(10) == b'ping':
                c.sendall(b'pong')
            c.close()
    threading.Thread(target=answer, daemon=True).start()

    # 2. No host allowed: nothing can be reached, not even a server on the same computer.
    code, out, err = cli('run', '--', sys.executable, probe, port)
    assert code == 0 and out.split('\n')[0] == 'closed closed no proxy no proxy', (out, err)
    print('ok 2: no connection without an allowed host')

    # 3. One host allowed: only this host answers, and the refused host is named.
    code, out, err = cli('run', '--allow-host', 'localhost:' + port, '--', sys.executable, probe, port)
    assert code == 0 and out.split('\n')[0] == 'closed closed pong refused', (out, err)
    assert 'refused hosts: example.com:443' in err, err
    print('ok 3: only the allowed host can be reached')

    # 4. The exit code of the program is returned.
    assert cli('run', '--', sys.executable, '-c', 'raise SystemExit(7)')[0] == 7
    print('ok 4: exit code')

    # WSL: a Windows program would have the network of Windows, so it must not start.
    exe = '/mnt/c/Windows/System32/cmd.exe'
    if os.path.exists(exe) and subprocess.run([exe, '/c', 'ver'], capture_output=True, cwd='/mnt/c').returncode == 0:
        assert cli('run', '--', exe, '/c', 'ver')[0] != 0
        print('ok 4b: no Windows programs from WSL')

    # 5. The offline session works in 'scalpel run'.
    code, out, err = cli('run', '--', *CLI, 'call', '--run', run, 'metrics')
    assert code == 0 and 'original' in json.loads(out), (out, err)
    code, out, _ = cli('run', '--', *CLI, 'call', '--run', run, 'finalize')
    assert code == 0 and json.loads(out)['offline'] is True, out
    print('ok 5: offline session works without internet')


if __name__ == '__main__':
    main()
